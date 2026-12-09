"""Unit tests for pre-service office consultation metrics."""
import pandas as pd
import pytest

from src import config, episodes, preprocess, preservice


@pytest.fixture(scope="module")
def built():
    df, raw = preprocess.load_raw()
    claims = preprocess.clean(df)
    return claims, episodes.build_all(claims, preprocess.quality_checks(df, raw))


def _episode_row(**overrides):
    base = {
        "EPISODE_ID": "E001",
        "id": "1001",
        "STAY_START": pd.Timestamp("2026-04-10"),
        "INDEX_SRVC_DT": pd.Timestamp("2026-04-12"),
        "INDEX_REND_NPI": "111",
        "BILL_TIN": "TIN-A",
        "INDEX_DIAG1_CD": "D320",
    }
    base.update(overrides)
    return base


def _consult_row(**overrides):
    base = {
        "id": "1001",
        "SRVC_STRT_DT": pd.Timestamp("2026-03-01"),
        "INDEX_SRVC_DT": pd.Timestamp("2026-04-12"),
        "PROC_CD": "99214",
        "PLSRV_CD": "11",
        "REND_NPI": "222",
        "BILL_TIN": "TIN-B",
        "DIAG1_CD": "D320",
        "DIAG1_DESC": "benign meninges",
    }
    base.update(overrides)
    return base


def test_filter_office_em_cpt_and_pos():
    df = pd.DataFrame([
        _consult_row(PROC_CD="99214", PLSRV_CD="11"),
        _consult_row(PROC_CD="99214", PLSRV_CD="21"),  # inpatient POS out
        _consult_row(PROC_CD="63280", PLSRV_CD="11"),  # not E&M
        _consult_row(PROC_CD="99204", PLSRV_CD="02"),
        _consult_row(PROC_CD="99213", PLSRV_CD="2"),
    ])
    out = preservice.filter_office_em(df)
    assert set(out["PROC_CD"]) == {"99214", "99204", "99213"}
    assert set(out["PLSRV_CD"]) == {"11", "02", "2"}


def test_window_is_pre_admission_only():
    episodes_df = pd.DataFrame([_episode_row()])
    consults = pd.DataFrame([
        _consult_row(SRVC_STRT_DT=pd.Timestamp("2026-03-01")),  # in window
        _consult_row(SRVC_STRT_DT=pd.Timestamp("2025-09-01")),  # >180 days before
        _consult_row(SRVC_STRT_DT=pd.Timestamp("2026-04-10")),  # on admission day
        _consult_row(SRVC_STRT_DT=pd.Timestamp("2026-04-20")),  # after stay start
    ])
    attached = preservice.attach_to_episodes(consults, episodes_df)
    assert len(attached) == 1
    assert attached.iloc[0]["SRVC_STRT_DT"] == pd.Timestamp("2026-03-01")
    assert attached.iloc[0]["DAYS_BEFORE_ADMISSION"] == 40


def test_surgery_related_diag_family():
    episodes_df = pd.DataFrame([_episode_row(INDEX_DIAG1_CD="D320")])
    consults = pd.DataFrame([
        _consult_row(DIAG1_CD="D320"),       # exact index
        _consult_row(DIAG1_CD="M5416"),      # related prefix
        _consult_row(DIAG1_CD="D492"),       # related code
        _consult_row(DIAG1_CD="J189"),       # unrelated
    ])
    attached = preservice.attach_to_episodes(consults, episodes_df)
    assert set(attached["DIAG1_CD"]) == {"D320", "M5416", "D492"}


def test_meeting_dedupe_and_other_surgeon_exclusion():
    episodes_df = pd.DataFrame([_episode_row()])
    consults = pd.DataFrame([
        _consult_row(REND_NPI="222", BILL_TIN="TIN-B", PROC_CD="99214"),
        _consult_row(REND_NPI="222", BILL_TIN="TIN-B", PROC_CD="99213"),  # same meeting
        _consult_row(REND_NPI="111", BILL_TIN="TIN-X"),  # index surgeon
        _consult_row(REND_NPI="333", BILL_TIN="TIN-A"),  # same index org
        _consult_row(REND_NPI="444", BILL_TIN="TIN-C", SRVC_STRT_DT=pd.Timestamp("2026-02-15")),
    ])
    attached = preservice.attach_to_episodes(consults, episodes_df)
    meetings = preservice.build_meetings(attached)
    assert len(meetings) == 4  # 222 deduped to one; 111, 333, 444
    other = meetings[meetings["IS_OTHER_SURGEON"]]
    assert set(other["REND_NPI"].astype(str)) == {"222", "444"}

    agg = preservice.aggregate_preservice(episodes_df, meetings)
    row = agg.iloc[0]
    assert row["PRESERVICE_CONSULT_COUNT"] == 4
    assert row["PRESERVICE_OTHER_SURGEON_COUNT"] == 2
    assert bool(row["PRESERVICE_MULTI_SURGEON"]) is True


def test_scope_limited_to_pilot_episodes(built):
    _, o = built
    assert len(o["index_episodes"]) == 16
    assert "preservice_consults" in o
    assert "PRESERVICE_CONSULT_COUNT" in o["episode_summary"].columns
    assert set(o["episode_summary"]["EPISODE_ID"]) == set(o["index_episodes"]["EPISODE_ID"])


def test_current_extract_has_zero_pre_admission_for_pilot(built):
    """Current Excel-derived CSV has no true pre-STAY_START office E&M for the 16."""
    _, o = built
    s = o["episode_summary"]
    assert (s["PRESERVICE_CONSULT_COUNT"] == 0).all()
    assert (s["PRESERVICE_OTHER_SURGEON_COUNT"] == 0).all()
    assert (~s["PRESERVICE_MULTI_SURGEON"]).all()
    assert o["preservice_consults"].empty
    assert config.PRESERVICE_OFFICE_CSV.exists()


def test_build_preservice_synthetic_tmp(tmp_path):
    episodes_df = pd.DataFrame([
        _episode_row(),
        _episode_row(EPISODE_ID="E002", id="1002", INDEX_REND_NPI="999", BILL_TIN="TIN-Z"),
    ])
    csv = tmp_path / "office.csv"
    pd.DataFrame([
        _consult_row(),
        _consult_row(id="1002", REND_NPI="555", BILL_TIN="TIN-Y", DIAG1_CD="G950"),
        _consult_row(id="9999", REND_NPI="777"),  # not a pilot member
    ]).to_csv(csv, index=False)

    out = preservice.build_preservice(episodes_df, path=csv)
    assert len(out["preservice_consults"]) == 2
    by_ep = out["preservice_summary"].set_index("EPISODE_ID")
    assert by_ep.loc["E001", "PRESERVICE_CONSULT_COUNT"] == 1
    assert by_ep.loc["E001", "PRESERVICE_OTHER_SURGEON_COUNT"] == 1
    assert by_ep.loc["E002", "PRESERVICE_CONSULT_COUNT"] == 1
    assert by_ep.loc["E002", "PRESERVICE_OTHER_SURGEON_COUNT"] == 1


def test_preservice_metrics_helpers():
    from src import metrics as m

    summary = pd.DataFrame({
        "EPISODE_ID": ["E1", "E2", "E3"],
        "PRESERVICE_CONSULT_COUNT": [0, 1, 3],
        "PRESERVICE_OTHER_SURGEON_COUNT": [0, 1, 2],
        "PRESERVICE_MULTI_SURGEON": [False, True, True],
        "POSTOP_ALLOWED": [1000.0, 2000.0, 3000.0],
        "POSTOP_PAID_LINES": [1, 1, 1],
    })
    stats = m.preservice_overview(summary)
    assert stats["n"] == 3
    assert stats["median_consults"] == 1
    assert stats["share_other_surgeon"] == pytest.approx(2 / 3)
    assert stats["all_zero"] is False
    dist = m.consult_count_distribution(summary)
    assert list(dist["EPISODES"]) == [1, 1, 1]
    buckets = m.postop_by_consult_bucket(summary)
    assert list(buckets["CONSULT_BUCKET"]) == ["0", "1", "2+"]
    assert buckets.loc[buckets["CONSULT_BUCKET"] == "2+", "MEDIAN_POSTOP_ALLOWED"].iloc[0] == 3000.0
