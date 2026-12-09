"""Pre-service office consultation metrics for the 16 pilot episodes.

Window: [STAY_START - 180 days, STAY_START). One consultation = one doctor meeting
(service date + rendering NPI). Other surgeons exclude the index surgeon NPI and the
index billing org (BILL_TIN).
"""
from pathlib import Path

import pandas as pd

from src import config


MEETING_COLS = [
    "EPISODE_ID", "SRVC_STRT_DT", "REND_NPI", "PROC_CD", "PLSRV_CD", "BILL_TIN",
    "DIAG1_CD", "DIAG1_DESC", "DAYS_BEFORE_ADMISSION", "INDEX_REND_NPI",
    "INDEX_BILL_TIN", "IS_OTHER_SURGEON",
]


def _norm_id(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _surgery_related_diag(diag, index_diag):
    d = "" if pd.isna(diag) else str(diag).strip().upper()
    idx = "" if pd.isna(index_diag) else str(index_diag).strip().upper()
    if not d:
        return False
    if idx and d == idx:
        return True
    if d in config.RELATED_DIAG_CODES:
        return True
    return any(d.startswith(p) for p in config.RELATED_DIAG_PREFIXES)


def load_office_consults(path=config.PRESERVICE_OFFICE_CSV):
    """Load the office E&M extract; keep identifiers as text."""
    path = Path(path) if path is not None else None
    if path is None or not path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = raw.apply(lambda s: s.str.strip())
    df = df.mask(df.isin(["", "null", "NULL"]))
    if "MBR_PTY_ID" in df.columns:
        df["id"] = _norm_id(df["MBR_PTY_ID"])
    elif "id" in df.columns:
        df["id"] = _norm_id(df["id"])
    else:
        return pd.DataFrame()
    for col in ["SRVC_STRT_DT", "INDEX_SRVC_DT", "PROC_DT", "BTH_DT"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def filter_office_em(df):
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.iloc[0:0].copy()
    return df[
        df["PROC_CD"].astype(str).isin(config.PRESERVICE_EM_CPTS)
        & df["PLSRV_CD"].astype(str).isin(config.PRESERVICE_POS_CODES)
    ].reset_index(drop=True)


def attach_to_episodes(consults, episodes):
    """Attach office rows to pilot episodes using the pre-admission window.

    Join on member id. Keep a row only when service date is in
    [STAY_START - lookback, STAY_START). When the sheet INDEX_SRVC_DT is
    present it must equal the episode INDEX_SRVC_DT (no member-only fallback).
    Rows with a null sheet index date still attach by member and window.
    """
    if consults is None or consults.empty or episodes is None or episodes.empty:
        return pd.DataFrame()

    ep = episodes.copy()
    ep["id"] = _norm_id(ep["id"])
    ep["STAY_START"] = pd.to_datetime(ep["STAY_START"]).dt.normalize()
    ep["INDEX_SRVC_DT"] = pd.to_datetime(ep["INDEX_SRVC_DT"]).dt.normalize()
    ep = ep[["EPISODE_ID", "id", "STAY_START", "INDEX_SRVC_DT", "INDEX_REND_NPI",
             "BILL_TIN", "INDEX_DIAG1_CD"]].drop_duplicates("EPISODE_ID")
    ep = ep.rename(columns={"BILL_TIN": "INDEX_BILL_TIN", "INDEX_SRVC_DT": "EP_INDEX_SRVC_DT"})

    c = consults.copy()
    c["id"] = _norm_id(c["id"])
    c["SRVC_STRT_DT"] = pd.to_datetime(c["SRVC_STRT_DT"]).dt.normalize()
    if "INDEX_SRVC_DT" in c.columns:
        c["PRE_INDEX_SRVC_DT"] = pd.to_datetime(c["INDEX_SRVC_DT"]).dt.normalize()
    else:
        c["PRE_INDEX_SRVC_DT"] = pd.NaT
    c = c.rename(columns={"BILL_TIN": "CONSULT_BILL_TIN"})

    keep_c = [col for col in [
        "id", "SRVC_STRT_DT", "PRE_INDEX_SRVC_DT", "PROC_CD", "PLSRV_CD", "REND_NPI",
        "CONSULT_BILL_TIN", "DIAG1_CD", "DIAG1_DESC",
    ] if col in c.columns]
    merged = c[keep_c].merge(ep, on="id", how="inner")
    merged["DAYS_BEFORE_ADMISSION"] = (merged["STAY_START"] - merged["SRVC_STRT_DT"]).dt.days
    merged = merged[merged["DAYS_BEFORE_ADMISSION"].between(1, config.PRESERVICE_LOOKBACK_DAYS)]
    if merged.empty:
        return merged.reset_index(drop=True)

    merged = merged[merged.apply(
        lambda r: _surgery_related_diag(r.get("DIAG1_CD"), r.get("INDEX_DIAG1_CD")), axis=1)]
    if merged.empty:
        return merged.reset_index(drop=True)

    date_ok = merged["PRE_INDEX_SRVC_DT"].isna() | (
        merged["PRE_INDEX_SRVC_DT"] == merged["EP_INDEX_SRVC_DT"])
    merged = merged.loc[date_ok]
    return merged.reset_index(drop=True)


def build_meetings(attached):
    """One row per doctor meeting: episode + service date + rendering NPI."""
    if attached is None or attached.empty:
        return pd.DataFrame(columns=MEETING_COLS)

    df = attached.copy()
    df["REND_NPI"] = df["REND_NPI"].astype("string")
    df = df[df["REND_NPI"].notna() & (df["REND_NPI"].astype(str).str.strip() != "")]
    if df.empty:
        return pd.DataFrame(columns=MEETING_COLS)

    key = ["EPISODE_ID", "SRVC_STRT_DT", "REND_NPI"]
    g = df.sort_values(key + ["PROC_CD"]).groupby(key, as_index=False).agg({
        "PROC_CD": "first",
        "PLSRV_CD": "first",
        "CONSULT_BILL_TIN": "first",
        "DIAG1_CD": "first",
        "DIAG1_DESC": "first",
        "DAYS_BEFORE_ADMISSION": "first",
        "INDEX_REND_NPI": "first",
        "INDEX_BILL_TIN": "first",
    })
    g = g.rename(columns={"CONSULT_BILL_TIN": "BILL_TIN"})
    same_surgeon = g["REND_NPI"].astype(str) == g["INDEX_REND_NPI"].astype(str)
    same_org = g["BILL_TIN"].fillna("").astype(str) == g["INDEX_BILL_TIN"].fillna("").astype(str)
    # Empty consult TIN should not auto-match empty index TIN as "same org".
    both_tin = g["BILL_TIN"].notna() & g["INDEX_BILL_TIN"].notna()
    g["IS_OTHER_SURGEON"] = ~(same_surgeon | (both_tin & same_org))
    return g[MEETING_COLS].sort_values(["EPISODE_ID", "SRVC_STRT_DT", "REND_NPI"]).reset_index(drop=True)


def aggregate_preservice(episodes, meetings):
    """Per-episode consult and other-surgeon counts (zeros for episodes with none)."""
    base = episodes[["EPISODE_ID"]].drop_duplicates().copy()
    if meetings is None or meetings.empty:
        base["PRESERVICE_CONSULT_COUNT"] = 0
        base["PRESERVICE_OTHER_SURGEON_COUNT"] = 0
        base["PRESERVICE_MULTI_SURGEON"] = False
        return base

    counts = meetings.groupby("EPISODE_ID").size().rename("PRESERVICE_CONSULT_COUNT")
    other = (
        meetings.loc[meetings["IS_OTHER_SURGEON"]]
        .groupby("EPISODE_ID")["REND_NPI"].nunique()
        .rename("PRESERVICE_OTHER_SURGEON_COUNT")
    )
    out = base.merge(counts, on="EPISODE_ID", how="left").merge(other, on="EPISODE_ID", how="left")
    out["PRESERVICE_CONSULT_COUNT"] = out["PRESERVICE_CONSULT_COUNT"].fillna(0).astype(int)
    out["PRESERVICE_OTHER_SURGEON_COUNT"] = out["PRESERVICE_OTHER_SURGEON_COUNT"].fillna(0).astype(int)
    out["PRESERVICE_MULTI_SURGEON"] = out["PRESERVICE_OTHER_SURGEON_COUNT"] >= 1
    return out


def build_preservice(episodes, path=config.PRESERVICE_OFFICE_CSV):
    """End-to-end: load → filter → attach → meetings → episode aggregates."""
    raw = load_office_consults(path)
    office = filter_office_em(raw)
    attached = attach_to_episodes(office, episodes)
    meetings = build_meetings(attached)
    agg = aggregate_preservice(episodes, meetings)
    return {"preservice_consults": meetings, "preservice_summary": agg}


VISIT_COLS = [
    "EPISODE_ID", "SRVC_STRT_DT", "PHASE", "DAYS_VS_STAY_START", "PROC_CD", "PLSRV_CD",
    "DIAG1_CD", "DIAG1_DESC", "REND_NPI", "REND_PROV_NM", "BILL_TIN", "BILL_PROV_NM",
    "ALLOWED", "OFFICE_EM", "RELATED", "PROVIDER", "IS_GREEN", "VISIT_COLOR",
]


def _text_series(df, col):
    if col not in df.columns:
        return pd.Series(pd.NA, index=df.index, dtype="string")
    return df[col].astype("string").str.strip()


def _provider_series(rend_npi, index_npi, bill_tin, index_tin):
    """Index surgeon if NPIs match, else Index org if both TINs match, else Other."""
    rend = rend_npi.astype("string").str.strip()
    idxn = index_npi.astype("string").str.strip()
    tin = bill_tin.astype("string").str.strip()
    itin = index_tin.astype("string").str.strip()
    same_surgeon = rend.notna() & idxn.notna() & (rend != "") & (idxn != "") & (rend == idxn)
    same_org = tin.notna() & itin.notna() & (tin != "") & (itin != "") & (tin == itin)
    provider = pd.Series("Other", index=rend.index, dtype="object")
    provider = provider.mask(same_org, "Index org")
    provider = provider.mask(same_surgeon, "Index surgeon")
    return provider


def build_episode_visits(episodes, path=config.PRESERVICE_ALL_CSV):
    """All pre-service-extract rows for pilot episodes, matched on id and index date.

    PHASE is relative to the index stay. OFFICE_EM is John's CPT/POS filter.
    RELATED uses the spine/neuro procedure list or diagnosis heuristic.
    Green visits are related and billed by someone other than the index surgeon or org.
    """
    raw = load_office_consults(path)
    if raw is None or raw.empty or episodes is None or episodes.empty:
        return pd.DataFrame(columns=VISIT_COLS)
    if "INDEX_SRVC_DT" not in raw.columns or "SRVC_STRT_DT" not in raw.columns:
        return pd.DataFrame(columns=VISIT_COLS)

    ep = episodes.copy()
    ep["id"] = _norm_id(ep["id"])
    ep["STAY_START"] = pd.to_datetime(ep["STAY_START"]).dt.normalize()
    ep["STAY_END"] = pd.to_datetime(ep["STAY_END"]).dt.normalize()
    ep["EP_INDEX_SRVC_DT"] = pd.to_datetime(ep["INDEX_SRVC_DT"]).dt.normalize()
    ep = ep[[
        "EPISODE_ID", "id", "STAY_START", "STAY_END", "EP_INDEX_SRVC_DT",
        "INDEX_REND_NPI", "BILL_TIN", "INDEX_DIAG1_CD",
    ]].drop_duplicates("EPISODE_ID")
    ep = ep.rename(columns={"BILL_TIN": "INDEX_BILL_TIN"})

    c = raw.copy()
    c["id"] = _norm_id(c["id"])
    c["SRVC_STRT_DT"] = pd.to_datetime(c["SRVC_STRT_DT"]).dt.normalize()
    c["PRE_INDEX_SRVC_DT"] = pd.to_datetime(c["INDEX_SRVC_DT"]).dt.normalize()

    merged = c.merge(ep, on="id", how="inner")
    merged = merged[
        merged["PRE_INDEX_SRVC_DT"].notna()
        & (merged["PRE_INDEX_SRVC_DT"] == merged["EP_INDEX_SRVC_DT"])
    ]
    if merged.empty:
        return pd.DataFrame(columns=VISIT_COLS)

    srvc = merged["SRVC_STRT_DT"]
    phase = pd.Series(pd.NA, index=merged.index, dtype="object")
    phase = phase.mask(srvc < merged["STAY_START"], "Before stay")
    phase = phase.mask(srvc.between(merged["STAY_START"], merged["STAY_END"]), "During stay")
    phase = phase.mask(srvc > merged["STAY_END"], "After discharge")
    merged["PHASE"] = phase
    merged["DAYS_VS_STAY_START"] = (srvc - merged["STAY_START"]).dt.days.astype("Int64")

    if "COV_ALLW_CONTR_AMT" in merged.columns:
        merged["ALLOWED"] = pd.to_numeric(merged["COV_ALLW_CONTR_AMT"], errors="coerce")
    else:
        merged["ALLOWED"] = pd.NA

    proc = _text_series(merged, "PROC_CD")
    pos = _text_series(merged, "PLSRV_CD")
    merged["PROC_CD"] = proc
    merged["PLSRV_CD"] = pos
    merged["OFFICE_EM"] = proc.isin(config.PRESERVICE_EM_CPTS) & pos.isin(config.PRESERVICE_POS_CODES)

    related_proc = proc.isin(config.RELATED_PROC_CODES)
    related_diag = [
        _surgery_related_diag(d, i)
        for d, i in zip(merged.get("DIAG1_CD", pd.Series(pd.NA, index=merged.index)),
                        merged["INDEX_DIAG1_CD"])
    ]
    merged["RELATED"] = (related_proc.to_numpy() | pd.Series(related_diag, index=merged.index).to_numpy())

    merged["PROVIDER"] = _provider_series(
        _text_series(merged, "REND_NPI"),
        merged["INDEX_REND_NPI"],
        _text_series(merged, "BILL_TIN"),
        merged["INDEX_BILL_TIN"],
    )
    merged["IS_GREEN"] = merged["RELATED"] & (merged["PROVIDER"] == "Other")
    merged["VISIT_COLOR"] = "Red"
    merged.loc[merged["RELATED"] & (merged["PROVIDER"] != "Other"), "VISIT_COLOR"] = "Amber"
    merged.loc[merged["IS_GREEN"], "VISIT_COLOR"] = "Green"
    merged["OFFICE_EM"] = merged["OFFICE_EM"].astype(bool)
    merged["RELATED"] = merged["RELATED"].astype(bool)
    merged["IS_GREEN"] = merged["IS_GREEN"].astype(bool)

    for col in VISIT_COLS:
        if col not in merged.columns:
            merged[col] = pd.NA
    out = merged[VISIT_COLS].sort_values(
        ["EPISODE_ID", "SRVC_STRT_DT"], kind="mergesort"
    ).reset_index(drop=True)
    return out
