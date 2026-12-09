"""Streamlit dashboard for the postoperative cost pilot. Native components only.

Run with:  streamlit run src/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, metrics  # noqa: E402
from src.episodes import build_major_events, episode_summary, read_outputs  # noqa: E402

# Bin edges in dollars; chart x-axis is those edges / 1000 (unit: $1,000).
COST_BINS = [-float("inf"), 0, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, float("inf")]
# Upper edge of each bin in $1,000; last bin is open-ended (>$100k → ">100").
COST_AXIS_K = ["0", "1", "5", "10", "25", "50", "100", ">100"]
SMALL_SAMPLE = 5

# printf-style format works on older Streamlit; named "dollar" needs >= 1.43
MONEY = st.column_config.NumberColumn(format="$%.2f")


def money_config(df):
    return {c: MONEY for c in df.columns if "ALLOWED" in c or c == "ALLOWED"}


def show_table(df, **kwargs):
    st.dataframe(df, hide_index=True, column_config=money_config(df), **kwargs)


def highlight_relatedness(row):
    """Row colors via pandas Styler (no custom CSS). Related = green, Unrelated = light red; text black."""
    relatedness = str(row.get("RELATEDNESS", "")).strip()
    if relatedness == "Related":
        style = "background-color: #d4edda; color: #000000"
    elif relatedness == "Unrelated":
        style = "background-color: #f8d7da; color: #000000"
    else:
        return [""] * len(row)
    return [style] * len(row)


def show_relatedness_table(df, **kwargs):
    """Drill-down event table with Related / Unrelated row highlighting."""
    if df is None or df.empty:
        show_table(df, **kwargs)
        return
    styled = df.reset_index(drop=True).style.apply(highlight_relatedness, axis=1)
    money_cols = [c for c in df.columns if "ALLOWED" in c or c == "ALLOWED"]
    if money_cols:
        styled = styled.format({c: "${:,.2f}" for c in money_cols}, na_rep="")
    st.dataframe(styled, hide_index=True, column_config=money_config(df), **kwargs)


VISIT_VIEW_COLS = [
    "SRVC_STRT_DT", "PHASE", "DAYS_VS_STAY_START", "PROC_CD", "PLSRV_CD",
    "DIAG1_CD", "DIAG1_DESC", "REND_NPI", "REND_PROV_NM", "BILL_TIN", "BILL_PROV_NM",
    "ALLOWED", "OFFICE_EM", "RELATED", "PROVIDER",
]
VISIT_COLOR_STYLE = {
    "Green": "background-color: #d4edda; color: #000000",
    "Amber": "background-color: #fff3cd; color: #000000",
    "Red": "background-color: #f8d7da; color: #000000",
}
VISIT_COLOR_CAPTION = (
    "Green = surgery-related and not the index surgeon/org; "
    "Amber = surgery-related, index surgeon/org; Red = unrelated. "
    "Relatedness is a spine/neuro heuristic, not clinical adjudication."
)


def show_visit_table(df):
    """Episode visit rows colored from VISIT_COLOR (column kept off the display)."""
    if df is None or df.empty:
        show_table(df)
        return
    colors = (
        df["VISIT_COLOR"].astype(str).str.strip().reset_index(drop=True)
        if "VISIT_COLOR" in df.columns else pd.Series([""] * len(df))
    )
    view = df[[c for c in VISIT_VIEW_COLS if c in df.columns]].reset_index(drop=True)

    def _paint(row):
        style = VISIT_COLOR_STYLE.get(str(colors.iloc[row.name]).strip(), "")
        return [style] * len(row)

    styled = view.style.apply(_paint, axis=1)
    if "ALLOWED" in view.columns:
        styled = styled.format({"ALLOWED": "${:,.2f}"}, na_rep="")
    st.dataframe(styled, hide_index=True, column_config=money_config(view))


def fmt_money(x):
    return f"${x:,.0f}" if pd.notna(x) else "n/a"


def org_label(tin, names, index_orgs=None):
    name = names.get(tin, "")
    label = name if pd.notna(name) and str(name).strip() else str(tin)
    if index_orgs is not None and tin in index_orgs:
        label = f"{label} (index surgery)"
    return label


@st.cache_data
def load():
    return read_outputs()


st.set_page_config(page_title="Postoperative Cost", layout="wide")
st.title("Postoperative Cost Analysis")
st.caption(
    "Exploratory cost and utilization view. "
    "The index episode is the full hospitalization tied to CPT 63280 (or the surgery day if not inpatient). "
    "Follow-up starts after discharge. Major events are flagged with a spine/neuro family heuristic "
    "(Related / Unrelated); that is not clinical adjudication."
)

data = load()
episodes = data["index_episodes"]
followup = data["followup_claims"]
sameday = data.get("sameday_claims", followup.iloc[0:0].copy())
preservice_consults = data.get("preservice_consults", pd.DataFrame())
episode_visits = data.get("episode_visits", pd.DataFrame())
if episode_visits is None:
    episode_visits = pd.DataFrame()
_pre_cols = [
    "EPISODE_ID", "PRESERVICE_CONSULT_COUNT", "PRESERVICE_OTHER_SURGEON_COUNT",
    "PRESERVICE_MULTI_SURGEON",
]
_stored_summary = data.get("episode_summary")
_preservice_lookup = (
    _stored_summary[_pre_cols].drop_duplicates("EPISODE_ID")
    if _stored_summary is not None and "PRESERVICE_CONSULT_COUNT" in getattr(_stored_summary, "columns", [])
    else pd.DataFrame(columns=_pre_cols)
)

# ---------------- Sidebar ----------------
sb = st.sidebar
sb.header("Filters")
sb.selectbox("Index CPT", sorted(episodes["INDEX_CPT"].unique()))
window = sb.select_slider(
    "Follow-up window (days after discharge)",
    options=config.WINDOWS,
    value=config.DEFAULT_WINDOW,
)
ages = sb.multiselect("Age group", sorted(episodes["AGE_GROUP"].unique()))
diags = sb.multiselect("Index diagnosis (DIAG1)", sorted(episodes["INDEX_DIAG1_CD"].dropna().unique()))

org_name_lookup = (
    episodes[["BILL_TIN", "BILL_PROV_NM"]].dropna(subset=["BILL_TIN"])
    .drop_duplicates("BILL_TIN").set_index("BILL_TIN")["BILL_PROV_NM"]
)
org_choices = sorted(episodes["BILL_TIN"].dropna().unique(), key=lambda t: org_label(t, org_name_lookup).lower())
orgs = sb.multiselect(
    "Billing Organization",
    org_choices,
    format_func=lambda t: org_label(t, org_name_lookup),
)
complete_only = sb.checkbox(f"Only episodes with full {window}-day observation", value=False)
exclude_conflict = sb.checkbox("Exclude episodes with identity conflicts", value=False)
exclude_denied_index = sb.checkbox("Exclude episodes with no eligible index stay dollars", value=False)

summary = episode_summary(episodes, followup, sameday, window)
if len(_preservice_lookup):
    summary = summary.drop(columns=[c for c in _pre_cols if c != "EPISODE_ID" and c in summary.columns],
                           errors="ignore")
    summary = summary.merge(_preservice_lookup, on="EPISODE_ID", how="left")
for _c in ["PRESERVICE_CONSULT_COUNT", "PRESERVICE_OTHER_SURGEON_COUNT"]:
    if _c not in summary.columns:
        summary[_c] = 0
    summary[_c] = summary[_c].fillna(0).astype(int)
if "PRESERVICE_MULTI_SURGEON" not in summary.columns:
    summary["PRESERVICE_MULTI_SURGEON"] = summary["PRESERVICE_OTHER_SURGEON_COUNT"] >= 1
else:
    summary["PRESERVICE_MULTI_SURGEON"] = summary["PRESERVICE_MULTI_SURGEON"].fillna(False).astype(bool)
mask = pd.Series(True, index=summary.index)
if ages:
    mask &= summary["AGE_GROUP"].isin(ages)
if diags:
    mask &= summary["INDEX_DIAG1_CD"].isin(diags)
if orgs:
    mask &= summary["BILL_TIN"].isin(orgs)
if complete_only:
    mask &= summary["COMPLETE_FOLLOWUP"]
if exclude_conflict:
    mask &= ~summary["IDENTITY_CONFLICT"]
if exclude_denied_index:
    mask &= ~summary["INDEX_ALL_DENIED"]
summary = summary[mask].reset_index(drop=True)
fu = followup[followup["EPISODE_ID"].isin(summary["EPISODE_ID"])]
ev = build_major_events(fu, window, episodes=summary)

sb.caption(f"{len(summary)} of {len(episodes)} index episodes selected.")

if summary.empty:
    st.info("No episodes match the current filters. Widen the filters in the sidebar.")
    st.stop()

tab1, tab2 = st.tabs(["Overview", "Drill Down"])

# ---------------- Tab 1: Overview ----------------
with tab1:
    st.subheader(f"Overview — CPT {config.INDEX_CPT}, {window}-day window after discharge")
    cpt_stat = metrics.cost_stat_series(summary, "INDEX_CPT_ALLOWED")
    index_stat = metrics.cost_stat_series(summary, "INDEX_ALLOWED")
    postop_stat = metrics.cost_stat_series(summary, "POSTOP_ALLOWED")
    total_stat = metrics.cost_stat_series(summary, "TOTAL_ALLOWED")

    c = st.columns(5)
    c[0].metric("Index episodes", len(summary))
    c[1].metric("Median index CPT (63280)", fmt_money(cpt_stat.median()))
    c[2].metric("Median index hospitalization", fmt_money(index_stat.median()))
    c[3].metric(f"Median postop allowed ({window}d)", fmt_money(postop_stat.median()))
    c[4].metric("Median total allowed", fmt_money(total_stat.median()))
    st.caption(
        "Three cost components: Index CPT = CPT 63280 lines only; "
        "Index hospitalization = full stay; Postoperative = after discharge. "
        "Total = hospitalization + postoperative (CPT is not added again)."
    )

    stats = metrics.burden_stats(summary)

    def md_money(x):
        return fmt_money(x).replace("$", r"\$")

    excluded_postop = int(postop_stat.isna().sum())
    st.caption(
        "Postoperative Allowed Amount Statistics (after discharge): "
        f"P25: {md_money(stats['p25'])} | "
        f"P75: {md_money(stats['p75'])} | "
        f"Min: {md_money(stats['min'])} | "
        f"Max: {md_money(stats['max'])} | "
        f"Mean: {md_money(stats['mean'])} "
        f"({stats['n']} episodes with positive allowed; {excluded_postop} excluded from cost statistics)"
    )

    st.markdown("**Allowed amount by cost component**")
    split = metrics.cost_component_split(summary).set_index("Component")[["TOTAL_ALLOWED"]]
    st.bar_chart(split)

    left, right = st.columns(2)
    with left:
        st.markdown(
            f"**Episodes by postoperative allowed cost ({window} days after discharge)**"
        )
        st.caption("X-axis is postoperative allowed in $1,000, ascending. >100 means more than $100,000.")
        dist_source = postop_stat.dropna()
        dist = pd.cut(dist_source, COST_BINS, labels=COST_AXIS_K)
        counts = dist.value_counts().reindex(COST_AXIS_K).fillna(0).astype(int)
        cost_dist = pd.DataFrame({
            "Postop allowed ($1,000)": pd.Categorical(
                COST_AXIS_K, categories=COST_AXIS_K, ordered=True
            ),
            "Episodes": counts.to_numpy(),
        })
        st.bar_chart(cost_dist, x="Postop allowed ($1,000)", y="Episodes")
    with right:
        st.markdown("**Major follow-up events** (heuristic Related / Unrelated; not quality scores)")
        st.caption(
            "Related uses the spine/neuro family list, exact index DIAG1 match, or index CPT repeat. "
            "Not clinical adjudication."
        )
        show_relatedness_table(metrics.major_event_summary(ev))
        st.caption("Row colors: Related = light green · Unrelated = light red.")
        related_n = int(ev["RELATED_TO_INDEX"].sum()) if len(ev) and "RELATED_TO_INDEX" in ev else 0
        unrelated_n = int(len(ev) - related_n) if len(ev) else 0
        c2 = st.columns(4)
        c2[0].metric("Related events", related_n)
        c2[1].metric("Unrelated events", unrelated_n)
        c2[2].metric("Episodes with later inpatient", int((summary["SUBSEQUENT_INPATIENT_EVENTS"] > 0).sum()))
        c2[3].metric("Episodes with later OP surgery", int((summary["OUTPATIENT_SURGERY_EVENTS"] > 0).sum()))

    left, right = st.columns(2)
    with left:
        st.markdown("**By age group** (episode counts; age is context, not risk adjustment)")
        show_table(metrics.by_age_group(summary))
    with right:
        st.markdown("**By Billing Organization** (episodes attributed to the surgery's billing organization)")
        show_table(metrics.index_org_outcomes(summary))

    st.markdown("**By index diagnosis**")
    show_table(metrics.by_index_diag(summary))

    st.markdown("---")
    st.markdown("**Pre-service office consultations** (180 days before admission)")
    st.caption(
        "One consultation = one doctor meeting (service date + rendering NPI) with office E&M CPT "
        "99202-99205 / 99212-99215 and POS 02/2/10/11/19/22, surgery-related DIAG1 only. "
        "Other surgeons are distinct rendering NPIs excluding the index surgeon and the index BILL_TIN."
    )
    pre_stats = metrics.preservice_overview(summary)
    pc = st.columns(4)
    pc[0].metric("Median consult count", f"{pre_stats['median_consults']:.0f}" if pd.notna(pre_stats["median_consults"]) else "n/a")
    pc[1].metric("Median other-surgeon count", f"{pre_stats['median_other_surgeons']:.0f}" if pd.notna(pre_stats["median_other_surgeons"]) else "n/a")
    pc[2].metric("% with ≥1 other surgeon", f"{100 * pre_stats['share_other_surgeon']:.0f}%")
    pc[3].metric("Episodes in view", pre_stats["n"])
    if pre_stats["all_zero"]:
        st.warning(config.PRESERVICE_DATA_CAVEAT)

    left, right = st.columns(2)
    with left:
        st.markdown("**Episodes by pre-service consult count**")
        dist = metrics.consult_count_distribution(summary)
        st.bar_chart(dist, x="CONSULT_BUCKET", y="EPISODES")
    with right:
        st.markdown("**Median postop allowed by consult-count bucket**")
        show_table(metrics.postop_by_consult_bucket(summary))

    st.markdown("**Outside related office visits (John's filter, not pre-service)**")
    outside = metrics.outside_office_meetings(episode_visits)
    if len(outside):
        outside = outside[outside["EPISODE_ID"].isin(set(summary["EPISODE_ID"]))]
    if outside is None or outside.empty:
        st.info("No outside related office visits for the selected episodes.")
    else:
        show_table(outside)
    st.caption(
        "These visits occur after surgery and are not pre-admission consults. "
        "Each meeting is one service date plus rendering NPI."
    )

# ---------------- Tab 2: Drill Down ----------------
with tab2:
    st.subheader("Episode timeline")
    drill_cpt = metrics.cost_stat_series(summary, "INDEX_CPT_ALLOWED")
    drill_index = metrics.cost_stat_series(summary, "INDEX_ALLOWED")
    drill_postop = metrics.cost_stat_series(summary, "POSTOP_ALLOWED")
    drill_total = metrics.cost_stat_series(summary, "TOTAL_ALLOWED")
    labels = {
        r.EPISODE_ID: (
            f"{r.EPISODE_ID} — surgery {r.INDEX_SRVC_DT:%Y-%m-%d}, "
            f"discharge {pd.Timestamp(r.STAY_END):%Y-%m-%d}, "
            f"postop {fmt_money(drill_postop.loc[i])}"
        )
        for i, r in summary.iterrows()
    }
    ep_id = st.selectbox("Episode", list(labels), format_func=labels.get)
    ep_row = summary["EPISODE_ID"] == ep_id
    ep = summary[ep_row].iloc[0]
    ep_idx = summary.index[ep_row][0]

    c = st.columns(5)
    c[0].metric("Index CPT (63280)", fmt_money(drill_cpt.loc[ep_idx]))
    c[1].metric("Index hospitalization", fmt_money(drill_index.loc[ep_idx]))
    c[2].metric(f"Postop allowed ({window}d)", fmt_money(drill_postop.loc[ep_idx]))
    c[3].metric("Total allowed", fmt_money(drill_total.loc[ep_idx]))
    c[4].metric("Postop claim lines", int(ep["POSTOP_LINES"]))
    stay_label = "inpatient" if bool(ep.get("INPATIENT", True)) else "surgery-day (not inpatient)"
    st.caption(
        f"Billing Organization {ep['BILL_PROV_NM']} · index surgeon NPI {ep['INDEX_REND_NPI']} · "
        f"index diagnosis {ep['INDEX_DIAG1_CD']} {ep['INDEX_DIAG1_DESC']} · "
        f"stay {pd.Timestamp(ep['STAY_START']):%Y-%m-%d} to {pd.Timestamp(ep['STAY_END']):%Y-%m-%d} "
        f"({stay_label}, LOS {int(ep['LOS_DAYS'])} days)"
    )

    pc = st.columns(2)
    pc[0].metric("Pre-service consults (180d)", int(ep.get("PRESERVICE_CONSULT_COUNT", 0)))
    pc[1].metric("Other surgeons/orgs", int(ep.get("PRESERVICE_OTHER_SURGEON_COUNT", 0)))
    if int(ep.get("PRESERVICE_CONSULT_COUNT", 0)) == 0 and metrics.preservice_overview(summary)["all_zero"]:
        st.caption(config.PRESERVICE_DATA_CAVEAT)

    st.markdown("**Pre-service office meetings** (before STAY_START)")
    ep_meetings = (
        preservice_consults[preservice_consults["EPISODE_ID"] == ep_id]
        if len(preservice_consults) else preservice_consults
    )
    if ep_meetings is None or ep_meetings.empty:
        st.info("No pre-admission office E&M meetings for this episode in the current extract.")
    else:
        meet_cols = [
            "SRVC_STRT_DT", "DAYS_BEFORE_ADMISSION", "PROC_CD", "PLSRV_CD", "REND_NPI",
            "BILL_TIN", "DIAG1_CD", "DIAG1_DESC", "IS_OTHER_SURGEON",
        ]
        show_table(ep_meetings[[c for c in meet_cols if c in ep_meetings.columns]])

    st.markdown("**All visits in pre-service extract (this episode)**")
    if len(episode_visits) and "EPISODE_ID" in episode_visits.columns:
        ep_visits = episode_visits[episode_visits["EPISODE_ID"] == ep_id]
    else:
        ep_visits = episode_visits.iloc[0:0] if episode_visits is not None else pd.DataFrame()
    if ep_visits is None or ep_visits.empty:
        st.info("This episode is not in the pre-service extract (E003, E006 are absent).")
    else:
        vrow = metrics.episode_visit_summary(ep_visits)
        v = vrow.iloc[0] if len(vrow) else None
        vc = st.columns(4)
        vc[0].metric("Total visits", int(v["TOTAL_VISITS"]) if v is not None else 0)
        vc[1].metric("Green visits", int(v["GREEN_VISITS"]) if v is not None else 0)
        vc[2].metric("Green office meetings", int(v["GREEN_OFFICE_MEETINGS"]) if v is not None else 0)
        vc[3].metric("Distinct green NPIs", int(v["GREEN_NPIS"]) if v is not None else 0)
        phase_opts = ["Before stay", "During stay", "After discharge"]
        phases = st.multiselect(
            "Phase", phase_opts, default=phase_opts, key="visit_phase_filter",
        )
        vf = st.columns(3)
        office_only = vf[0].checkbox("John office E&M filter only", key="visit_office_em_only")
        related_only = vf[1].checkbox("Surgery-related only", key="visit_related_only")
        other_only = vf[2].checkbox("Other provider only", key="visit_other_provider_only")
        shown = ep_visits[ep_visits["PHASE"].isin(phases)] if len(ep_visits) else ep_visits
        if office_only and "OFFICE_EM" in shown.columns:
            shown = shown.loc[metrics._flag_series(shown["OFFICE_EM"]).to_numpy()]
        if related_only and "RELATED" in shown.columns:
            shown = shown.loc[metrics._flag_series(shown["RELATED"]).to_numpy()]
        if other_only and "PROVIDER" in shown.columns:
            shown = shown[shown["PROVIDER"] == "Other"]
        if shown.empty:
            st.info("No visits match the selected filters.")
        else:
            show_visit_table(shown)
        st.caption(VISIT_COLOR_CAPTION)

    ep_events = ev[ev["EPISODE_ID"] == ep_id] if len(ev) else ev
    st.markdown("**Major follow-up events after discharge**")
    st.caption(
        "Related / Unrelated is a spine/neuro family heuristic for investigation, "
        "not definitive evidence of surgical quality or clinical relatedness. "
        "Row colors: Related = light green · Unrelated = light red."
    )
    relatedness_filter = st.selectbox("Event relatedness", ["All", "Related", "Unrelated"])
    if ep_events is None or ep_events.empty:
        st.info("No subsequent inpatient or outpatient-surgery events in this window.")
    else:
        shown = ep_events
        if relatedness_filter != "All" and "RELATEDNESS" in shown.columns:
            shown = shown[shown["RELATEDNESS"] == relatedness_filter]
        if shown.empty:
            st.info(f"No {relatedness_filter.lower()} major events for this episode in this window.")
        else:
            show_cols = [
                "EVENT_TYPE", "START_DT", "END_DT", "RELATEDNESS", "RELATEDNESS_REASON",
                "LINES", "ALLOWED", "TOP_PROC_CD", "TOP_DIAG1_CD", "TOP_DIAG1_DESC",
            ]
            show_relatedness_table(shown[[c for c in show_cols if c in shown.columns]])

    tl = metrics.timeline(followup, ep_id, window)
    if tl.empty:
        st.info("No post-discharge claim lines in this window.")
    else:
        day_col = "DAYS_AFTER_DISCHARGE" if "DAYS_AFTER_DISCHARGE" in tl.columns else "DAYS_AFTER_SURGERY"
        daily = tl.groupby(day_col)["RUNNING_ALLOWED"].last().reset_index()
        daily = daily.rename(columns={
            day_col: "Days after discharge",
            "RUNNING_ALLOWED": "Running postop allowed ($)",
        })
        st.line_chart(daily, x="Days after discharge", y="Running postop allowed ($)")
        show_table(tl)

    st.markdown("---")
    st.subheader("PostOperative providers")
    org_names = pd.concat([summary[["BILL_TIN", "BILL_PROV_NM"]], fu[["BILL_TIN", "BILL_PROV_NM"]]]) \
                  .dropna().drop_duplicates("BILL_TIN").set_index("BILL_TIN")["BILL_PROV_NM"]
    index_orgs = sorted(summary["BILL_TIN"].dropna().unique())
    org_options = index_orgs + sorted(set(org_names.index) - set(index_orgs))
    org = st.selectbox(
        "Billing Organization",
        org_options,
        format_func=lambda t: org_label(t, org_names, index_orgs),
    )

    org_eps = summary[summary["BILL_TIN"] == org].copy()
    st.markdown(f"**Index surgeries billed by this organization: {len(org_eps)}**")
    if len(org_eps):
        org_eps["INDEX_CPT_ALLOWED"] = metrics.cost_stat_series(org_eps, "INDEX_CPT_ALLOWED")
        org_eps["INDEX_ALLOWED"] = metrics.cost_stat_series(org_eps, "INDEX_ALLOWED")
        org_eps["POSTOP_ALLOWED"] = metrics.cost_stat_series(org_eps, "POSTOP_ALLOWED")
        org_eps["TOTAL_ALLOWED"] = metrics.cost_stat_series(org_eps, "TOTAL_ALLOWED")
        cols = [
            "EPISODE_ID", "INDEX_SRVC_DT", "STAY_END", "INDEX_REND_NPI",
            "INDEX_CPT_ALLOWED", "INDEX_ALLOWED", "POSTOP_ALLOWED", "TOTAL_ALLOWED",
            "POSTOP_LINES", "SUBSEQUENT_INPATIENT_EVENTS", "OUTPATIENT_SURGERY_EVENTS",
            "RELATED_MAJOR_EVENTS", "UNRELATED_MAJOR_EVENTS",
        ]
        show_table(org_eps[[c for c in cols if c in org_eps.columns]])
        if len(org_eps) < SMALL_SAMPLE:
            st.caption(f"Fewer than {SMALL_SAMPLE} episodes.")

    st.markdown("**Follow-up services this organization billed, by servicing NPI** "
                "(these are services the organization billed, not outcomes of its surgeries)")
    br = metrics.billing_rendering(fu, window, org)
    if br.empty:
        st.info("This organization billed no follow-up lines for the selected episodes in this window.")
    else:
        show_table(br)

# ---------------- Notes ----------------
with st.expander("Notes"):
    st.markdown(
        f"- **Index episode:** CPT {config.INDEX_CPT} anchors the case. When POS {config.INPATIENT_POS} is present "
        "on the surgery date, the index is the contiguous inpatient stay (all claim lines from stay start through "
        "discharge). Otherwise the index is the surgery-day claims.\n"
        "- **Three cost components:** Index CPT allowed = CPT 63280 lines only; Index hospitalization allowed = "
        "full stay; Postoperative allowed = after discharge. "
        "Total allowed = hospitalization + postoperative (CPT is not added again).\n"
        f"- **Postoperative:** claims with a service date after discharge, within the {window}-day window, and a "
        "2026 process date.\n"
        "- **Major events:** later POS 21 runs (subsequent inpatient) and POS 22/24 days (outpatient surgery/"
        "facility) are flagged for review. **Related / Unrelated** uses a deterministic spine/neuro DIAG1 prefix "
        "and CPT family list plus exact index DIAG1 / index CPT match. This is not clinical adjudication.\n"
        "- **Cost statistics** omit denied claims and claims with zero allowed amount. Those claims are still "
        "counted separately.\n"
        "- **Pre-service consults:** office E&M (CPT 99202-99205 / 99212-99215; POS 02/2/10/11/19/22) in "
        f"[STAY_START − {config.PRESERVICE_LOOKBACK_DAYS} days, STAY_START), surgery-related DIAG1 only. "
        "One meeting = distinct (service date, rendering NPI). Other surgeons exclude INDEX_REND_NPI and the "
        "index BILL_TIN. Post-index office visits are not treated as pre-service.\n"
        f"- **Pre-service data caveat:** {config.PRESERVICE_DATA_CAVEAT}\n"
        "- **Visit table colors:** Green = surgery-related and not the index surgeon or index org; "
        "Amber = surgery-related, index surgeon or index org; Red = unrelated. "
        "Relatedness is a spine/neuro heuristic, not clinical adjudication. "
        "With episode-matched index dates, this extract has no visit rows before STAY_START.\n"
        "- **Backup branch:** `backup/main-2026-12-09` captures main before this feature landed."
    )
