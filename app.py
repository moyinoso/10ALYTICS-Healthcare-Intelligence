from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Healthcare Capacity Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "04_prepared_data"
OUT = ROOT / "06_analysis_outputs"

st.title("Healthcare Capacity Intelligence")
st.caption("10ALYTICS Global Hackathon | Capacity → Pressure → Recovery → Priority")


st.markdown("""
<style>
:root{--bg:#1b2226;--panel:#222d32;--panel2:#263238;--ink:#e1e7e3;--muted:#9daaa4;--line:rgba(190,205,197,.10);--accent:#789b91;}
.stApp{background:radial-gradient(ellipse at 18% 0%,rgba(83,112,104,.08),transparent 42%),#1b2226;color:var(--ink);}
[data-testid="stHeader"]{background:rgba(27,34,38,.82);backdrop-filter:blur(14px);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#1b272c,#202c31);border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:#dce4df !important;}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#29363b !important;border:1px solid rgba(190,205,197,.13) !important;border-radius:9px !important;}

[data-testid="stSidebar"] [data-baseweb="tag"],[data-baseweb="tag"]{background:#526e67 !important;color:#edf2ed !important;border:1px solid rgba(190,211,201,.12) !important;border-radius:6px !important;}
[data-testid="stSidebar"] [data-baseweb="tag"] *{color:#edf2ed !important;}
[data-testid="stSidebar"] input[type="checkbox"],[data-testid="stSidebar"] input[type="radio"]{accent-color:#789b91 !important;}
[data-testid="stSidebar"] [role="checkbox"] svg,[data-testid="stSidebar"] [role="radio"] svg{color:#789b91 !important;fill:#789b91 !important;}
[data-testid="stSidebar"] [data-baseweb="select"] [data-testid="stMultiSelect"]{accent-color:#789b91 !important;}
[data-baseweb="popover"],[data-baseweb="menu"]{background:#29363b !important;border:1px solid var(--line) !important;}
[role="option"]{background:#29363b !important;color:#e1e8e4 !important;}
[role="option"]:hover{background:#35464a !important;}
h1,h2,h3,h4,p,label{color:var(--ink);}
h1{font-size:2.15rem !important;font-weight:680 !important;letter-spacing:-.04em;}
h2,h3{font-weight:640 !important;letter-spacing:-.02em;}
[data-testid="stCaptionContainer"] p{color:var(--muted) !important;}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(41,55,60,.72),rgba(34,46,51,.74));border:1px solid rgba(190,205,197,.09);border-radius:14px;padding:17px 18px 15px;box-shadow:0 12px 30px rgba(0,0,0,.16),inset 0 1px 0 rgba(255,255,255,.018);min-height:108px;}
[data-testid="stMetricLabel"] p{color:#aebbb5 !important;font-size:.82rem !important;font-weight:550 !important;}
[data-testid="stMetricValue"]{color:#d4e0d9 !important;font-weight:680 !important;font-size:1.75rem !important;}

[data-testid="stPlotlyChart"]{background:transparent !important;border:0 !important;border-radius:15px;padding:0 !important;box-shadow:0 15px 34px rgba(0,0,0,.19);overflow:hidden;}
[data-testid="stPlotlyChart"] iframe{background:transparent !important;border-radius:15px;}
[data-testid="stDataFrame"]{background:rgba(34,46,51,.72);border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:0 10px 26px rgba(0,0,0,.13);}
div.stButton>button{background:#526e67;color:#f0f3ef;border:1px solid rgba(190,211,201,.14);border-radius:8px;padding:.55rem 1rem;font-weight:600;box-shadow:0 6px 16px rgba(0,0,0,.13);}
div.stButton>button:hover{background:#668078;border-color:rgba(190,211,201,.2);color:#fff;}
[data-testid="stAlert"]{background:#28363a;border:1px solid var(--line);border-radius:11px;color:var(--ink);}
.page-kicker{color:#8da69c;text-transform:uppercase;letter-spacing:.13em;font-size:.67rem;font-weight:700;margin-bottom:.3rem;}
.insight-heading{color:#a9beb3;font-weight:680;font-size:1rem;letter-spacing:.01em;margin-bottom:.25rem;}
[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(37,50,55,.58);border-color:var(--line) !important;border-radius:13px;box-shadow:0 12px 28px rgba(0,0,0,.15);}
.block-container{padding-top:1.9rem;padding-bottom:3rem;max-width:1500px;}
@media(max-width:768px){h1{font-size:1.8rem !important;}[data-testid="stMetric"]{padding:12px;min-height:95px;}[data-testid="stMetricValue"]{font-size:1.35rem !important;}}
</style>
""", unsafe_allow_html=True)

CHART_PALETTE = ["#83a99f", "#8da5b2", "#b1a78f", "#9b9eaa", "#91a58f",
                 "#a98f86", "#789398", "#a4aaa0", "#9b8fa0", "#b3a58f"]
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = CHART_PALETTE
px.defaults.template = px.defaults.template

px.defaults.width = None
px.defaults.height = 420


@st.cache_data
def add_trend_and_correlation(fig, frame, x_col, y_col):
    clean = frame[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) >= 3 and clean[x_col].nunique() > 1:
        x = clean[x_col].to_numpy(dtype=float)
        y = clean[y_col].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 100)
        fig.add_scatter(
            x=x_line, y=slope * x_line + intercept, mode="lines",
            name="Overall trend", line=dict(color="#d0c7ad", width=2, dash="dash"),
            hoverinfo="skip"
        )
        corr = np.corrcoef(x, y)[0, 1] if len(x) > 1 else np.nan
        corr_text = f"Correlation: {corr:.2f}" if np.isfinite(corr) else "Correlation unavailable"
        fig.add_annotation(
            x=0.02, y=0.98, xref="paper", yref="paper",
            text=corr_text, showarrow=False, xanchor="left", yanchor="top",
            font=dict(size=12, color="#b9c7c0"),
            bgcolor="rgba(27,34,38,.72)", borderpad=5
        )
    return fig


def relationship_scatter(frame, x_col, y_col, title, x_label, y_label):
    fig = px.scatter(
        frame, x=x_col, y=y_col, hover_name="system_name",
        hover_data={"country_name": True, x_col: ":.2f", y_col: ":.2f"},
        title=title, labels={x_col: x_label, y_col: y_label},
        color_discrete_sequence=["#83a99f"], opacity=0.68
    )
    return add_trend_and_correlation(fig, frame, x_col, y_col)


def load_csv(path):
    return pd.read_csv(path)

@st.cache_data
def load_data():
    files = {
        "perf": DATA / "performance_enriched.csv",
        "work": DATA / "workforce_enriched.csv",
        "infra": DATA / "system_infrastructure.csv",
        "perf_year": OUT / "performance_system_year.csv",
        "work_year": OUT / "workforce_system_year.csv",
        "recovery": OUT / "pandemic_shock_recovery.csv",
        "priority": OUT / "capacity_strain_priority_2024.csv",
    }
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))
    return {k: load_csv(v) for k, v in files.items()}

try:
    d = load_data()
except Exception as e:
    st.error(f"Could not load project data: {e}")
    st.info("Keep app.py in the project root, beside 01_original_data, 04_prepared_data, 05_scripts and 06_analysis_outputs.")
    st.stop()

perf = d["perf"].copy()
work = d["work"].copy()
infra = d["infra"].copy()
perf_year = d["perf_year"].copy()
work_year = d["work_year"].copy()
recovery = d["recovery"].copy()
priority = d["priority"].copy()

for frame, col in [(perf, "year"), (perf_year, "year"), (work, "year"), (work_year, "year")]:
    if col in frame:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
for frame in [perf, perf_year, work, work_year, infra, priority, recovery]:
    for col in ["country_name", "system_name"]:
        if col in frame:
            frame[col] = frame[col].fillna("Unknown")

st.sidebar.header("Explore the data")
countries = sorted(set(perf["country_name"].dropna()) | set(work["country_name"].dropna()))
selected_countries = st.sidebar.multiselect("Country", countries, default=countries)

phase_options = sorted(perf["pandemic_phase"].dropna().astype(str).unique().tolist())
selected_phases = st.sidebar.multiselect("Pandemic phase", phase_options, default=phase_options)

years_all = sorted(set(perf["year"].dropna().astype(int)) | set(work["year"].dropna().astype(int)))
selected_years = st.sidebar.multiselect("Year", years_all, default=years_all)

if not selected_countries:
    st.warning("Select at least one country from the sidebar.")
    st.stop()

p = perf[perf["country_name"].isin(selected_countries)].copy()
if selected_phases:
    p = p[p["pandemic_phase"].astype(str).isin(selected_phases)]
else:
    p = p.iloc[0:0]
if selected_years:
    p = p[p["year"].isin(selected_years)]
else:
    p = p.iloc[0:0]

w = work[work["country_name"].isin(selected_countries)].copy()
if selected_phases and "pandemic_phase" in w:
    w = w[w["pandemic_phase"].astype(str).isin(selected_phases)]
else:
    w = w.iloc[0:0]
if selected_years:
    w = w[w["year"].isin(selected_years)]
else:
    w = w.iloc[0:0]

py = perf_year[perf_year["country_name"].isin(selected_countries)].copy()
if selected_years:
    py = py[py["year"].isin(selected_years)]
else:
    py = py.iloc[0:0]
if selected_phases:
    phase_map = perf[["year", "pandemic_phase"]].drop_duplicates()
    py = py.merge(phase_map, on="year", how="left")
    py = py[py["pandemic_phase"].astype(str).isin(selected_phases)]
else:
    py = py.iloc[0:0]

wy = work_year[work_year["country_name"].isin(selected_countries)].copy()
if selected_years:
    wy = wy[wy["year"].isin(selected_years)]
else:
    wy = wy.iloc[0:0]
if selected_phases:
    phase_map_w = work[["year", "pandemic_phase"]].drop_duplicates()
    wy = wy.merge(phase_map_w, on="year", how="left")
    wy = wy[wy["pandemic_phase"].astype(str).isin(selected_phases)]
else:
    wy = wy.iloc[0:0]

infra_f = infra[infra["country_name"].isin(selected_countries)].drop_duplicates("system_id").copy()
priority_f = priority[priority["country_name"].isin(selected_countries)].copy()

system_country = work[["system_id", "system_name", "country_name"]].drop_duplicates("system_id")
recovery_f = recovery.merge(system_country, on="system_id", how="left", suffixes=("", "_lookup"))
if "country_name_lookup" in recovery_f.columns:
    recovery_f["country_name"] = recovery_f["country_name"].fillna(recovery_f["country_name_lookup"])
recovery_f = recovery_f[recovery_f["country_name"].isin(selected_countries)].copy()

page = st.sidebar.radio("Dashboard", [
    "Executive Overview",
    "Healthcare Capacity",
    "Workforce Pressure",
    "Pandemic Shock & Recovery",
    "Capacity Strain & Priorities"
])

def style_chart(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd5d0", family="Arial, sans-serif", size=12),
        title=dict(font=dict(color="#d8e1dc", size=16), x=0.02, xanchor="left"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#b9c5bf")),
        margin=dict(l=18, r=18, t=58, b=18),
        hoverlabel=dict(bgcolor="#2b393d", bordercolor="#647b75", font=dict(color="#edf2ed"))
    )
    fig.update_xaxes(
        gridcolor="rgba(190,205,197,.08)",
        zerolinecolor="rgba(190,205,197,.10)",
        linecolor="rgba(190,205,197,.10)",
        tickfont=dict(color="#aebbb5"),
        title_font=dict(color="#b9c5bf")
    )
    fig.update_yaxes(
        gridcolor="rgba(190,205,197,.08)",
        zerolinecolor="rgba(190,205,197,.10)",
        linecolor="rgba(190,205,197,.10)",
        tickfont=dict(color="#aebbb5"),
        title_font=dict(color="#b9c5bf")
    )
    return fig

def metric_row(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label, value, *extra = item
        col.metric(label=label, value=value, help=extra[0] if extra else None)

def empty_note():
    st.info("No records match the selected filters. Try selecting more countries, phases or years.")

def safe_mean(df, column):
    if df.empty or column not in df:
        return np.nan
    return pd.to_numeric(df[column], errors="coerce").mean()

def fmt(value, digits=2, suffix=""):
    return f"{value:,.{digits}f}{suffix}" if pd.notna(value) else "Not available"

def insight_panel(title, findings, actions=None, key="insight"):
    st.divider()
    st.markdown(f'<div class="insight-heading">{title}</div>', unsafe_allow_html=True)
    if st.button("Generate page insights", key=key, type="primary"):
        with st.container(border=True):
            st.markdown("**What the data shows**")
            for finding in findings:
                st.write(f"• {finding}")
            if actions:
                st.markdown("**What decision-makers could consider**")
                for action in actions:
                    st.write(f"• {action}")

def phase_year_label():
    return (
        f"Countries: {len(selected_countries)} | "
        f"Years: {min(selected_years)}–{max(selected_years)}" if selected_years
        else f"Countries: {len(selected_countries)} | No years selected"
    )

st.sidebar.divider()
st.sidebar.caption("Performance data is quarterly. Workforce data is annual Q4. Static infrastructure is counted once per healthcare system.")

if page == "Executive Overview":
    st.subheader("Executive Overview")
    st.write("A high-level view of population, infrastructure and healthcare pressure.")
    st.markdown('<div class="page-kicker">Decision support dashboard</div>', unsafe_allow_html=True)
    st.caption(phase_year_label())

    pop_millions = infra_f.drop_duplicates("system_id")["population_thousands"].sum() / 1000
    hospitals = infra_f.drop_duplicates("system_id")["hospitals_count"].sum()
    spend = safe_mean(p, "health_spend_per_capita_usd")
    icu = safe_mean(p, "icu_occupancy_pct")
    wait = safe_mean(p, "elective_wait_weeks")

    metric_row([
        ("Total population", f"{pop_millions:,.1f}M", "Selected systems, counted once; population stored in thousands."),
        ("Total hospitals", f"{hospitals:,.0f}", "Static hospital count, counted once per system."),
        ("Health expenditure per capita", f"${spend:,.2f}" if pd.notna(spend) else "N/A", "Mean across filtered quarterly performance records."),
        ("Average ICU occupancy", f"{icu:,.2f}%" if pd.notna(icu) else "N/A", "Mean across filtered quarterly performance records."),
        ("Elective waiting time", f"{wait:,.2f} weeks" if pd.notna(wait) else "N/A", "Mean across filtered quarterly performance records."),
    ])

    a, b = st.columns(2)
    with a:
        if not py.empty:
            trend = py.groupby("year", as_index=False)["icu_occupancy_pct"].mean()
            st.plotly_chart(style_chart(px.line(trend, x="year", y="icu_occupancy_pct", markers=True,
                                    title="Average ICU occupancy over time")), use_container_width=True)
        else:
            empty_note()
    with b:
        if not py.empty:
            trend = py.groupby("year", as_index=False)["elective_wait_weeks"].mean()
            st.plotly_chart(style_chart(px.line(trend, x="year", y="elective_wait_weeks", markers=True,
                                    title="Average elective waiting time over time")), use_container_width=True)
        else:
            empty_note()

    if not p.empty:
        icu_year = py.groupby("year")["icu_occupancy_pct"].mean() if not py.empty else pd.Series(dtype=float)
        wait_year = py.groupby("year")["elective_wait_weeks"].mean() if not py.empty else pd.Series(dtype=float)
        findings = [
            f"Average ICU occupancy across the selected quarterly records is {fmt(icu, 1, '%')}.",
            f"Average elective waiting time across the selected quarterly records is {fmt(wait, 1, ' weeks')}."
        ]
        if len(icu_year) >= 2:
            findings.append(f"ICU occupancy changed from {fmt(icu_year.iloc[0], 1, '%')} in {icu_year.index[0]} to {fmt(icu_year.iloc[-1], 1, '%')} in {icu_year.index[-1]}.")
        if len(wait_year) >= 2:
            findings.append(f"Elective waiting time changed from {fmt(wait_year.iloc[0], 1, ' weeks')} in {wait_year.index[0]} to {fmt(wait_year.iloc[-1], 1, ' weeks')} in {wait_year.index[-1]}.")
        insight_panel(
            "Executive insight",
            findings,
            [
                "Investigate systems where high ICU occupancy and long elective waits occur together.",
                "Review both critical-care capacity and planned-care backlogs when allocating support."
            ],
            key="insight_executive"
        )
    else:
        empty_note()

    st.caption("Population and hospital totals use static system records. Other KPIs are means of filtered quarterly performance records.")

elif page == "Healthcare Capacity":
    st.subheader("Healthcare Capacity")
    st.write("Do healthcare systems have enough resources to serve their populations?")
    if not wy.empty:
        latest_year = int(wy["year"].max())
        cap = wy[wy["year"] == latest_year].merge(
            infra_f[["system_id", "population_per_hospital", "hospitals_per_100k", "hospitals_count", "population_thousands"]],
            on="system_id", how="left", validate="one_to_one"
        )
        beds_mean = safe_mean(py, "beds_per_1000")
        metric_row([
            ("Mean doctors / 1,000", fmt(safe_mean(cap, "doctors_per_1000"))),
            ("Mean nurses / 1,000", fmt(safe_mean(cap, "nurses_per_1000"))),
            ("Mean beds / 1,000", fmt(beds_mean)),
            ("Hospitals / 100k (mean)", fmt(safe_mean(cap, "hospitals_per_100k"))),
        ])

        left, right = st.columns(2)
        with left:
            trend = wy.groupby("year", as_index=False)[["doctors_per_1000", "nurses_per_1000"]].mean().melt(
                id_vars="year", var_name="indicator", value_name="per_1000")
            st.plotly_chart(style_chart(px.line(trend, x="year", y="per_1000", color="indicator", markers=True,
                                    title="Doctors and nurses per 1,000 people")), use_container_width=True)
        with right:
            low = cap.nsmallest(10, "hospitals_per_100k")
            st.plotly_chart(style_chart(px.bar(low.sort_values("hospitals_per_100k"), x="hospitals_per_100k",
                                   y="system_name", color="country_name", orientation="h",
                                   title="10 systems with lowest hospital availability")), use_container_width=True)
        capacity_fig = px.scatter(
            cap, x="doctors_per_1000", y="hospitals_per_100k",
            hover_name="system_name",
            hover_data={"country_name": True, "population_thousands": ":,.0f",
                        "doctors_per_1000": ":.2f", "hospitals_per_100k": ":.2f"},
            size="population_thousands", size_max=25,
            title=f"Doctors vs hospital availability ({latest_year})",
            labels={"doctors_per_1000": "Doctors per 1,000 people",
                    "hospitals_per_100k": "Hospitals per 100,000 people"},
            color_discrete_sequence=["#83a99f"], opacity=0.72
        )
        capacity_fig = add_trend_and_correlation(
            capacity_fig, cap, "doctors_per_1000", "hospitals_per_100k"
        )
        st.plotly_chart(style_chart(capacity_fig), use_container_width=True)

        low_doc = cap.nsmallest(min(5, len(cap)), "doctors_per_1000")
        low_hosp = cap.nsmallest(min(5, len(cap)), "hospitals_per_100k")
        findings = [
            f"The latest selected workforce year is {latest_year}, with mean availability of {fmt(safe_mean(cap, 'doctors_per_1000'))} doctors and {fmt(safe_mean(cap, 'nurses_per_1000'))} nurses per 1,000 people.",
            f"Mean hospital availability in the selected systems is {fmt(safe_mean(cap, 'hospitals_per_100k'))} hospitals per 100,000 people.",
            "The lowest-ranked systems in the hospital-availability chart have fewer hospitals relative to their populations."
        ]
        if not low_doc.empty:
            findings.append("Systems with the lowest doctor availability include: " + ", ".join(low_doc["system_name"].head(3).tolist()) + ".")
        if not low_hosp.empty:
            findings.append("Systems with the lowest hospital availability include: " + ", ".join(low_hosp["system_name"].head(3).tolist()) + ".")
        insight_panel(
            "Capacity insight",
            findings,
            [
                "Investigate low-doctor and low-hospital systems together to identify possible combined constraints.",
                "Use population size and local service demand before deciding where additional facilities or staff are needed."
            ],
            key="insight_capacity"
        )
    else:
        empty_note()

elif page == "Workforce Pressure":
    st.subheader("Workforce Pressure & Sustainability")
    st.write("Is the available healthcare workforce under pressure?")
    if not wy.empty:
        vacancy_mean = safe_mean(wy, "vacancy_rate_pct")
        burnout_mean = safe_mean(wy, "burnout_index")
        recruit_mean = safe_mean(wy, "international_recruit_pct")
        metric_row([
            ("Average vacancy", f"{vacancy_mean:.2f}%" if pd.notna(vacancy_mean) else "N/A"),
            ("Average burnout index", fmt(burnout_mean, 1)),
            ("International recruitment", f"{recruit_mean:.2f}%" if pd.notna(recruit_mean) else "N/A"),
        ])

        a, b = st.columns(2)
        with a:
            trend = wy.groupby("year", as_index=False)["vacancy_rate_pct"].mean()
            st.plotly_chart(style_chart(px.line(trend, x="year", y="vacancy_rate_pct", markers=True,
                                    title="Workforce vacancy over time")), use_container_width=True)
        with b:
            trend = wy.groupby("year", as_index=False)["burnout_index"].mean()
            st.plotly_chart(style_chart(px.line(trend, x="year", y="burnout_index", markers=True,
                                    title="Workforce burnout over time")), use_container_width=True)
        vacancy_burnout_fig = relationship_scatter(
            wy, "vacancy_rate_pct", "burnout_index",
            "Vacancy and burnout move together across systems",
            "Vacancy rate (%)", "Burnout index"
        )
        st.plotly_chart(style_chart(vacancy_burnout_fig), use_container_width=True)

        recruitment_fig = relationship_scatter(
            wy, "international_recruit_pct", "vacancy_rate_pct",
            "International recruitment and vacancy",
            "International recruitment (%)", "Vacancy rate (%)"
        )
        st.plotly_chart(style_chart(recruitment_fig), use_container_width=True)

        annual = wy.groupby("year").agg(
            vacancy=("vacancy_rate_pct", "mean"),
            burnout=("burnout_index", "mean")
        ).sort_index()
        findings = [
            f"Across the selected annual Q4 records, mean vacancy is {fmt(vacancy_mean, 2, '%')} and mean burnout is {fmt(burnout_mean, 1)}.",
            f"Mean international recruitment indicator is {fmt(recruit_mean, 2, '%')}."
        ]
        if len(annual) >= 2:
            findings.append(f"From {annual.index[0]} to {annual.index[-1]}, average vacancy moved from {fmt(annual['vacancy'].iloc[0], 2, '%')} to {fmt(annual['vacancy'].iloc[-1], 2, '%')}.")
            findings.append(f"Over the same period, average burnout moved from {fmt(annual['burnout'].iloc[0], 1)} to {fmt(annual['burnout'].iloc[-1], 1)}.")
        corr = wy[["vacancy_rate_pct", "burnout_index"]].corr().iloc[0, 1] if len(wy) > 2 else np.nan
        if pd.notna(corr):
            strength = "positive" if corr > 0.1 else "negative" if corr < -0.1 else "weak or near-zero"
            findings.append(f"The selected system-year observations show a {strength} correlation between vacancy and burnout (Pearson r = {corr:.2f}).")
        insight_panel(
            "Workforce insight",
            findings,
            [
                "Investigate systems where high vacancy and high burnout appear together.",
                "Treat international recruitment as one workforce indicator, not proof that recruitment alone resolves shortages."
            ],
            key="insight_workforce"
        )
    else:
        empty_note()

elif page == "Pandemic Shock & Recovery":
    st.subheader("Pandemic Shock & Recovery")
    st.write("How badly were systems affected, and how much have they recovered?")
    if not recovery_f.empty:
        r = recovery_f.copy()
        vacancy_shock = safe_mean(r, "vacancy_shock_2019_2022_pp")
        burnout_change = safe_mean(r, "burnout_change_2019_2022_points")
        valid_count = int(r["vacancy_recovery_rate_2022_2024"].notna().sum())
        metric_row([
            ("Mean vacancy shock (2019–2022)", f"{vacancy_shock:.2f} pp" if pd.notna(vacancy_shock) else "N/A"),
            ("Mean burnout change (2019–2022)", f"{burnout_change:.2f} points" if pd.notna(burnout_change) else "N/A"),
            ("Systems with valid recovery rate", f"{valid_count:,}"),
        ])
        show = r.dropna(subset=["vacancy_recovery_rate_2022_2024"])
        if not show.empty:
            recovery_fig = px.scatter(
                show, x="vacancy_shock_2019_2022_pp",
                y="vacancy_recovery_rate_2022_2024",
                hover_name="system_name",
                hover_data={"country_name": True,
                            "vacancy_shock_2019_2022_pp": ":.2f",
                            "vacancy_recovery_rate_2022_2024": ":.2f"},
                title="How systems are recovering from vacancy shocks",
                labels={"vacancy_shock_2019_2022_pp": "Vacancy shock, 2019–2022 (percentage points)",
                        "vacancy_recovery_rate_2022_2024": "Vacancy recovery rate, 2022–2024"},
                color_discrete_sequence=["#83a99f"], opacity=0.76
            )
            shock_mid = show["vacancy_shock_2019_2022_pp"].median()
            recovery_mid = show["vacancy_recovery_rate_2022_2024"].median()
            recovery_fig.add_vline(x=shock_mid, line_dash="dot",
                                   line_color="#b1a78f", line_width=1.4)
            recovery_fig.add_hline(y=recovery_mid, line_dash="dot",
                                   line_color="#b1a78f", line_width=1.4)
            recovery_fig.add_annotation(
                x=0.02, y=0.98, xref="paper", yref="paper",
                text="Higher shock · Higher recovery", showarrow=False,
                xanchor="left", yanchor="top", font=dict(size=10, color="#b9c7c0")
            )
            recovery_fig.add_annotation(
                x=0.98, y=0.98, xref="paper", yref="paper",
                text="Lower shock · Higher recovery", showarrow=False,
                xanchor="right", yanchor="top", font=dict(size=10, color="#b9c7c0")
            )
            recovery_fig.add_annotation(
                x=0.02, y=0.02, xref="paper", yref="paper",
                text="Higher shock · Lower recovery", showarrow=False,
                xanchor="left", yanchor="bottom", font=dict(size=10, color="#b9c7c0")
            )
            recovery_fig.add_annotation(
                x=0.98, y=0.02, xref="paper", yref="paper",
                text="Lower shock · Lower recovery", showarrow=False,
                xanchor="right", yanchor="bottom", font=dict(size=10, color="#b9c7c0")
            )
            st.plotly_chart(style_chart(recovery_fig), use_container_width=True)
        st.dataframe(r[["system_name", "country_name", "vacancy_shock_2019_2022_pp",
                        "burnout_change_2019_2022_points", "vacancy_recovery_rate_2022_2024",
                        "recovery_note"]].sort_values("vacancy_shock_2019_2022_pp", ascending=False),
                     use_container_width=True, hide_index=True)

        valid = show["vacancy_recovery_rate_2022_2024"]
        findings = [
            f"Average vacancy changed by {fmt(vacancy_shock, 2, ' percentage points')} between 2019 and 2022.",
            f"Average burnout changed by {fmt(burnout_change, 2, ' points')} over the same comparison period.",
            f"{valid_count} selected systems have a valid vacancy recovery calculation; {len(r) - valid_count} do not meet the calculation condition."
        ]
        if not valid.empty:
            findings.append(f"Among systems with a valid rate, the median vacancy recovery rate is {fmt(valid.median() * 100, 1, '%')}.")
            findings.append(f"{int((valid >= 1).sum())} systems have reduced vacancy to or below their 2019 baseline by 2024.")
        insight_panel(
            "Recovery insight",
            findings,
            [
                "Prioritise follow-up on systems where vacancy increased substantially and recovery remains weak.",
                "Review workforce and service-performance indicators together before describing a system as fully recovered."
            ],
            key="insight_recovery"
        )
        st.caption("Workforce observations are annual Q4. Recovery is calculated only when 2022 vacancy exceeded the 2019 baseline. Values can be below 0% or above 100%.")
    else:
        empty_note()

elif page == "Capacity Strain & Priorities":
    st.subheader("Capacity Strain & Priority Systems")
    st.write("Which healthcare systems may need the most attention?")
    st.caption("Fixed reference: 2024 capacity strain and vacancy recovery comparison using 2019, 2022 and 2024. Country filter applies; Year and Phase filters do not recalculate this fixed index.")

    pf = priority_f.dropna(subset=["capacity_strain_index"]).copy()
    missing_recovery = pf["vacancy_recovery_rate_2022_2024"].isna()
    pf.loc[missing_recovery, "priority_category"] = "Recovery data unavailable"
    pf = pf.sort_values("capacity_strain_index", ascending=False)

    if not pf.empty:
        critical = int((pf["priority_category"] == "Critical Priority").sum())
        metric_row([
            ("Mean capacity strain", f"{pf['capacity_strain_index'].mean():.1f}/100"),
            ("Critical priority systems", f"{critical:,}"),
            ("Highest strain system", str(pf.iloc[0]["system_name"])),
        ])
        a, b = st.columns(2)
        with a:
            st.plotly_chart(style_chart(px.bar(pf.head(10).sort_values("capacity_strain_index"),
                                   x="capacity_strain_index", y="system_name", color="country_name",
                                   orientation="h", title="Top 10 systems by capacity strain")), use_container_width=True)
        with b:
            cats = pf["priority_category"].value_counts().rename_axis("category").reset_index(name="systems")
            st.plotly_chart(style_chart(px.pie(cats, names="category", values="systems",
                                   title="Priority category distribution")), use_container_width=True)

        valid_pf = pf.dropna(subset=["vacancy_recovery_rate_2022_2024"])
        if not valid_pf.empty:
            st.plotly_chart(style_chart(px.scatter(valid_pf, x="vacancy_recovery_rate_2022_2024",
                                       y="capacity_strain_index", color="priority_category",
                                       hover_name="system_name", hover_data=["country_name"],
                                       title="Capacity strain vs vacancy recovery")), use_container_width=True)

        display_cols = ["priority_rank", "system_name", "country_name", "capacity_strain_index",
                        "priority_category", "doctor_shortage_risk", "nurse_shortage_risk",
                        "vacancy_risk", "burnout_risk", "infrastructure_pressure_risk",
                        "vacancy_recovery_rate_2022_2024"]
        display_cols = [c for c in display_cols if c in pf.columns]
        st.dataframe(pf[display_cols].head(25), use_container_width=True, hide_index=True)

        top = pf.head(5)
        findings = [
            f"The highest-strain system in the selected countries is {pf.iloc[0]['system_name']} ({pf.iloc[0]['country_name']}), with a score of {pf.iloc[0]['capacity_strain_index']:.1f}/100.",
            f"There are {critical} systems classified as Critical Priority under the proposed thresholds.",
            f"{int(missing_recovery.sum())} systems have no valid vacancy recovery rate and are labelled separately rather than assumed resilient.",
            "The component columns show whether doctor, nurse, vacancy, burnout or infrastructure risk contributes to each system's score."
        ]
        findings.append("The five highest-strain systems are: " + "; ".join(
            f"{row.system_name} ({row.country_name}: {row.capacity_strain_index:.1f})"
            for row in top.itertuples()
        ) + ".")
        insight_panel(
            "Priority insight",
            findings,
            [
                "Start with the highest-strain systems, then inspect their five component scores to identify the main pressure points.",
                "Validate local context and service demand before directing resources; the index is a screening and prioritisation aid."
            ],
            key="insight_priority"
        )
    else:
        empty_note()

