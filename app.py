"""
Northern Lights Air - Loyalty Retention Console
================================================
Streamlit prototype for non-technical marketing managers.

Run from project root:
    streamlit run streamlit_app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import io

st.set_page_config(
    page_title="Loyalty Retention Console",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #6b7280;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f9fafb;
        padding: 1.2rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3b82f6;
    }
    .risk-critical { color: #dc2626; font-weight: 600; }
    .risk-high { color: #ea580c; font-weight: 600; }
    .risk-medium { color: #ca8a04; font-weight: 500; }
    .risk-low { color: #16a34a; font-weight: 500; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load scored customers and segment profiles. Tries multiple paths."""
    candidates = [
        Path("outputs"),
        Path("../outputs"),
        Path("../../outputs"),
    ]
    for base in candidates:
        scored_path = base / "customer_scores_and_actions.csv"
        seg_path = base / "segment_profiles.csv"
        if scored_path.exists() and seg_path.exists():
            scored = pd.read_csv(scored_path)
            segments = pd.read_csv(seg_path)
            return scored, segments, str(base)
    return None, None, None


scored, segments, source_path = load_data()

if scored is None:
    st.error(
        "Could not find the model outputs. Please run the notebook first to generate "
        "outputs/customer_scores_and_actions.csv and outputs/segment_profiles.csv"
    )
    st.stop()

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown('<div class="main-header">✈️ Loyalty Retention Console</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Identify members who need attention. See who to contact, with what offer, on which channel, and when.</div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Top-level KPIs
# ----------------------------------------------------------------------
total_customers = len(scored)
critical = (scored["risk_band"] == "Critical").sum()
high = (scored["risk_band"] == "High").sum()
at_risk = critical + high
clv_at_risk = scored.loc[scored["risk_band"].isin(["Critical", "High"]), "CLV"].sum()
avg_risk = scored["churn_prob"].mean()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total members scored", f"{total_customers:,}")
with col2:
    st.metric("Members at risk", f"{at_risk:,}", f"{at_risk/total_customers*100:.1f}% of base")
with col3:
    st.metric("CLV at risk", f"${clv_at_risk:,.0f}")
with col4:
    st.metric("Average churn probability", f"{avg_risk*100:.1f}%")

st.divider()

# ----------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------
st.sidebar.header("Filters")

segment_options = sorted(scored["segment"].unique().tolist())
selected_segments = st.sidebar.multiselect(
    "Segment",
    options=segment_options,
    default=segment_options
)

risk_options = ["Critical", "High", "Medium", "Low"]
available_risks = [r for r in risk_options if r in scored["risk_band"].unique()]
selected_risks = st.sidebar.multiselect(
    "Risk band",
    options=available_risks,
    default=available_risks
)

tier_options = sorted(scored["Loyalty Card"].unique().tolist())
selected_tiers = st.sidebar.multiselect(
    "Loyalty tier",
    options=tier_options,
    default=tier_options
)

value_options = ["High", "Medium", "Low"]
available_values = [v for v in value_options if v in scored["value_band"].astype(str).unique()]
selected_values = st.sidebar.multiselect(
    "Value band",
    options=available_values,
    default=available_values
)

clv_range = st.sidebar.slider(
    "CLV range",
    float(scored["CLV"].min()),
    float(scored["CLV"].max()),
    (float(scored["CLV"].min()), float(scored["CLV"].max()))
)

# Apply filters
filtered = scored[
    (scored["segment"].isin(selected_segments))
    & (scored["risk_band"].isin(selected_risks))
    & (scored["Loyalty Card"].isin(selected_tiers))
    & (scored["value_band"].astype(str).isin(selected_values))
    & (scored["CLV"] >= clv_range[0])
    & (scored["CLV"] <= clv_range[1])
]

st.sidebar.markdown(f"**{len(filtered):,}** members match filters")
st.sidebar.divider()
st.sidebar.markdown("### How to use this tool")
st.sidebar.markdown(
    "1. Start on **Action List** to see who to contact first  \n"
    "2. Use **Segment Profiles** to understand each group  \n"
    "3. Drill into **Customer Explorer** to look up specific members  \n"
    "4. **Download** the action list as CSV to send to your team"
)

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Action List",
    "👥 Segment Profiles",
    "🔍 Customer Explorer",
    "📊 Risk Overview"
])

# ----------------------------------------------------------------------
# TAB 1: Action List
# ----------------------------------------------------------------------
with tab1:
    st.subheader("Priority Action List")
    st.caption("Members sorted by priority score (combination of churn risk and customer value). Hand this list to your retention team.")

    col_a, col_b = st.columns([3, 1])
    with col_a:
        top_n = st.slider("Show top N members", 50, min(2000, len(filtered)), min(200, len(filtered)), step=50)
    with col_b:
        st.markdown(" ")
        st.markdown(f"**Filtered pool:** {len(filtered):,}")

    action_view = filtered.sort_values("priority_score", ascending=False).head(top_n).copy()

    display_cols = [
        "Loyalty Number", "segment", "Loyalty Card", "risk_band", "value_band",
        "churn_prob", "CLV", "total_flights_obs", "months_since_last_flight",
        "action_type", "specific_offer", "channel", "timing"
    ]

    display = action_view[display_cols].copy()
    display["churn_prob"] = (display["churn_prob"] * 100).round(1).astype(str) + "%"
    display["CLV"] = display["CLV"].apply(lambda x: f"${x:,.0f}")
    display = display.rename(columns={
        "Loyalty Number": "ID",
        "Loyalty Card": "Tier",
        "risk_band": "Risk",
        "value_band": "Value",
        "churn_prob": "Churn %",
        "total_flights_obs": "Flights",
        "months_since_last_flight": "Months idle",
        "action_type": "Action",
        "specific_offer": "Offer",
        "channel": "Channel",
        "timing": "Within"
    })

    st.dataframe(display, use_container_width=True, height=500, hide_index=True)

    csv_buffer = io.StringIO()
    action_view.to_csv(csv_buffer, index=False)
    st.download_button(
        label="⬇️ Download action list as CSV",
        data=csv_buffer.getvalue(),
        file_name="retention_action_list.csv",
        mime="text/csv",
        type="primary"
    )

    st.divider()
    st.subheader("Action distribution")
    action_counts = filtered["action_type"].value_counts().reset_index()
    action_counts.columns = ["Action Type", "Members"]
    action_counts["Share"] = (action_counts["Members"] / action_counts["Members"].sum() * 100).round(1).astype(str) + "%"

    col_x, col_y = st.columns([1, 1])
    with col_x:
        st.dataframe(action_counts, use_container_width=True, hide_index=True)
    with col_y:
        st.bar_chart(action_counts.set_index("Action Type")["Members"])

# ----------------------------------------------------------------------
# TAB 2: Segment Profiles
# ----------------------------------------------------------------------
with tab2:
    st.subheader("Customer Segments")
    st.caption("Five behavioral groups we identified. Each one has a different value to the business and needs a different approach.")

    segment_descriptions = {
        "Champions": "Top-value, active, highly engaged. Protect them. Reward loyalty. Surprise & delight.",
        "Loyal Regulars": "Consistent, reliable revenue. Reinforce the habit. Keep them feeling appreciated.",
        "At-Risk Valuables": "High-value but showing decline. Urgent attention needed before they leave.",
        "Casual Flyers": "Lower-volume but active. Opportunity to grow them into Loyal Regulars.",
        "Hibernating": "Quiet for a long time. May be lost causes, but worth a targeted win-back attempt for the high-CLV ones.",
    }

    for _, row in segments.iterrows():
        seg_name = row["segment_name"]
        seg_count = int(row["n_customers"])
        seg_share = seg_count / segments["n_customers"].sum() * 100

        with st.expander(f"**{seg_name}** — {seg_count:,} members ({seg_share:.1f}% of base)", expanded=(seg_name == "Champions")):
            st.markdown(f"_{segment_descriptions.get(seg_name, '')}_")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Avg CLV", f"${row['CLV']:,.0f}")
            c2.metric("Avg flights (18mo obs)", f"{row['total_flights_obs']:.1f}")
            c3.metric("Activity rate", f"{row['activity_rate']*100:.0f}%")
            c4.metric("Months since last flight", f"{row['months_since_last_flight']:.1f}")

            # Show churn rate for this segment
            seg_scored = scored[scored["segment"] == seg_name]
            seg_avg_risk = seg_scored["churn_prob"].mean() * 100
            seg_at_risk_pct = (seg_scored["risk_band"].isin(["Critical", "High"])).sum() / len(seg_scored) * 100

            c5, c6 = st.columns(2)
            c5.metric("Average churn probability", f"{seg_avg_risk:.1f}%")
            c6.metric("Share at high or critical risk", f"{seg_at_risk_pct:.1f}%")

# ----------------------------------------------------------------------
# TAB 3: Customer Explorer
# ----------------------------------------------------------------------
with tab3:
    st.subheader("Look up a specific member")
    st.caption("Search by Loyalty Number to see full profile, risk score, and recommended action.")

    loyalty_input = st.text_input("Enter Loyalty Number", value=str(scored["Loyalty Number"].iloc[0]))

    try:
        loyalty_id = int(loyalty_input)
        match = scored[scored["Loyalty Number"] == loyalty_id]

        if len(match) == 0:
            st.warning(f"No member found with Loyalty Number {loyalty_id}")
        else:
            m = match.iloc[0]

            risk_class = f"risk-{m['risk_band'].lower()}"
            st.markdown(f"### Member {loyalty_id}")
            st.markdown(
                f"**Segment:** {m['segment']}  |  **Tier:** {m['Loyalty Card']}  |  "
                f"**Risk:** <span class='{risk_class}'>{m['risk_band']}</span>  |  "
                f"**Value:** {m['value_band']}",
                unsafe_allow_html=True,
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Churn probability", f"{m['churn_prob']*100:.1f}%")
            c2.metric("CLV", f"${m['CLV']:,.0f}")
            c3.metric("Total flights (obs window)", f"{int(m['total_flights_obs'])}")
            c4.metric("Months since last flight", f"{int(m['months_since_last_flight'])}")

            st.divider()
            st.markdown("#### Recommended action")
            st.success(
                f"**{m['action_type']}**  \n\n"
                f"**Offer:** {m['specific_offer']}  \n"
                f"**Channel:** {m['channel']}  \n"
                f"**Send within:** {m['timing']}  \n"
                f"**Priority score:** {m['priority_score']:.0f}"
            )
    except ValueError:
        st.warning("Please enter a valid numeric Loyalty Number.")

# ----------------------------------------------------------------------
# TAB 4: Risk Overview
# ----------------------------------------------------------------------
with tab4:
    st.subheader("Risk distribution across the base")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**By risk band**")
        risk_counts = filtered["risk_band"].value_counts().reindex(["Critical", "High", "Medium", "Low"]).fillna(0).astype(int)
        risk_df = pd.DataFrame({
            "Risk band": risk_counts.index,
            "Members": risk_counts.values,
            "CLV ($)": [filtered.loc[filtered["risk_band"] == b, "CLV"].sum() for b in risk_counts.index]
        })
        risk_df["CLV ($)"] = risk_df["CLV ($)"].apply(lambda x: f"${x:,.0f}")
        st.dataframe(risk_df, hide_index=True, use_container_width=True)

    with c2:
        st.markdown("**By segment**")
        seg_counts = filtered["segment"].value_counts()
        seg_df = pd.DataFrame({
            "Segment": seg_counts.index,
            "Members": seg_counts.values,
        })
        st.dataframe(seg_df, hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("**Risk x Value cross-tab (counts)**")
    crosstab = pd.crosstab(filtered["risk_band"], filtered["value_band"])
    crosstab = crosstab.reindex(index=["Critical", "High", "Medium", "Low"], columns=["High", "Medium", "Low"]).fillna(0).astype(int)
    st.dataframe(crosstab, use_container_width=True)

    st.caption("Read: bottom-left is biggest opportunity. High-value members with critical risk should be top of the queue.")

# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------
st.divider()
st.caption(
    f"Data source: `{source_path}/` | "
    f"Model: Ensemble (top 3) | "
    f"Cutoff: end of Jun 2018 | "
    f"Observation window: Jan 2017 to Jun 2018 | "
    f"Outcome window: Jul to Dec 2018"
)
