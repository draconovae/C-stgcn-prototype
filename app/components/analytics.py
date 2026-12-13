"""
Policy Analytics Component.
Renders summary metric cards, distribution breakdowns, and policy performance insights.
"""

import streamlit as st
import pandas as pd
import numpy as np

def render_policy_impact_metrics(summary_df: pd.DataFrame, policy_type: str, intensity: float):
    """
    Renders policy effectiveness scorecards and categorical breakdowns.
    """
    st.markdown("### 📊 Policy Impact Breakdown by Station Type")
    
    # Calculate impact aggregated by station category
    breakdown = summary_df.groupby("station_type").agg(
        stations_count=("station_id", "count"),
        avg_factual=("Factual_PM25", "mean"),
        avg_counterfactual=("Counterfactual_PM25", "mean"),
        avg_reduction=("ITE_Reduction", "mean"),
        avg_pct_reduction=("Pct_Reduction", "mean")
    ).reset_index()

    cols = st.columns(len(breakdown))
    for idx, row in enumerate(breakdown.itertuples()):
        with cols[idx]:
            st.metric(
                label=f"{row.station_type} Stations ({row.stations_count})",
                value=f"{row.avg_counterfactual:.1f} µg/m³",
                delta=f"{row.avg_reduction:.1f} µg/m³ ({row.avg_pct_reduction:.1f}%)",
                delta_color="inverse"
            )
            st.caption(f"Factual Baseline: {row.avg_factual:.1f} µg/m³")

    st.markdown("#### Key Policy Takeaways")
    max_red_station = summary_df.loc[summary_df["ITE_Reduction"].idxmin()]
    min_red_station = summary_df.loc[summary_df["ITE_Reduction"].idxmax()]
    
    st.info(
        f"**Critical Hotspot Impact:** The highest reduction occurred at **{max_red_station['station_name']}** "
        f"({max_red_station['station_type']}) with a counterfactual drop of **{abs(max_red_station['ITE_Reduction']):.1f} µg/m³** "
        f"({abs(max_red_station['Pct_Reduction']):.1f}% reduction). "
        f"The lowest reduction occurred at **{min_red_station['station_name']}** ({abs(min_red_station['ITE_Reduction']):.1f} µg/m³)."
    )