"""
Streamlit Policy Simulation Dashboard (C-STGCN).
Main policymaker interface for simulating counterfactual interventions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as ob

from src.utils.helpers import load_yaml_config, prepare_pyg_data_sequence
from src.data_ingestion.openaq_client import OpenAQClient
from src.data_ingestion.cds_era5_client import CDSERA5Client
from src.data_ingestion.s5p_downloader import Sentinel5PDownloader
from src.processing.spatial_aligner import SpatiotemporalAligner
from src.processing.graph_builder import DynamicGraphBuilder
from src.models.causal_stgcn import CausalSTGCN
from src.engine.causal_estimator import CausalEstimator
from src.engine.intervention_policy import InterventionPolicySimulator

st.set_page_config(
    page_title="C-STGCN Counterfactual Air Quality Engine",
    page_icon="🌍",
    layout="wide"
)

# 1. Header
st.title("🌍 C-STGCN: Counterfactual Air Quality Intervention Engine")
st.subheader("Causal Spatiotemporal Graph Neural Network for Policy Simulation & Counterfactual Evaluation")
st.markdown("""
*Simulate structural policy interventions ($do(X = x^*)$) on vehicular and industrial emissions across the Delhi-NCR monitoring network.*
""")

# 2. Sidebar Configuration
st.sidebar.header("🛠️ Policy Scenario Configuration")

config_path = "config.yaml"
cfg = load_yaml_config(config_path)

policy_choice = st.sidebar.selectbox(
    "Select Intervention Policy Type",
    [
        "TRAFFIC_RESTRICTION_ONLY",
        "INDUSTRIAL_ABATEMENT_ONLY",
        "COMBINED_GRAP_IV",
        "ZONE_SPECIFIC"
    ],
    help="Define the scope of the do-intervention"
)

intensity = st.sidebar.slider(
    "Intervention Intensity (Treatment Magnitude)",
    min_value=0.0,
    max_value=1.0,
    value=0.50,
    step=0.05,
    help="0.0 = No action; 1.0 = Maximum restriction"
)

target_zones = ["ALL"]
if policy_choice == "ZONE_SPECIFIC":
    selected_zone = st.sidebar.selectbox(
        "Target Administrative Zone",
        ["EAST", "NORTH", "CENTRAL", "SOUTH", "WEST"]
    )
    target_zones = [selected_zone]

st.sidebar.markdown("---")
st.sidebar.subheader("🌍 Environmental Context")
start_date = cfg["data_sourcing"]["start_date"]
end_date = cfg["data_sourcing"]["end_date"]
st.sidebar.info(f"Study Period: {start_date} to {end_date}")


# 3. Load & Process Pipeline
@st.cache_data(show_spinner="Running pipeline: Data ingestion & spatiotemporal alignment...")
def run_pipeline():
    aq_client = OpenAQClient(api_key=cfg["data_sourcing"].get("openaq_api_key", ""))
    aq_df = aq_client.fetch_station_data("data/metadata/station_directory.csv", start_date, end_date)

    era5_client = CDSERA5Client()
    met_df = era5_client.fetch_meteorology(
        cfg["study_area"]["lat_min"], cfg["study_area"]["lat_max"],
        cfg["study_area"]["lon_min"], cfg["study_area"]["lon_max"],
        start_date, end_date
    )

    s5p_client = Sentinel5PDownloader()
    s5p_df = s5p_client.fetch_s5p_columns(
        cfg["study_area"]["lat_min"], cfg["study_area"]["lat_max"],
        cfg["study_area"]["lon_min"], cfg["study_area"]["lon_max"],
        start_date, end_date
    )

    aligner = SpatiotemporalAligner()
    aligned_df = aligner.align_all_sources(aq_df, met_df, s5p_df)

    stations_df = pd.read_csv("data/metadata/station_directory.csv")

    gb = DynamicGraphBuilder(
        max_distance_km=cfg["graph_parameters"]["max_distance_km"],
        decay_scale_km=cfg["graph_parameters"]["spatial_decay_scale_km"],
        wind_weight=cfg["graph_parameters"]["wind_advection_weight"],
        spatial_weight=cfg["graph_parameters"]["spatial_proximity_weight"],
        min_threshold=cfg["graph_parameters"]["min_weight_threshold"]
    )

    data_seq = prepare_pyg_data_sequence(aligned_df, stations_df, gb)
    return data_seq, stations_df, aligned_df


data_seq, stations_df, aligned_df = run_pipeline()


# 4. Model Training & Execution
@st.cache_resource(show_spinner="Training C-STGCN causal neural engine...")
def train_causal_engine(_data_seq):
    torch.manual_seed(42)
    model = CausalSTGCN(
        num_features=cfg["model_parameters"]["num_features"],
        hidden_dim=cfg["model_parameters"]["hidden_dim"],
        num_layers=cfg["model_parameters"]["num_layers"]
    )
    estimator = CausalEstimator(model, lr=cfg["model_parameters"]["learning_rate"])

    for _ in range(15):
        estimator.train_epoch(_data_seq)

    return estimator


estimator = train_causal_engine(data_seq)

# 5. Run Counterfactual Simulation
policy_sim = InterventionPolicySimulator(stations_df)
intervention_tensor = policy_sim.generate_intervention_tensor(
    policy_choice,
    reduction_intensity=intensity,
    target_zones=target_zones
)

all_factual = []
all_counterfactual = []
timestamps = [b["timestamp"] for b in data_seq]

h_state = None
for batch in data_seq:
    fact, cf, h_state = estimator.estimate_counterfactual(batch, intervention_tensor, h_state)
    all_factual.append(fact)
    all_counterfactual.append(cf)

fact_matrix = np.array(all_factual)        # [T, N]
cf_matrix = np.array(all_counterfactual)  # [T, N]
ite_matrix = cf_matrix - fact_matrix      # [T, N]

avg_fact = np.mean(fact_matrix, axis=0)
avg_cf = np.mean(cf_matrix, axis=0)
avg_ite = np.mean(ite_matrix, axis=0)
pct_reduction = (avg_ite / np.maximum(avg_fact, 1.0)) * 100.0

summary_df = stations_df.copy()
summary_df["Factual_PM25"] = avg_fact
summary_df["Counterfactual_PM25"] = avg_cf
summary_df["ITE_Reduction"] = avg_ite
summary_df["Pct_Reduction"] = pct_reduction

# Top Key Performance Metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Avg Factual $PM_{2.5}$", f"{np.mean(avg_fact):.1f} µg/m³")
with col2:
    st.metric(
        "Avg Counterfactual $PM_{2.5}$",
        f"{np.mean(avg_cf):.1f} µg/m³",
        f"{np.mean(avg_ite):.1f} µg/m³",
        delta_color="inverse"
    )
with col3:
    st.metric(
        "Average Treatment Effect (ATE)",
        f"{np.mean(avg_ite):.1f} µg/m³",
        f"{np.mean(pct_reduction):.1f}%",
        delta_color="inverse"
    )
with col4:
    st.metric(
        "Peak Single Station Reduction",
        f"{np.min(avg_ite):.1f} µg/m³",
        f"{np.min(pct_reduction):.1f}%",
        delta_color="inverse"
    )

st.markdown("---")

# 6. Graph Displays (5 Core Analytical Graphs)
st.subheader("📊 Policy Simulation & Causal Counterfactual Analysis")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Graph 1: Diurnal Counterfactual Trajectory",
    "🗺️ Graph 2: Spatial Causal Reduction Map",
    "📊 Graph 3: Individual Treatment Effect (ITE)",
    "🌬️ Graph 4: Wind Advection Network Topology",
    "📉 Graph 5: Cumulative Treatment Impact"
])

with tab1:
    st.markdown("#### Diurnal $PM_{2.5}$ Counterfactual Impact Over Time")
    t_series_fact = np.mean(fact_matrix, axis=1)
    t_series_cf = np.mean(cf_matrix, axis=1)

    fig1 = ob.Figure()
    fig1.add_trace(ob.Scatter(
        x=timestamps,
        y=t_series_fact,
        name="Factual Baseline (Observed)",
        line=dict(color="red", width=2.5)
    ))
    fig1.add_trace(ob.Scatter(
        x=timestamps,
        y=t_series_cf,
        name=f"Counterfactual do({policy_choice} = {intensity})",
        line=dict(color="green", width=2.5, dash="dash")
    ))
    fig1.update_layout(
        title="Hourly Regional Average PM2.5 Trajectory: Factual vs. Policy Counterfactual",
        xaxis_title="Timeline",
        yaxis_title="PM2.5 Concentration (µg/m³)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig1, use_container_width=True)

with tab2:
    st.markdown("#### Spatial Distribution of Causal Reductions")
    fig2 = px.scatter_map(
        summary_df,
        lat="lat",
        lon="lon",
        size="Factual_PM25",
        color="ITE_Reduction",
        color_continuous_scale="Viridis",
        hover_name="station_name",
        hover_data=["station_type", "Factual_PM25", "Counterfactual_PM25", "Pct_Reduction"],
        center={"lat": float(summary_df["lat"].mean()), "lon": float(summary_df["lon"].mean())},
        zoom=10,
        map_style="carto-positron",
        height=500,
        title="Station-wise Causal Intervention Impact (Dot color = PM2.5 change in µg/m³)"
    )
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.markdown("#### Individual Treatment Effect (ITE) by Monitoring Station")
    summary_sorted = summary_df.sort_values(by="ITE_Reduction", ascending=True)
    fig3 = px.bar(
        summary_sorted,
        x="station_name",
        y="ITE_Reduction",
        color="Pct_Reduction",
        color_continuous_scale="Reds_r",
        labels={"ITE_Reduction": "Treatment Effect (µg/m³)", "station_name": "Monitoring Station"},
        title="Individual Treatment Effect (ITE) across Stations"
    )
    fig3.update_layout(xaxis_tickangle=-45, template="plotly_white")
    st.plotly_chart(fig3, use_container_width=True)

with tab4:
    st.markdown("#### Wind-Advection Directed Network Topology")
    sample_batch = data_seq[len(data_seq) // 2]
    edge_idx = sample_batch["edge_index"].numpy()
    edge_wt = sample_batch["edge_attr"].numpy()

    fig4 = ob.Figure()
    for e in range(edge_idx.shape[1]):
        src = edge_idx[0, e]
        dst = edge_idx[1, e]
        w = float(edge_wt[e, 0])
        p_src = stations_df.iloc[src]
        p_dst = stations_df.iloc[dst]
        fig4.add_trace(ob.Scatter(
            x=[p_src["lon"], p_dst["lon"], None],
            y=[p_src["lat"], p_dst["lat"], None],
            mode="lines",
            line=dict(color="rgba(100,149,237,0.45)", width=max(0.5, w * 4.0)),
            showlegend=False
        ))
    fig4.add_trace(ob.Scatter(
        x=stations_df["lon"],
        y=stations_df["lat"],
        mode="markers+text",
        marker=dict(size=12, color="crimson"),
        text=stations_df["station_id"],
        textposition="top center",
        name="CAAQMS Nodes"
    ))
    fig4.update_layout(
        title="Dynamic Directed Wind-Advection Graph Connectivity",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        template="plotly_white",
        height=500
    )
    st.plotly_chart(fig4, use_container_width=True)

with tab5:
    st.markdown("#### Cumulative Treatment Impact & Effectiveness Curve")
    intensities = np.linspace(0.0, 1.0, 11)
    ates = []
    window_len = min(24, len(data_seq))
    for lvl in intensities:
        test_tensor = policy_sim.generate_intervention_tensor(
            policy_choice,
            reduction_intensity=float(lvl),
            target_zones=target_zones
        )
        test_cf = []
        h_tmp = None
        for batch in data_seq[:window_len]:
            _, cf_val, h_tmp = estimator.estimate_counterfactual(batch, test_tensor, h_tmp)
            test_cf.append(cf_val)
        test_ate = float(np.mean(np.array(test_cf) - fact_matrix[:window_len]))
        ates.append(test_ate)

    fig5 = ob.Figure()
    fig5.add_trace(ob.Scatter(
        x=intensities,
        y=ates,
        mode="lines+markers",
        line=dict(color="teal", width=3)
    ))
    fig5.update_layout(
        title="Dose-Response Curve: Intervention Intensity vs. Average Treatment Effect (ATE)",
        xaxis_title="Policy Intensity Level (0.0 to 1.0)",
        yaxis_title="Expected PM2.5 Reduction (ATE, µg/m³)",
        template="plotly_white"
    )
    st.plotly_chart(fig5, use_container_width=True)

# Station Table Detail
st.subheader("📋 Station-by-Station Causal Outcome Details")
st.dataframe(summary_df[[
    "station_id", "station_name", "station_type",
    "Factual_PM25", "Counterfactual_PM25", "ITE_Reduction", "Pct_Reduction"
]].style.format({
    "Factual_PM25": "{:.1f}",
    "Counterfactual_PM25": "{:.1f}",
    "ITE_Reduction": "{:.1f}",
    "Pct_Reduction": "{:.1f}%"
}))