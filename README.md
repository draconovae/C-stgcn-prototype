# Counterfactual Air Quality Intervention Engine (C-STGCN)

A Causal Spatiotemporal Graph Neural Network (C-STGCN) prototype for urban air pollution policy simulation and causal counterfactual inference.

## Project Structure
- `data/`: Raw downloads (CPCB CAAQMS, ERA5, Sentinel-5P), processed spatiotemporal tensors, and station metadata.
- `src/`: Data ingestion, spatial alignment, graph building, neural models, causal counterfactual engine, and metrics.
- `app/`: Streamlit policy simulation dashboard.
- `notebooks/`: Exploratory analysis and causal validation.
- `tests/`: Integration and unit test suites.

## Quick Start
1. Install dependencies:
   ```cmd
   pip install -r requirements.txt