# Server Thermal Analytics & Digital Twin Simulator

## Overview
The project provides a highly accurate, 6-hour thermal forecasting dashboard for data-center servers. It predicts the thermal trajectories of critical components (CPU, DIMM, and NVMe Disk) based on user-defined hardware states, workload types, and physical inertia. 

Instead of a static calculator, the project acts as a **Digital Twin**. It utilizes a "Pattern Engine" to simulate dynamic data-center workload shifting and employs physics-aware momentum injection to prevent autoregressive flatlining, providing realistic thermal trip ETAs.

## Core Architecture
* **Models:** Tree-based regressors (Random Forest, XGBoost, HistGradientBoosting) optimized for tabular telemetry data. LSTMs and MultiOutput models were explicitly discarded to prioritize single-step accuracy, rapid inference, and dynamic simulation capability.
* **Inference Loop:** The system uses 1-step autoregressive forecasting. It predicts 5 minutes into the future, updates the server's lag/momentum history, and feeds it back iteratively for 72 steps (6 hours).
* **Data Engineering:** Raw 10-second telemetry is resampled to 5-minute intervals to eliminate OS scheduling jitter, smooth the loss function, and dramatically reduce dashboard latency.

## Setup & Installation
1. Ensure Python 3.9+ is installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
3. If you need to retrain the models, execute the Jupyter Notebook:
   ```bash
   jupyter notebook dbworking_final_notebook.ipynb

## Usage
1. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
2. Select your desired Machine Learning Model from the sidebar.
3. Set the initial Workload Type, CPU Utilization, and Memory Pressure.
4. Input the current component temperatures.
5. Click Run Forecast to generate the 6-hour predictive curve and calculate Time-to-Threshold estimates.
