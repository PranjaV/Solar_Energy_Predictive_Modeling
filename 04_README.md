# Solar Energy Predictive Modeling

A machine learning project that predicts AC power generation from a solar farm using weather data and historical generation patterns. Reliable forecasting is critical for grid operators to balance energy supply and demand efficiently.

## Overview

This project combines real-time weather data from the Open-Meteo API with historical solar farm generation data to train a **RandomForestRegressor** model. By engineering features that capture both immediate weather conditions and historical persistence, the model achieves **~91% R² accuracy** on a strictly held-out test set.

## Results

![alt text](image.png)

*The graph demonstrates the model's ability to predict daily power peaks on future data (Test Set) without shuffling, proving robust generalization.*

## Features

- **Weather Integration**: Fetches temperature, cloud cover, and GHI (Global Horizontal Irradiance) from Open-Meteo API.
- **Physics-Informed Features**: 
  - **Sun-Temp Ratio**: Models the efficiency loss of solar panels at high temperatures.
  - **Lag Features**: Uses 24h and 48h history to establish baseline performance.
  - **Rolling Averages**: Smooths out sensor noise ("General Vibe" of the weather).
- **Cyclical Time**: Encodes `Hour` as Sin/Cos waves to maintain continuity between 23:00 and 00:00.
- **Strict Time-Series Split**: Uses `shuffle=False` to strictly separate past (training) and future (testing) data, ensuring realistic forecasting performance.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/PranjaV/Solar_Energy_Predictive_Modeling.git
   cd Solar_Energy_Predictive_Modeling
   ```

2. Install dependencies:
   ```bash
   pip install -r 03_requirements.txt
   ```

3. Ensure `02_Plant_1_Generation_Data.csv` is in the root directory.

## Usage

Run the main script to train the model and generate the prediction graph:

```bash
python 01_main.py
```

## Model Performance

- **Test R² Score**: ~0.91
- **Mean Absolute Error**: ~60 kW (on a ~1200 kW capacity plant)
- **Visual Accuracy**: Successfully predicts peak generation hours without "cutting off" the highs.

## Hyperparameters

The model uses "Middle Ground" tuning to balance the bias-variance tradeoff:

```python
RandomForestRegressor(
    n_estimators=500,      # High tree count for stability and smoother averages
    max_depth=25,          # Deep trees to capture complex weather relationships
    min_samples_leaf=4,    # "Middle ground" tuning to capture peaks without overfitting noise
    min_samples_split=10,  # Allows trees to grow detailed enough for precision
    random_state=123       # Ensures reproducibility
)
```

## Data Sources

- **Weather Data**: [Open-Meteo Historical API](https://archive-api.open-meteo.com)
- **Generation Data**: `02_Plant_1_Generation_Data.csv`

## Project Structure

```
Solar_Energy_Predictive_Modeling/
├── 01_main.py
├── 02_Plant_1_Generation_Data.csv
├── 03_requirements.txt
└── 04_README.md
```