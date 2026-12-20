# India Smart Logistics – Delivery Time Prediction

## Project Overview
India Smart Logistics is a Machine Learning-based application that predicts shipment delivery time using historical Indian logistics data.

The project helps estimate travel time, predicted arrival dates, and compare expected delivery dates.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Plotly
- Folium
- Geopy
- OSRM Routing API

## Machine Learning Algorithms
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

**Final Model:** Random Forest Regressor

## Model Performance

| Metric | Result |
|---|---:|
| MAE | 0.927 hours |
| RMSE | 2.096 hours |
| R² Score | 0.936 |

These results are from the original held-out test dataset.

## Features
- Delivery time prediction
- Expected delivery date comparison
- Predicted arrival date and time
- Automatic route distance estimation
- India logistics route map
- Historical shipment analysis
- Monthly shipment trends
- Model performance comparison

## Project Structure
```text
SHIPMENT_PREDICTION/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── dataset/
│   ├── india_trips.csv
│   └── india_states.geojson
└── models/
    ├── delivery_time_model.pkl
    └── model_comparison.csv
```

## How to Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Dataset
The project uses historical Delhivery logistics data. Please refer to the dataset's original source and licensing terms.

## Disclaimer
Delivery times and routes are estimates. Routing results depend on external services and do not represent live traffic or guaranteed delivery commitments.
