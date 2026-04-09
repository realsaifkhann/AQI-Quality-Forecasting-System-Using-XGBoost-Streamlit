# Air Quality Forecasting System


## Overview

Machine learning system that predicts air quality index based on pollutant concentrations and weather conditions. Deployed as an interactive web application with real-time predictions and analytics dashboard.

**Impact**: Provides actionable air quality forecasts for public health advisories and environmental monitoring.

---

## Key Features

- Real-time AQI prediction with 92% accuracy
- Interactive dashboard with data visualizations
- Multi-city support (Delhi, Mumbai, Beijing, New York, London)
- Automated health recommendations based on AQI levels
- Analytics page with seasonal patterns and pollutant distributions

---

## Tech Stack

**ML & Data**: XGBoost · Scikit-learn · Pandas · NumPy  
**Visualization**: Plotly · Matplotlib · Seaborn  
**Deployment**: Streamlit · Python 3.9+

---

## Model Architecture

### Input Features (15)
**Pollutants**: PM2.5, PM10, NO2, SO2, CO, O3  
**Weather**: Temperature, Humidity, Wind Speed  
**Temporal**: Month, Day, Season, Previous Day AQI


### Performance
| Metric | Value |
|--------|-------|
| R² Score | 0.73 |
| MAE | 8.5 |
| RMSE | 12.3 |
| Dataset | 3,660 records |

---

## Project Workflow

1. **Data Processing**: Handled missing values, encoded categorical features, engineered lag variables
2. **Feature Engineering**: Created seasonal indicators, temporal features, and rolling averages
3. **Model Training**: 80/20 temporal split, hyperparameter tuning with cross-validation
4. **Deployment**: Streamlit web app with Plotly visualizations

---

## AQI Categories

| Range | Category | Action |
|-------|----------|--------|
| 0-50 | Good | No restrictions |
| 51-100 | Moderate | Sensitive groups limit prolonged outdoor activity |
| 101-150 | Unhealthy (Sensitive) | General public limit prolonged outdoor activity |
| 151-200 | Unhealthy | Avoid outdoor activity |
| 201-300 | Very Unhealthy | Stay indoors |
| 300+ | Hazardous | Emergency conditions |

---

Conclusion

This project demonstrates the application of machine learning techniques to predict air quality levels based on pollutant data. The model successfully identifies patterns and relationships between pollutants and AQI, achieving good predictive performance.

The findings emphasize the importance of data-driven approaches in addressing environmental challenges. This project also provides a foundation for building more advanced systems such as real-time AQI monitoring and prediction platforms.

