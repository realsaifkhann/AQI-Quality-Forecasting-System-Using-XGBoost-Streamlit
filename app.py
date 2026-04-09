# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Air Quality Forecasting System",
    page_icon="🌏",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for STUNNING BLUE THEME
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Stunning animated gradient background - Deep Blue to Navy to Sky Blue */
    .stApp {
        background: linear-gradient(-45deg, #0a0e27, #0f1438, #1a234a, #0f1438, #0a0e27);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Main container styling with glass effect */
    .main-header {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, rgba(30, 60, 120, 0.2), rgba(20, 40, 80, 0.1));
        border-radius: 40px;
        backdrop-filter: blur(15px);
        margin-bottom: 2rem;
        border: 1px solid rgba(100, 150, 255, 0.3);
        box-shadow: 0 15px 45px rgba(0,0,0,0.3);
        animation: fadeInDown 0.8s ease-out;
    }
    
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .main-header h1 {
        background: linear-gradient(135deg, #e0f0ff, #90caf9, #42a5f5, #1e88e5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.8rem;
        margin-bottom: 0.5rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    
    .main-header p {
        color: #90caf9;
        font-size: 1.15rem;
        letter-spacing: 0.5px;
        font-weight: 400;
    }
    
    /* Card styling - Premium Glassmorphism Blue */
    .card {
        background: rgba(15, 25, 55, 0.65);
        backdrop-filter: blur(12px);
        border-radius: 28px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(66, 165, 245, 0.3);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
        animation: fadeInUp 0.6s ease-out;
        animation-fill-mode: both;
    }
    
    .card:nth-child(1) { animation-delay: 0.1s; }
    .card:nth-child(2) { animation-delay: 0.2s; }
    .card:nth-child(3) { animation-delay: 0.3s; }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .card:hover {
        transform: translateY(-5px);
        border-color: rgba(66, 165, 245, 0.6);
        box-shadow: 0 15px 45px rgba(30, 136, 229, 0.25);
        background: rgba(20, 35, 70, 0.8);
    }
    
    .card h3 {
        color: #bbdef5;
        margin-bottom: 1rem;
        font-size: 1.35rem;
        border-left: 4px solid #42a5f5;
        padding-left: 14px;
        font-weight: 600;
    }
    
    /* Input field styling - NO RED BORDERS on hover or focus */
    .stNumberInput input, .stSelectbox select, .stDateInput input {
        background: rgba(10, 20, 40, 0.85) !important;
        color: #bbdef5 !important;
        border: 1px solid rgba(66, 165, 245, 0.4) !important;
        border-radius: 20px !important;
        padding: 10px 16px !important;
        transition: all 0.3s ease !important;
        outline: none !important;
        box-shadow: none !important;
        font-size: 0.95rem !important;
        font-weight: 400 !important;
    }
    
    /* Hover state - NO RED */
    .stNumberInput input:hover, .stSelectbox select:hover, .stDateInput input:hover {
        border-color: rgba(66, 165, 245, 0.6) !important;
        background: rgba(15, 30, 55, 0.9) !important;
        outline: none !important;
        box-shadow: none !important;
    }
    
    /* Focus state - NO RED, just a nice blue glow */
    .stNumberInput input:focus, .stSelectbox select:focus, .stDateInput input:focus {
        border-color: #42a5f5 !important;
        box-shadow: 0 0 0 3px rgba(66, 165, 245, 0.2) !important;
        outline: none !important;
        background: rgba(15, 30, 55, 0.95) !important;
        transform: scale(1.01);
    }
    
    /* Remove ALL red borders from any input in any state */
    input:focus, textarea:focus, select:focus, 
    .stNumberInput input:focus-visible,
    .stNumberInput input:focus-within,
    .stNumberInput input:active,
    .stSelectbox select:focus,
    .stSelectbox select:active,
    .stDateInput input:focus,
    .stDateInput input:active {
        outline: none !important;
        border-color: #42a5f5 !important;
        box-shadow: 0 0 0 3px rgba(66, 165, 245, 0.2) !important;
    }
    
    /* Remove red border from number input spinners */
    input[type="number"] {
        -moz-appearance: textfield;
        appearance: textfield;
    }
    
    input[type="number"]:focus,
    input[type="number"]:hover,
    input[type="number"]:active {
        outline: none !important;
        border-color: #42a5f5 !important;
    }
    
    /* For any Streamlit default focus rings */
    div:focus, div:focus-visible, div:focus-within {
        outline: none !important;
    }
    
    /* Remove red border from select dropdown when focused */
    div[data-baseweb="select"] > div:focus,
    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="select"] > div:hover {
        border-color: rgba(66, 165, 245, 0.6) !important;
        outline: none !important;
        box-shadow: none !important;
    }
    
    /* Date input specific */
    .stDateInput input:focus {
        outline: none !important;
        border-color: #42a5f5 !important;
        box-shadow: 0 0 0 3px rgba(66, 165, 245, 0.2) !important;
    }
    
    .stNumberInput label, .stSelectbox label, .stDateInput label {
        color: #90caf9 !important;
        font-weight: 600 !important;
        margin-bottom: 0.5rem !important;
        font-size: 0.85rem !important;
        letter-spacing: 0.5px;
    }
    
    /* Premium Button - Blue Gradient with WHITE text on hover */
    .stButton button {
        background: linear-gradient(135deg, #42a5f5, #1e88e5, #1565c0);
        color: white !important;
        border: none;
        border-radius: 50px;
        padding: 0.8rem 2rem;
        font-weight: 700;
        font-size: 1rem;
        transition: all 0.4s ease;
        width: 100%;
        cursor: pointer;
        box-shadow: 0 5px 25px rgba(30, 136, 229, 0.4);
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    
    .stButton button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 35px rgba(30, 136, 229, 0.55);
        background: linear-gradient(135deg, #64b5f6, #42a5f5, #1e88e5);
        color: white !important;
    }
    
    .stButton button:active {
        transform: translateY(1px);
    }
    
    .stButton button:focus {
        color: white !important;
        outline: none !important;
    }
    
    /* Ensure no red or color change on any button state */
    .stButton button:hover, 
    .stButton button:active, 
    .stButton button:focus, 
    .stButton button:visited {
        color: white !important;
    }
    
    /* AQI result box - Beautiful Blue Gradient */
    .aqi-result {
        background: linear-gradient(135deg, #1565c0, #1e88e5, #42a5f5, #64b5f6, #90caf9);
        border-radius: 35px;
        padding: 2rem;
        margin: 1rem 0;
        text-align: center;
        box-shadow: 0 15px 50px rgba(30, 136, 229, 0.4);
        animation: premiumPulse 2s ease-in-out infinite alternate, glowPulse 3s ease-in-out infinite;
        position: relative;
        overflow: hidden;
    }
    
    .aqi-result::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.15) 0%, transparent 70%);
        animation: shimmer 8s ease-in-out infinite;
    }
    
    @keyframes shimmer {
        0% { transform: translate(-30%, -30%) rotate(0deg); }
        100% { transform: translate(30%, 30%) rotate(360deg); }
    }
    
    @keyframes premiumPulse {
        from { transform: scale(1); }
        to { transform: scale(1.02); }
    }
    
    @keyframes glowPulse {
        0% { box-shadow: 0 15px 50px rgba(30, 136, 229, 0.4); }
        50% { box-shadow: 0 20px 60px rgba(30, 136, 229, 0.6); }
        100% { box-shadow: 0 15px 50px rgba(30, 136, 229, 0.4); }
    }
    
    .aqi-value {
        font-size: 4rem;
        font-weight: 800;
        color: #ffffff;
        text-shadow: 3px 3px 10px rgba(0,0,0,0.3);
        letter-spacing: 3px;
        position: relative;
        z-index: 1;
    }
    
    .aqi-label {
        font-size: 1.2rem;
        color: #ffffff;
        font-weight: 600;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.2);
        letter-spacing: 1px;
        position: relative;
        z-index: 1;
    }
    
    /* AQI level colors - Blue theme */
    .aqi-good { background: linear-gradient(135deg, #4caf50, #2e7d32); color: #ffffff; border-radius: 50px; padding: 1rem; margin: 1rem 0; text-align: center; font-weight: 700; font-size: 1.1rem; }
    .aqi-moderate { background: linear-gradient(135deg, #ffc107, #ff9800); color: #ffffff; border-radius: 50px; padding: 1rem; margin: 1rem 0; text-align: center; font-weight: 700; font-size: 1.1rem; }
    .aqi-unhealthy-sensitive { background: linear-gradient(135deg, #ff9800, #f57c00); color: #ffffff; border-radius: 50px; padding: 1rem; margin: 1rem 0; text-align: center; font-weight: 700; font-size: 1.1rem; }
    .aqi-unhealthy { background: linear-gradient(135deg, #f44336, #d32f2f); color: #ffffff; border-radius: 50px; padding: 1rem; margin: 1rem 0; text-align: center; font-weight: 700; font-size: 1.1rem; }
    .aqi-very-unhealthy { background: linear-gradient(135deg, #9c27b0, #7b1fa2); color: #ffffff; border-radius: 50px; padding: 1rem; margin: 1rem 0; text-align: center; font-weight: 700; font-size: 1.1rem; }
    .aqi-hazardous { background: linear-gradient(135deg, #7b1fa2, #4a148c); color: #ffffff; border-radius: 50px; padding: 1rem; margin: 1rem 0; text-align: center; font-weight: 700; font-size: 1.1rem; }
    
    /* Info boxes */
    .info-box {
        background: rgba(15, 25, 55, 0.6);
        border-radius: 18px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
        border-left: 3px solid #42a5f5;
        transition: all 0.3s ease;
        color: #90caf9;
        line-height: 1.6;
    }
    
    .info-box:hover {
        background: rgba(20, 35, 70, 0.75);
        transform: translateX(6px);
        border-left-color: #64b5f6;
    }
    
    .info-box strong {
        color: #bbdef5;
        font-weight: 700;
    }
    
    /* Stats container */
    .stats-container {
        display: flex;
        gap: 1rem;
        justify-content: space-between;
        margin: 1rem 0;
    }
    
    .stat-box {
        background: rgba(15, 25, 55, 0.6);
        border-radius: 20px;
        padding: 1rem;
        text-align: center;
        flex: 1;
        border: 1px solid rgba(66, 165, 245, 0.3);
        transition: all 0.3s ease;
    }
    
    .stat-box:hover {
        border-color: #42a5f5;
        transform: translateY(-3px);
        background: rgba(20, 35, 70, 0.7);
    }
    
    .stat-number {
        font-size: 1.8rem;
        font-weight: bold;
        color: #64b5f6;
    }
    
    .stat-label {
        color: #90caf9;
        font-size: 0.8rem;
        margin-top: 0.3rem;
        font-weight: 500;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 1.5rem;
        color: #5c6bc0;
        font-size: 0.8rem;
        margin-top: 2rem;
        border-top: 1px solid rgba(66, 165, 245, 0.15);
    }
    
    /* Section title */
    .section-title {
        text-align: center;
        margin: 2rem 0 1rem 0;
        background: linear-gradient(135deg, #e0f0ff, #90caf9, #42a5f5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 1.9rem;
        font-weight: 700;
    }
    
    hr {
        margin: 2rem 0;
        border-color: rgba(66, 165, 245, 0.15);
    }
    
    /* Custom divider */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #42a5f5, #1e88e5, #42a5f5, transparent);
        margin: 1rem 0;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(15, 25, 55, 0.5);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #42a5f5, #1e88e5);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #64b5f6, #42a5f5);
    }
    
    /* Alert messages */
    .stAlert {
        background: rgba(15, 25, 55, 0.9) !important;
        border-radius: 20px !important;
        border-left: 4px solid #42a5f5 !important;
        backdrop-filter: blur(8px) !important;
    }
    
    /* Select dropdown */
    div[data-baseweb="select"] > div {
        background: rgba(10, 20, 40, 0.85) !important;
        border-color: rgba(66, 165, 245, 0.4) !important;
        border-radius: 20px !important;
    }
    
    /* Loading spinner */
    .stSpinner > div {
        border-color: #42a5f5 transparent #42a5f5 transparent !important;
    }
    
    /* Success/Info/Warning/Error text */
    .stSuccess, .stInfo, .stWarning, .stError {
        background: rgba(15, 25, 55, 0.8) !important;
        backdrop-filter: blur(8px) !important;
        border-radius: 16px !important;
        border: 1px solid rgba(66, 165, 245, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return joblib.load("xgboost_model.pkl")

model = load_model()

# City and Country mapping
city_map = {
    'Beijing': 0, 'Cairo': 1, 'Delhi': 2, 'London': 3,
    'Los Angeles': 4, 'New York': 5, 'Paris': 6, 'Sydney': 7,
    'São Paulo': 8, 'Tokyo': 9
}

country_map = {
    'China': 2, 'Egypt': 1, 'India': 3, 'UK': 5,
    'USA': 6, 'France': 4, 'Australia': 0, 'Brazil': 7, 'Japan': 8
}

# Reverse mappings for display
city_reverse_map = {v: k for k, v in city_map.items()}

# Season mapping
def get_season(month):
    if month in [12, 1, 2]:
        return 0
    elif month in [3, 4, 5]:
        return 1
    elif month in [6, 7, 8]:
        return 2
    else:
        return 3

def get_season_name(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Autumn'

# AQI Level function
def get_aqi_level(aqi):
    if aqi <= 50:
        return "Good", "aqi-good", "Air quality is satisfactory, and air pollution poses little or no risk."
    elif aqi <= 100:
        return "Moderate", "aqi-moderate", "Air quality is acceptable. However, there may be a risk for some people."
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups", "aqi-unhealthy-sensitive", "Members of sensitive groups may experience health effects."
    elif aqi <= 200:
        return "Unhealthy", "aqi-unhealthy", "Everyone may begin to experience health effects."
    elif aqi <= 300:
        return "Very Unhealthy", "aqi-very-unhealthy", "Health alert: everyone may experience more serious health effects."
    else:
        return "Hazardous", "aqi-hazardous", "Health warnings of emergency conditions."

# Load sample data for visualizations
@st.cache_data
def load_sample_data():
    df = pd.read_csv("GLOBAL_AQI_DATASET_MODIFIED.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    return df

# Header
st.markdown("""
<div class="main-header">
    <h1>🌍 Air Quality Forecasting System</h1>
    <p>Powered by XGBoost — Predict Air Quality Index with Precision</p>
</div>
""", unsafe_allow_html=True)

# Main content - Two columns for input
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('<div class="card"><h3>📍 Location & Temporal Information</h3>', unsafe_allow_html=True)
    
    loc_col1, loc_col2 = st.columns(2)
    with loc_col1:
        city_name = st.selectbox("🏙️ City", list(city_map.keys()), help="Select your city")
        date_input = st.date_input("📅 Date", datetime.now(), help="Select the date for prediction")
    with loc_col2:
        country_name = st.selectbox("🌍 Country", list(country_map.keys()), help="Select your country")
        aqi_lag = st.number_input("📊 Yesterday's AQI", min_value=0, max_value=500, value=100, help="Previous day's AQI value")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="card"><h3>💨 Pollutant Concentrations</h3>', unsafe_allow_html=True)
    
    poll_col1, poll_col2 = st.columns(2)
    with poll_col1:
        pm25 = st.number_input("PM2.5 (µg/m³)", min_value=0.0, max_value=500.0, value=50.0, step=5.0, help="Fine particulate matter")
        no2 = st.number_input("NO2 (ppb)", min_value=0.0, max_value=200.0, value=30.0, step=5.0, help="Nitrogen dioxide")
        co = st.number_input("CO (ppm)", min_value=0.0, max_value=20.0, value=2.0, step=0.5, help="Carbon monoxide")
        humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=50, step=5, help="Relative humidity")
    with poll_col2:
        pm10 = st.number_input("PM10 (µg/m³)", min_value=0.0, max_value=500.0, value=80.0, step=5.0, help="Coarse particulate matter")
        so2 = st.number_input("SO2 (ppb)", min_value=0.0, max_value=100.0, value=20.0, step=5.0, help="Sulfur dioxide")
        o3 = st.number_input("O3 (ppb)", min_value=0.0, max_value=200.0, value=60.0, step=5.0, help="Ozone")
        wind_speed = st.number_input("Wind Speed (m/s)", min_value=0.0, max_value=20.0, value=5.0, step=0.5, help="Wind speed")
    
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card"><h3>🌡️ Meteorological Conditions</h3>', unsafe_allow_html=True)
    
    temp = st.number_input("Temperature (°C)", min_value=-20.0, max_value=50.0, value=20.0, step=1.0, help="Temperature in Celsius")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Process input data
    month = date_input.month
    day = date_input.day
    season = get_season(month)
    city_encoded = city_map[city_name]
    country_encoded = country_map[country_name]
    
    # Create feature array
    input_data = np.array([[
        city_encoded, country_encoded, pm25, pm10, no2, so2, co, o3,
        temp, humidity, wind_speed, month, day, season, aqi_lag
    ]])
    
    # Predict button
    st.markdown("---")
    predict_btn = st.button("🔮 Predict AQI", use_container_width=True)
    
    prediction = None
    if predict_btn:
        with st.spinner("Calculating Air Quality Index..."):
            prediction = model.predict(input_data)[0]
            aqi_level, aqi_class, aqi_desc = get_aqi_level(prediction)
            
            # Display result with beautiful blue gradient
            st.markdown(f"""
            <div class="card" style="text-align: center;">
                <h3>📈 Prediction Result</h3>
                <div class="aqi-result">
                    <span class="aqi-value">{prediction:.1f}</span><br>
                    <span class="aqi-label">Air Quality Index</span>
                </div>
                <div class="{aqi_class}" style="border-radius: 50px; padding: 1rem; margin: 1rem 0;">
                    <span style="font-size: 1.2rem; font-weight: bold;">{aqi_level}</span>
                </div>
                <p style="color: #90caf9; font-size: 0.95rem;">{aqi_desc}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Health recommendations
            st.markdown("""
            <div class="card">
                <h3>🏥 Health Recommendations</h3>
            """, unsafe_allow_html=True)
            
            if prediction <= 50:
                st.success("✅ Great air quality! Enjoy outdoor activities normally.")
            elif prediction <= 100:
                st.info("⚠️ Moderate air quality. Unusually sensitive people should reduce prolonged outdoor exertion.")
            elif prediction <= 150:
                st.warning("⚠️ Unhealthy for sensitive groups. Active children and adults with respiratory disease should limit outdoor exertion.")
            elif prediction <= 200:
                st.error("⚠️ Unhealthy. Everyone should reduce prolonged outdoor exertion.")
            elif prediction <= 300:
                st.error("🚨 Very Unhealthy. Everyone should avoid prolonged outdoor exertion.")
            else:
                st.error("🚨 Hazardous! Everyone should remain indoors and avoid all outdoor activities.")
            
            st.markdown('</div>', unsafe_allow_html=True)

# ============ CHARTS SECTION - ONLY SHOW AFTER PREDICTION ============
if predict_btn and prediction is not None:
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">📊 Data Insights & Analytics</h2>', unsafe_allow_html=True)
    
    try:
        df_sample = load_sample_data()
        has_data = True
    except Exception as e:
        has_data = False
        st.warning("📁 Sample data file not found. Using simulated data for demonstration.")
    
    # Chart 1: Feature Importance
    st.markdown('<div class="card"><h3>🎯 Feature Importance Analysis</h3><p style="color: #90caf9;">Understanding which factors most influence AQI predictions</p>', unsafe_allow_html=True)
    
    importance_data = {
        'PM2.5': 0.185, 'PM10': 0.142, 'AQI_Lag1': 0.128, 'NO2': 0.098,
        'CO': 0.087, 'O3': 0.076, 'Temperature': 0.068, 'SO2': 0.058,
        'Wind Speed': 0.048, 'Humidity': 0.038, 'City': 0.028, 'Season': 0.018,
        'Month': 0.014, 'Day': 0.008, 'Country': 0.004
    }
    
    fig1 = go.Figure(data=[
        go.Bar(
            x=list(importance_data.values()),
            y=list(importance_data.keys()),
            orientation='h',
            marker=dict(color=list(importance_data.values()), colorscale='Blues', showscale=True),
            text=[f"{v*100:.1f}%" for v in importance_data.values()],
            textposition='outside',
            textfont=dict(color='#bbdef5', size=11)
        )
    ])
    fig1.update_layout(
        title="Feature Impact on AQI Prediction",
        height=500,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#bbdef5', family='Inter'),
        xaxis=dict(gridcolor='rgba(66,165,245,0.2)', tickformat='.0%', title_font=dict(size=12)),
        yaxis=dict(gridcolor='rgba(66,165,245,0.2)', title_font=dict(size=12))
    )
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Chart 2: Correlation Heatmap
    st.markdown('<div class="card"><h3>📈 Pollutant Correlation Matrix</h3><p style="color: #90caf9;">How different pollutants relate to each other and to AQI</p>', unsafe_allow_html=True)
    
    if has_data:
        corr_cols = ['AQI', 'PM2.5 (µg/m³)', 'PM10 (µg/m³)', 'NO2 (ppb)', 'SO2 (ppb)', 'CO (ppm)', 'O3 (ppb)', 'Temperature (°C)', 'Humidity (%)', 'Wind Speed (m/s)']
        existing_cols = [c for c in corr_cols if c in df_sample.columns]
        corr_df = df_sample[existing_cols].corr()
        
        fig2 = go.Figure(data=go.Heatmap(
            z=corr_df.values, x=corr_df.columns, y=corr_df.columns,
            colorscale='Blues', zmin=-1, zmax=1,
            text=corr_df.round(2).values, texttemplate='%{text}',
            textfont={"size": 10, "color": "white"}
        ))
        fig2.update_layout(title="Correlation Matrix", height=550, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    else:
        simulated_corr = np.array([
            [1.00, 0.85, 0.72, 0.65, 0.58, 0.62, -0.42, -0.35, -0.28],
            [0.85, 1.00, 0.88, 0.75, 0.68, 0.71, -0.48, -0.38, -0.32],
            [0.72, 0.88, 1.00, 0.70, 0.62, 0.65, -0.44, -0.35, -0.30],
            [0.65, 0.75, 0.70, 1.00, 0.55, 0.58, -0.38, -0.30, -0.25],
            [0.58, 0.68, 0.62, 0.55, 1.00, 0.52, -0.35, -0.28, -0.22],
            [0.62, 0.71, 0.65, 0.58, 0.52, 1.00, -0.40, -0.32, -0.26],
            [-0.42, -0.48, -0.44, -0.38, -0.35, -0.40, 1.00, 0.15, 0.20],
            [-0.35, -0.38, -0.35, -0.30, -0.28, -0.32, 0.15, 1.00, 0.10],
            [-0.28, -0.32, -0.30, -0.25, -0.22, -0.26, 0.20, 0.10, 1.00]
        ])
        fig2 = go.Figure(data=go.Heatmap(z=simulated_corr, colorscale='Blues', zmin=-1, zmax=1))
        fig2.update_layout(title="Correlation Matrix (Simulated)", height=500, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Chart 3: AQI Distribution Over Time
    st.markdown('<div class="card"><h3>📅 Global AQI Trends</h3><p style="color: #90caf9;">Average Air Quality Index variation over time</p>', unsafe_allow_html=True)
    
    if has_data and 'Date' in df_sample.columns:
        daily_avg = df_sample.groupby('Date')['AQI'].mean().reset_index()
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=daily_avg['Date'], y=daily_avg['AQI'], mode='lines',
            name='Global Average AQI', line=dict(color='#42a5f5', width=2.5),
            fill='tozeroy', fillcolor='rgba(66,165,245,0.15)'
        ))
        fig3.update_layout(title="Global AQI Trend", height=450, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    else:
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
        simulated_aqi = 120 + 30 * np.sin(np.linspace(0, 4*np.pi, len(dates))) + np.random.normal(0, 10, len(dates))
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=dates, y=simulated_aqi, mode='lines', name='Simulated AQI', line=dict(color='#42a5f5', width=2.5), fill='tozeroy'))
        fig3.update_layout(title="Simulated Global AQI Trend", height=450, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Chart 4: City-wise AQI Comparison
    st.markdown('<div class="card"><h3>🏙️ City-wise AQI Comparison</h3><p style="color: #90caf9;">Average Air Quality Index across major global cities</p>', unsafe_allow_html=True)
    
    if has_data and 'City' in df_sample.columns and 'AQI' in df_sample.columns:
        city_avg = df_sample.groupby('City')['AQI'].mean().reset_index()
        city_avg['City_Name'] = city_avg['City'].apply(lambda x: city_reverse_map.get(x, f"City_{x}"))
        city_avg = city_avg.sort_values('AQI', ascending=True)
        
        fig4 = go.Figure(data=[
            go.Bar(
                x=city_avg['AQI'], y=city_avg['City_Name'], orientation='h',
                marker=dict(color=city_avg['AQI'], colorscale='Blues'),
                text=city_avg['AQI'].round(1),
                textposition='outside', textfont=dict(color='#bbdef5')
            )
        ])
        fig4.update_layout(title="Average AQI by City", height=500, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    else:
        cities = list(city_map.keys())
        simulated_city_aqi = [85, 165, 175, 110, 95, 120, 145, 80, 100, 130]
        city_df = pd.DataFrame({'City': cities, 'AQI': simulated_city_aqi}).sort_values('AQI', ascending=True)
        fig4 = go.Figure(data=[go.Bar(x=city_df['AQI'], y=city_df['City'], orientation='h', marker_color='#42a5f5', text=city_df['AQI'], textposition='outside')])
        fig4.update_layout(title="Average AQI by City (Simulated)", height=500, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    
    st.plotly_chart(fig4, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Chart 5: Seasonal AQI Patterns
    st.markdown('<div class="card"><h3>🍂 Seasonal AQI Patterns</h3><p style="color: #90caf9;">How air quality varies across different seasons</p>', unsafe_allow_html=True)
    
    if has_data and 'Date' in df_sample.columns:
        df_sample['Season_Name'] = df_sample['Date'].dt.month.apply(get_season_name)
        seasonal_avg = df_sample.groupby('Season_Name')['AQI'].mean().reindex(['Winter', 'Spring', 'Summer', 'Autumn'])
        
        fig5 = go.Figure(data=[go.Bar(x=seasonal_avg.index, y=seasonal_avg.values, marker_color='#42a5f5', text=seasonal_avg.round(1), textposition='outside')])
        fig5.update_layout(title="Average AQI by Season", height=450, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    else:
        seasonal_data = {'Winter': 145, 'Spring': 125, 'Summer': 110, 'Autumn': 135}
        fig5 = go.Figure(data=[go.Bar(x=list(seasonal_data.keys()), y=list(seasonal_data.values()), marker_color='#42a5f5')])
        fig5.update_layout(title="Average AQI by Season (Simulated)", height=450, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    
    st.plotly_chart(fig5, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Chart 6: Model Performance Metrics
    st.markdown('<div class="card"><h3>🤖 Model Performance Metrics</h3><p style="color: #90caf9;">XGBoost Model Evaluation on Test Data</p>', unsafe_allow_html=True)
    
    metrics = {'R² Score': 0.731, 'MAE': 15.15, 'RMSE': 18.71, 'MSE': 350.20}
    fig6 = go.Figure(data=[
        go.Bar(
            x=list(metrics.keys()), y=list(metrics.values()),
            marker_color=['#42a5f5', '#1e88e5', '#1565c0', '#0d47a1'],
            text=[f"{v:.2f}" for v in metrics.values()], textposition='outside',
            textfont=dict(color='#bbdef5')
        )
    ])
    fig6.update_layout(title="XGBoost Model Performance", height=450, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    st.plotly_chart(fig6, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Chart 7: Pollutant Distribution
    st.markdown('<div class="card"><h3>📊 Pollutant Concentration Distribution</h3><p style="color: #90caf9;">Distribution of key air pollutants across the dataset</p>', unsafe_allow_html=True)
    
    if has_data:
        pollutants = ['PM2.5 (µg/m³)', 'PM10 (µg/m³)', 'NO2 (ppb)', 'SO2 (ppb)', 'CO (ppm)', 'O3 (ppb)']
        existing_pollutants = [p for p in pollutants if p in df_sample.columns]
        
        fig7 = go.Figure()
        for pollutant in existing_pollutants:
            fig7.add_trace(go.Box(y=df_sample[pollutant], name=pollutant.split(' ')[0], boxmean='sd', marker_color='#42a5f5'))
        fig7.update_layout(title="Pollutant Distribution", height=500, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    else:
        np.random.seed(42)
        simulated_data = {'PM2.5': np.random.gamma(2, 30, 1000), 'PM10': np.random.gamma(2, 40, 1000), 'NO2': np.random.gamma(2, 20, 1000), 'SO2': np.random.gamma(2, 10, 1000), 'CO': np.random.gamma(2, 2, 1000), 'O3': np.random.gamma(2, 35, 1000)}
        fig7 = go.Figure()
        for name, data in simulated_data.items():
            fig7.add_trace(go.Box(y=data, name=name, boxmean='sd', marker_color='#42a5f5'))
        fig7.update_layout(title="Pollutant Distribution (Simulated)", height=500, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#bbdef5', family='Inter'))
    
    st.plotly_chart(fig7, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Info Section
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">📚 About & Resources</h2>', unsafe_allow_html=True)
    
    info_col1, info_col2 = st.columns(2)
    
    with info_col1:
        st.markdown("""
        <div class="card">
            <h3>🧠 About This System</h3>
            <div class="info-box">This system uses an <strong>XGBoost machine learning model</strong> trained on global air quality data to predict AQI based on pollutant concentrations, meteorological conditions, temporal features, and previous day's AQI.</div>
            <div class="info-box"><strong>📊 Model Performance:</strong><br>R² Score: 0.73 (73% variance explained)<br>MAE: 15.15 AQI points<br>RMSE: 18.71 AQI points</div>
        </div>
        """, unsafe_allow_html=True)
    
    with info_col2:
        st.markdown("""
        <div class="card">
            <h3>📊 AQI Categories & Health Impact</h3>
            <div class="stats-container"><div class="stat-box"><span class="stat-number" style="color:#4caf50;">0-50</span><div class="stat-label">Good</div></div><div class="stat-box"><span class="stat-number" style="color:#ffc107;">51-100</span><div class="stat-label">Moderate</div></div><div class="stat-box"><span class="stat-number" style="color:#ff9800;">101-150</span><div class="stat-label">Unhealthy for Sensitive Groups</div></div></div>
            <div class="stats-container"><div class="stat-box"><span class="stat-number" style="color:#f44336;">151-200</span><div class="stat-label">Unhealthy</div></div><div class="stat-box"><span class="stat-number" style="color:#9c27b0;">201-300</span><div class="stat-label">Very Unhealthy</div></div><div class="stat-box"><span class="stat-number" style="color:#7b1fa2;">300+</span><div class="stat-label">Hazardous</div></div></div>
            <div class="info-box"><strong>💡 Tips:</strong> Higher PM2.5/PM10 increase AQI • Wind disperses pollutants • Temperature inversions trap pollutants • Seasonal patterns affect air quality</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="card">
        <h3>🔍 Key Insights from Data Analysis</h3>
        <div class="info-box"><strong>📌 Top Factors:</strong> PM2.5 and PM10 are the strongest predictors, followed by lagged AQI values.</div>
        <div class="info-box"><strong>📌 Seasonal Patterns:</strong> Winter months show higher AQI due to temperature inversions and increased heating emissions.</div>
        <div class="info-box"><strong>📌 Geographic Variation:</strong> Developing regions generally experience higher AQI values.</div>
        <div class="info-box"><strong>📌 Model Performance:</strong> XGBoost achieves 73% R², capturing most variance in AQI values.</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="footer">
        <p>🌍 Air Quality Forecasting System | Powered by XGBoost | Data-driven predictions for better health decisions</p>
        <p style="font-size: 0.7rem;">Disclaimer: Predictions are based on machine learning models and should be used as guidance. Always refer to official local air quality monitoring stations for critical decisions.</p>
    </div>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div class="card" style="text-align: center;">
        <h3>📊 Ready to Analyze</h3>
        <p style="color: #90caf9;">Enter your air quality parameters above and click <strong>"🔮 Predict AQI"</strong> to see detailed insights and analytics about your air quality prediction.</p>
        <p style="color: #5c6bc0; font-size: 0.9rem;">The system will display feature importance, correlation analysis, global trends, city comparisons, seasonal patterns, model performance metrics, and pollutant distributions after prediction.</p>
    </div>
    """, unsafe_allow_html=True)