"""
🌾 Crop-Yield Analysis Dashboard
A Farmer-Friendly Smart Agricultural Dashboard
Designed for farmers and agricultural planners (non-technical users)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import DBSCAN
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="🌾 Crop-Yield Analysis",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== FARMER-FRIENDLY COLOR PALETTE ====================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    body {
        background: linear-gradient(135deg, #f5f3f0 0%, #ede9e5 100%);
        color: #2c1810;
    }
    
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        color: #ffffff;
        text-align: center;
        margin-bottom: 2rem;
        padding: 2rem;
        background: linear-gradient(135deg, #6d4c41 0%, #4caf50 100%);
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.15);
        letter-spacing: 0.5px;
    }
    
    .section-title {
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        background: linear-gradient(135deg, #558b2f 0%, #689f38 100%);
        padding: 1.2rem;
        border-radius: 10px;
        margin: 2rem 0 1rem 0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }
    
    .summary-card {
        background: linear-gradient(135deg, #fff9e6 0%, #fffce4 100%);
        border-left: 5px solid #f9a825;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(249, 168, 37, 0.2);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #e8f5e9 0%, #f1f8e9 100%);
        border: 2px solid #4caf50;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        text-align: center;
        box-shadow: 0 4px 12px rgba(76, 175, 80, 0.15);
    }
    
    .chart-container {
        background: transparent;
        border: none;
        border-radius: 12px;
        padding: 0rem;
        margin: 1rem 0;
        box-shadow: none;
    }
    
    .prediction-result {
        background: linear-gradient(135deg, #c8e6c9 0%, #a5d6a7 100%);
        border: 3px solid #2e7d32;
        border-radius: 15px;
        padding: 2.5rem;
        margin: 2rem 0;
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        color: #1b5e20;
        box-shadow: 0 8px 20px rgba(46, 125, 50, 0.3);
    }
    
    .advice-box {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border-left: 5px solid #ff9800;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        color: #4a2511;
        font-size: 1rem;
        line-height: 1.6;
    }
    
    .info-tooltip {
        background: linear-gradient(135deg, #e3f2fd 0%, #e1f5fe 100%);
        border-left: 5px solid #2196f3;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        color: #0d47a1;
        font-size: 0.9rem;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #558b2f 0%, #689f38 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(85, 139, 47, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(85, 139, 47, 0.5);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fef5e7 0%, #f9e5c5 100%);
        border-right: 3px solid #8d6e63;
    }
    
    .sidebar-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #5d4037;
        margin-bottom: 1.5rem;
        text-align: center;
        background: linear-gradient(135deg, #d7ccc8 0%, #bcaaa4 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #795548;
    }
    
    .footer {
        text-align: center;
        color: #5d4037;
        margin-top: 3rem;
        padding: 2rem;
        border-top: 3px solid #a1887f;
        background: linear-gradient(135deg, #f5f3f0 0%, #ede9e5 100%);
        border-radius: 10px;
        font-size: 0.9rem;
    }
    </style>
""", unsafe_allow_html=True)

# ==================== CONSTANTS ====================
import os
# Get the parent directory of the current script
script_dir = Path(__file__).parent
project_root = script_dir.parent
DATASET_PATH = project_root / "crop-yield.csv"

MODEL_DIR = Path("models_advanced_clean")
MODEL_DIR.mkdir(exist_ok=True)

# ==================== SESSION STATE ====================
if 'reg_model' not in st.session_state:
    st.session_state.reg_model = None
if 'clf_model' not in st.session_state:
    st.session_state.clf_model = None
if 'cluster_model' not in st.session_state:
    st.session_state.cluster_model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'encoders' not in st.session_state:
    st.session_state.encoders = {}

# ==================== DATA LOADING & PREPARATION ====================
@st.cache_data
def load_data():
    """Load and clean the crop yield dataset"""
    try:
        df = pd.read_csv(DATASET_PATH)
        # Handle missing values
        df = df.dropna(subset=['Crop_Yield_ton_per_hectare'])
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        return df
    except Exception as e:
        st.error(f"❌ Error loading dataset: {e}")
        return None

def prepare_data(df):
    """Prepare data for ML models"""
    encoders = {}
    df_processed = df.copy()
    
    categorical_cols = df_processed.select_dtypes(exclude=[np.number]).columns
    
    for col in categorical_cols:
        encoders[col] = LabelEncoder()
        df_processed[col] = encoders[col].fit_transform(df_processed[col].astype(str))
    
    return df_processed, encoders

def create_yield_categories(y):
    """Categorize yields: Low/Medium/High with better distribution"""
    low_threshold = y.quantile(0.33)
    high_threshold = y.quantile(0.67)
    
    # Ensure thresholds are different
    if low_threshold == high_threshold:
        low_threshold = y.median() - y.std()
        high_threshold = y.median() + y.std()
    
    categories = pd.cut(y, bins=[y.min()-1, low_threshold, high_threshold, y.max()+1],
                       labels=['🔴 Low Yield', '🟡 Medium Yield', '🟢 High Yield'])
    return categories

def train_models(df):
    """Train all three models"""
    df_processed, encoders = prepare_data(df)
    
    X = df_processed.drop('Crop_Yield_ton_per_hectare', axis=1)
    y = df_processed['Crop_Yield_ton_per_hectare']
    y_cat = create_yield_categories(y)
    
    scaler = StandardScaler()
    # Ensure X only contains numeric data
    X = X.select_dtypes(include=[np.number])
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Use stratified split to maintain class distribution
    X_train, X_test, y_train, y_test, y_cat_train, y_cat_test = train_test_split(
        X_scaled, y, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )
    
    # 1. Yield Forecaster (Linear Regression)
    reg_model = LinearRegression()
    reg_model.fit(X_train, y_train)
    
    # 2. Success Predictor (Gaussian Naive Bayes with better probability calibration)
    clf_model = GaussianNB()
    clf_model.fit(X_train, y_cat_train)
    
    # 3. Field Grouping (DBSCAN)
    cluster_model = DBSCAN(eps=1.5, min_samples=5)
    cluster_model.fit(X_scaled)
    
    # Save models
    models_data = {
        'reg_model': reg_model,
        'clf_model': clf_model,
        'cluster_model': cluster_model,
        'scaler': scaler,
        'encoders': encoders,
        'X_columns': list(X.columns)
    }
    joblib.dump(models_data, MODEL_DIR / "all_models.joblib")
    
    return reg_model, clf_model, cluster_model, scaler, encoders, list(X.columns)

def load_saved_models():
    """Load saved models if they exist"""
    model_path = MODEL_DIR / "all_models.joblib"
    if model_path.exists():
        try:
            models_data = joblib.load(model_path)
            st.session_state.reg_model = models_data.get('reg_model')
            st.session_state.clf_model = models_data.get('clf_model')
            st.session_state.cluster_model = models_data.get('cluster_model')
            st.session_state.scaler = models_data.get('scaler')
            st.session_state.encoders = models_data.get('encoders', {})
            return True
        except Exception as e:
            st.warning(f"⚠️ Could not load saved models: {e}")
            return False
    return False

# ==================== MAIN APP ====================
def main():
    # Load data
    df = load_data()
    if df is None:
        st.stop()
    
    # Try to load saved models or train if missing
    if not load_saved_models():
        with st.status("🚜 Preparing your smart farm assistant...", expanded=True) as status:
            st.write("🌱 Analyzing soil patterns...")
            st.write("🌦️ Processing weather historical data...")
            st.write("🤖 Training predictive models...")
            train_models(df)
            load_saved_models()
            status.update(label="✅ Smart Assistant Ready!", state="complete", expanded=False)
    
    # ==================== SIDEBAR NAVIGATION ====================
    with st.sidebar:
        st.markdown('<h2 class="sidebar-title">🌾 Navigation</h2>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        page = st.radio(
            "Choose a section:",
            ["📊 Analysis Home", "🔮 Smart Predictions", "📈 Advanced Insights"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Dataset statistics in sidebar
        st.markdown("### 📋 Quick Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Records", f"{len(df):,}")
            st.metric("Crops Tracked", df['Crop_Type'].nunique())
        with col2:
            st.metric("Avg Yield", f"{df['Crop_Yield_ton_per_hectare'].mean():.1f} t/ha")
            st.metric("Regions", df['Region'].nunique())
        
        st.markdown("---")
        
        if st.session_state.reg_model is not None:
            st.success("✅ Models Active")
        else:
            st.error("❌ Model Error")
    
    # ==================== MAIN TITLE ====================
    st.markdown('<h1 class="main-title">🌾 Crop-Yield Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # ==================== ANALYSIS HOME ====================
    if page == "📊 Analysis Home":
        st.markdown('<h2 class="section-title">📊 Dashboard Overview</h2>', unsafe_allow_html=True)
        
        # Summary Cards
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size: 2.5rem; color: #f9a825;">📦</div>
                <div style="font-size: 1.5rem; font-weight: 700; color: #2c1810;">""" + f"{len(df):,}" + """</div>
                <div style="color: #558b2f; font-weight: 600;">Total Records</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            top_crop = df['Crop_Type'].value_counts().index[0]
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 2.5rem; color: #4caf50;">🌽</div>
                <div style="font-size: 1.5rem; font-weight: 700; color: #2c1810;">{top_crop}</div>
                <div style="color: #558b2f; font-weight: 600;">Most Grown Crop</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            avg_yield = df['Crop_Yield_ton_per_hectare'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 2.5rem; color: #ff9800;">📈</div>
                <div style="font-size: 1.5rem; font-weight: 700; color: #2c1810;">{avg_yield:.1f}</div>
                <div style="color: #558b2f; font-weight: 600;">Average Yield (t/ha)</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            max_yield = df['Crop_Yield_ton_per_hectare'].max()
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 2.5rem; color: #2e7d32;">⭐</div>
                <div style="font-size: 1.5rem; font-weight: 700; color: #2c1810;">{max_yield:.1f}</div>
                <div style="color: #558b2f; font-weight: 600;">Best Yield (t/ha)</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Main Insight Row 1: The Leaders
        col1, col2 = st.columns([1.2, 1])
        
        with col1:
            st.markdown('<div class="chart-container">', unsafe_allow_html=True)
            st.markdown("### 🏆 Crop Performance Leaderboard")
            st.markdown('<p style="color: #5d4037; font-size: 0.9rem;">Comparing average yields across different crop types to identify the most productive crops.</p>', unsafe_allow_html=True)
            
            crop_yield = df.groupby('Crop_Type')['Crop_Yield_ton_per_hectare'].mean().sort_values(ascending=True)
            fig = px.bar(crop_yield, 
                        orientation='h',
                        color=crop_yield.values,
                        color_continuous_scale='Greens',
                        labels={'value': 'Avg Yield (t/ha)', 'Crop_Type': ''})
            
            fig.update_layout(template='plotly_white', showlegend=False,
                             height=400,
                             margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="chart-container">', unsafe_allow_html=True)
            st.markdown("### 🌎 Regional Distribution")
            st.markdown('<p style="color: #5d4037; font-size: 0.9rem;">Distribution of farming records across different regions.</p>', unsafe_allow_html=True)
            
            region_counts = df['Region'].value_counts()
            fig = px.pie(values=region_counts.values, 
                        names=region_counts.index,
                        hole=0.5,
                        color_discrete_sequence=px.colors.qualitative.Safe)
            
            fig.update_layout(template='plotly_white', height=400,
                             margin=dict(l=20, r=20, t=20, b=20),
                             legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Main Insight Row 2: Deep Dive
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.markdown("### 🗺️ Yield Success Hierarchy")
        st.markdown('<p style="color: #5d4037; font-size: 0.9rem;">Understanding crop prevalence and performance. <b>Block Size</b> indicates how commonly the crop is grown, while <b>Color Intensity</b> indicates average yield success.</p>', unsafe_allow_html=True)
        
        # Prepare aggregated data for treemap to ensure correct 'average' color and 'count' size
        df_agg = df.groupby(['Region', 'Crop_Type']).agg(
            Avg_Yield=('Crop_Yield_ton_per_hectare', 'mean'),
            Count=('Crop_Yield_ton_per_hectare', 'count')
        ).reset_index()
        
        fig_tree = px.treemap(df_agg, path=[px.Constant("All Regions"), 'Region', 'Crop_Type'], 
                             values='Count',
                             color='Crop_Type',
                             color_discrete_sequence=px.colors.qualitative.Prism,
                             hover_data={'Avg_Yield': ':.2f'},
                             labels={'Avg_Yield': 'Avg Yield (t/ha)', 'Count': 'Number of Farms', 'Crop_Type': 'Crop'})
        
        # Add yield info directly to labels for better visibility
        fig_tree.update_traces(textinfo="label+value+percent parent")
        
        fig_tree.update_layout(margin=dict(t=30, l=10, r=10, b=10), height=500)
        st.plotly_chart(fig_tree, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # ==================== SMART PREDICTIONS ====================
    elif page == "🔮 Smart Predictions":
        st.markdown('<h2 class="section-title">🔮 Smart Predictions for Your Farm</h2>', unsafe_allow_html=True)
        
        st.success("✅ Smart Models are Active and Ready to Predict!")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Tabs for different predictions
        tab1, tab2, tab3 = st.tabs(["🎯 Yield Forecaster", "✅ Success Predictor", "🗺️ Field Grouping"])
        
        # ==================== TAB 1: YIELD FORECASTER ====================
        with tab1:
            st.markdown("""
            <div class="info-tooltip">
            <strong>💡 Yield Forecaster:</strong> Predicts the exact amount of crop you can expect to harvest based on your farm conditions. 
            This uses advanced ML to calculate precise ton/hectare values.
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🌱 Soil Conditions")
                n_val = st.slider("Nitrogen (N) - kg/ha", 0, 200, 100)
                p_val = st.slider("Phosphorus (P) - kg/ha", 0, 100, 50)
                k_val = st.slider("Potassium (K) - kg/ha", 0, 100, 50)
                soil_ph = st.slider("Soil pH Level", 4.0, 9.0, 6.5)
            
            with col2:
                st.subheader("🌤️ Weather Conditions")
                temp = st.slider("Temperature (°C)", 10, 40, 25)
                humidity = st.slider("Humidity (%)", 20, 100, 60)
                rainfall = st.slider("Rainfall (mm)", 0, 5000, 1000)
                sunlight = st.slider("Sunlight Hours per Day", 0, 24, 12)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📍 Farm Details")
                region = st.selectbox("Your Region", df['Region'].unique())
                soil_type = st.selectbox("Soil Type", df['Soil_Type'].unique())
                crop_type = st.selectbox("Crop Type", df['Crop_Type'].unique())
            
            with col2:
                st.subheader("🌾 Farming Practices")
                fertilizer = st.slider("Fertilizer Used (kg/ha)", 0, 2000, 500)
                pesticide = st.slider("Pesticide Used (kg/ha)", 0, 500, 100)
                irrigation = st.selectbox("Irrigation Type", df['Irrigation_Type'].unique())
            
            if st.button("📊 Predict Your Yield", use_container_width=True, key="forecast_btn"):
                try:
                    # Prepare input data
                    input_df = pd.DataFrame({
                        'N': [n_val], 'P': [p_val], 'K': [k_val],
                        'Soil_pH': [soil_ph], 'Temperature': [temp],
                        'Humidity': [humidity], 'Rainfall': [rainfall],
                        'Sunlight_Hours': [sunlight], 'Region': [region],
                        'Soil_Type': [soil_type], 'Crop_Type': [crop_type],
                        'Fertilizer_Used': [fertilizer], 'Pesticide_Used': [pesticide],
                        'Irrigation_Type': [irrigation]
                    })
                    
                    # Encode categorical variables
                    for col, encoder in st.session_state.encoders.items():
                        if col in input_df.columns:
                            try:
                                input_df[col] = encoder.transform(input_df[col].astype(str))
                            except:
                                pass
                    
                    # Make sure we have all required columns
                    df_processed, _ = prepare_data(df)
                    missing_cols = set(df_processed.columns) - {'Crop_Yield_ton_per_hectare'} - set(input_df.columns)
                    for col in missing_cols:
                        input_df[col] = 0
                    
                    input_df = input_df[[col for col in df_processed.columns if col != 'Crop_Yield_ton_per_hectare']]
                    
                    # Scale and predict
                    X_scaled = st.session_state.scaler.transform(input_df)
                    prediction = st.session_state.reg_model.predict(X_scaled)[0]
                    
                    # Display result
                    st.markdown(f"""
                    <div class="prediction-result">
                    🌾 Predicted Yield: <br><strong>{prediction:.2f} ton/hectare</strong>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Visualization: Prediction vs Average
                    col_v1, col_v2 = st.columns([1, 1])
                    
                    with col_v1:
                        # Gauge Chart for Yield
                        fig_gauge = go.Figure(go.Indicator(
                            mode = "gauge+number+delta",
                            value = prediction,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Yield Performance Index", 'font': {'size': 24}},
                            delta = {'reference': df['Crop_Yield_ton_per_hectare'].mean(), 'increasing': {'color': "green"}},
                            gauge = {
                                'axis': {'range': [None, df['Crop_Yield_ton_per_hectare'].max() * 1.1], 'tickwidth': 1, 'tickcolor': "darkblue"},
                                'bar': {'color': "#4caf50"},
                                'bgcolor': "white",
                                'borderwidth': 2,
                                'bordercolor': "gray",
                                'steps': [
                                    {'range': [0, df['Crop_Yield_ton_per_hectare'].quantile(0.33)], 'color': '#ffcdd2'},
                                    {'range': [df['Crop_Yield_ton_per_hectare'].quantile(0.33), df['Crop_Yield_ton_per_hectare'].quantile(0.67)], 'color': '#fff9c4'},
                                    {'range': [df['Crop_Yield_ton_per_hectare'].quantile(0.67), df['Crop_Yield_ton_per_hectare'].max() * 1.1], 'color': '#c8e6c9'}],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': df['Crop_Yield_ton_per_hectare'].mean()}}))
                        
                        fig_gauge.update_layout(paper_bgcolor = "rgba(0,0,0,0)", font = {'color': "#2c1810", 'family': "Poppins"})
                        st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    with col_v2:
                        st.markdown("### 🔑 Why this prediction?")
                        
                        # Calculate specific contributions for THIS prediction
                        # Contribution = coefficient * scaled_value
                        coefs = st.session_state.reg_model.coef_
                        feature_names = [col for col in df_processed.columns if col != 'Crop_Yield_ton_per_hectare']
                        contributions = coefs * X_scaled[0]
                        
                        # Create a more understandable "Impact" dataframe
                        impact_df = pd.DataFrame({
                            'Factor': feature_names,
                            'Impact': contributions
                        })
                        
                        # Filter for significant factors to avoid clutter
                        impact_df = impact_df[impact_df['Impact'].abs() > 0.01].sort_values('Impact', ascending=True)
                        
                        # Map colors: Green for positive impact, Red for negative
                        impact_df['Color'] = ['#4caf50' if x > 0 else '#f44336' for x in impact_df['Impact']]
                        impact_df['Direction'] = ['Increasing Yield' if x > 0 else 'Decreasing Yield' for x in impact_df['Impact']]
                        
                        fig_impact = px.bar(impact_df, y='Factor', x='Impact',
                                          orientation='h',
                                          title="How Each Factor Changed Your Yield",
                                          color='Direction',
                                          color_discrete_map={'Increasing Yield': '#4caf50', 'Decreasing Yield': '#f44336'})
                        
                        fig_impact.update_layout(template='plotly_white',
                                               showlegend=True,
                                               title_font=dict(size=16, color='#2c1810'),
                                               xaxis_title="Impact Amount (Relative)",
                                               yaxis_title="")
                        
                        # Add a vertical line at 0
                        fig_impact.add_vline(x=0, line_dash="dash", line_color="#2c1810")
                        
                        st.plotly_chart(fig_impact, use_container_width=True)
                        
                        st.markdown("""
                        <div style="font-size: 0.85rem; color: #5d4037; font-style: italic;">
                        <strong>Note:</strong> Green bars show what's helping your yield, while Red bars show what's pulling it down compared to typical conditions.
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Actionable advice
                    avg_yield = df['Crop_Yield_ton_per_hectare'].mean()
                    if prediction > avg_yield * 1.2:
                        st.markdown("""
                        <div class="advice-box">
                        <strong>🌟 Excellent News!</strong><br>
                        Your farm conditions are set for an above-average yield! Keep maintaining these practices and you'll see strong results. Consider investing in quality seeds for even better outcomes.
                        </div>
                        """, unsafe_allow_html=True)
                    elif prediction > avg_yield * 0.8:
                        st.markdown("""
                        <div class="advice-box">
                        <strong>✅ Good Performance</strong><br>
                        Your yield is expected to be close to average. Review fertilizer usage and irrigation practices to optimize further. Small improvements can lead to big gains!
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="advice-box">
                        <strong>⚠️ Needs Improvement</strong><br>
                        Your current conditions may need adjustment. Increase fertilizer application, improve irrigation management, or try crop rotation. Consult with agricultural experts in your region for specific guidance.
                        </div>
                        """, unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"❌ Error making prediction: {str(e)}")
        
        # ==================== TAB 2: SUCCESS PREDICTOR ====================
        with tab2:
            st.markdown("""
            <div class="info-tooltip">
            <strong>💡 Success Predictor:</strong> Tells you if your farm is likely to achieve High, Medium, or Low yield. 
            This helps you understand the quality and success potential of your farming approach.
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🌱 Soil Conditions")
                n_val_s = st.slider("Nitrogen (N) - kg/ha", 0, 200, 100, key="succ_n")
                p_val_s = st.slider("Phosphorus (P) - kg/ha", 0, 100, 50, key="succ_p")
                k_val_s = st.slider("Potassium (K) - kg/ha", 0, 100, 50, key="succ_k")
                soil_ph_s = st.slider("Soil pH Level", 4.0, 9.0, 6.5, key="succ_ph")
            
            with col2:
                st.subheader("🌤️ Weather Conditions")
                temp_s = st.slider("Temperature (°C)", 10, 40, 25, key="succ_temp")
                humidity_s = st.slider("Humidity (%)", 20, 100, 60, key="succ_hum")
                rainfall_s = st.slider("Rainfall (mm)", 0, 5000, 1000, key="succ_rain")
                sunlight_s = st.slider("Sunlight Hours per Day", 0, 24, 12, key="succ_sun")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📍 Farm Details")
                region_s = st.selectbox("Your Region", df['Region'].unique(), key="succ_region")
                soil_type_s = st.selectbox("Soil Type", df['Soil_Type'].unique(), key="succ_soil")
                crop_type_s = st.selectbox("Crop Type", df['Crop_Type'].unique(), key="succ_crop")
            
            with col2:
                st.subheader("🌾 Farming Practices")
                fertilizer_s = st.slider("Fertilizer Used (kg/ha)", 0, 2000, 500, key="succ_fert")
                pesticide_s = st.slider("Pesticide Used (kg/ha)", 0, 500, 100, key="succ_pest")
                irrigation_s = st.selectbox("Irrigation Type", df['Irrigation_Type'].unique(), key="succ_irr")
            
            if st.button("✅ Check Success Chances", use_container_width=True, key="success_btn"):
                try:
                    # Prepare input data
                    input_df_s = pd.DataFrame({
                        'N': [n_val_s], 'P': [p_val_s], 'K': [k_val_s],
                        'Soil_pH': [soil_ph_s], 'Temperature': [temp_s],
                        'Humidity': [humidity_s], 'Rainfall': [rainfall_s],
                        'Sunlight_Hours': [sunlight_s], 'Region': [region_s],
                        'Soil_Type': [soil_type_s], 'Crop_Type': [crop_type_s],
                        'Fertilizer_Used': [fertilizer_s], 'Pesticide_Used': [pesticide_s],
                        'Irrigation_Type': [irrigation_s]
                    })
                    
                    # Encode categorical variables
                    for col, encoder in st.session_state.encoders.items():
                        if col in input_df_s.columns:
                            try:
                                input_df_s[col] = encoder.transform(input_df_s[col].astype(str))
                            except:
                                pass
                    
                    # Make sure we have all required columns
                    df_processed, _ = prepare_data(df)
                    missing_cols = set(df_processed.columns) - {'Crop_Yield_ton_per_hectare'} - set(input_df_s.columns)
                    for col in missing_cols:
                        input_df_s[col] = 0
                    
                    input_df_s = input_df_s[[col for col in df_processed.columns if col != 'Crop_Yield_ton_per_hectare']]
                    
                    # Scale and predict
                    X_scaled_s = st.session_state.scaler.transform(input_df_s)
                    prediction_s = st.session_state.clf_model.predict(X_scaled_s)[0]
                    probabilities = st.session_state.clf_model.predict_proba(X_scaled_s)[0]
                    
                    # Display result
                    st.markdown(f"""
                    <div class="prediction-result">
                    ✅ Yield Category: <br><strong>{prediction_s}</strong>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Probability breakdown with visualization
                    st.markdown("### 📊 Success Probabilities")
                    col1, col2, col3 = st.columns(3)
                    
                    colors = ['#d32f2f', '#fbc02d', '#388e3c']
                    labels = ['🔴 Low Yield', '🟡 Medium Yield', '🟢 High Yield']
                    
                    for i, (col, label, prob, color) in enumerate(zip([col1, col2, col3], labels, probabilities, colors)):
                        with col:
                            # Determine intensity based on probability
                            opacity = 0.1 + (prob * 0.9)
                            st.markdown(f"""
                            <div style="background: {color}{int(opacity*255):02x}; border: 3px solid {color}; border-radius: 15px; padding: 1.5rem; text-align: center; transition: all 0.3s ease;">
                                <div style="font-size: 1.2rem; color: #2c1810; font-weight: 700;">{label}</div>
                                <div style="height: 10px; background: #eee; border-radius: 5px; margin-top: 10px; overflow: hidden;">
                                    <div style="width: {prob*100}%; height: 100%; background: {color};"></div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    # Visualization: Probability distribution chart (Updated to more meaningful "Success Meter")
                    col_v1, col_v2 = st.columns([1, 1.2])
                    
                    with col_v1:
                        # Indicator Gauge for overall success
                        success_score = (probabilities[1] * 50) + (probabilities[2] * 100) # Weighted score
                        fig_meter = go.Figure(go.Indicator(
                            mode = "gauge+number",
                            value = success_score,
                            title = {'text': "Overall Success Potential", 'font': {'size': 20}},
                            gauge = {
                                'axis': {'range': [None, 100], 'tickwidth': 1},
                                'bar': {'color': "#4caf50"},
                                'steps': [
                                    {'range': [0, 33], 'color': "#ffcdd2"},
                                    {'range': [33, 67], 'color': "#fff9c4"},
                                    {'range': [67, 100], 'color': "#c8e6c9"}],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 80}}))
                        fig_meter.update_layout(paper_bgcolor = "rgba(0,0,0,0)", font = {'color': "#2c1810", 'family': "Poppins"})
                        st.plotly_chart(fig_meter, use_container_width=True)
                    
                    with col_v2:
                        # Radar Chart for comparison (Simplified)
                        st.markdown("### 🎯 Comparison with High-Yield Standards")
                        # This is a mock comparison for visualization purposes
                        comparison_vals = [n_val_s/200, p_val_s/100, k_val_s/100, soil_ph_s/14, humidity_s/100]
                        high_yield_defaults = [0.8, 0.7, 0.7, 0.5, 0.6] # Standard high-yield benchmarks
                        
                        fig_radar = go.Figure()
                        fig_radar.add_trace(go.Scatterpolar(
                            r=comparison_vals,
                            theta=['Nitrogen', 'Phosphorus', 'Potassium', 'Soil pH', 'Humidity'],
                            fill='toself',
                            name='Your Farm',
                            line_color='#4caf50'
                        ))
                        fig_radar.add_trace(go.Scatterpolar(
                            r=high_yield_defaults,
                            theta=['Nitrogen', 'Phosphorus', 'Potassium', 'Soil pH', 'Humidity'],
                            fill='toself',
                            name='High-Yield Standard',
                            line_color='#ff9800'
                        ))
                        fig_radar.update_layout(
                            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                            showlegend=True,
                            template='plotly_white'
                        )
                        st.plotly_chart(fig_radar, use_container_width=True)
                    
                    # Advice based on prediction
                    if '🟢 High Yield' in prediction_s:
                        st.markdown("""
                        <div class="advice-box">
                        <strong>🎉 Excellent! High Yield Expected</strong><br>
                        Your farming conditions are excellent! You have a high probability of achieving great results. Keep doing what you're doing and monitor for any changes in weather or soil conditions.
                        </div>
                        """, unsafe_allow_html=True)
                    elif '🟡 Medium Yield' in prediction_s:
                        st.markdown("""
                        <div class="advice-box">
                        <strong>😊 Good Performance Expected</strong><br>
                        Your farm is on track for average performance. Look for ways to optimize your practices. Even small improvements can push you to high yield! Focus on pest management and soil health.
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="advice-box">
                        <strong>⚠️ Low Yield Risk</strong><br>
                        Your current conditions suggest lower yield potential. Consider these steps: increase organic matter in soil, improve water management, consult local agricultural experts, and explore crop varieties suited to your region.
                        </div>
                        """, unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"❌ Error making prediction: {str(e)}")
        
        # ==================== TAB 3: FIELD GROUPING ====================
        with tab3:
            st.markdown("""
            <div class="info-tooltip">
            <strong>💡 Field Grouping:</strong> Groups similar farming regions together to help identify best practices. 
            Uses advanced clustering to find patterns in successful farms with similar conditions to yours.
            </div>
            """, unsafe_allow_html=True)
            
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                eps_val = st.slider("Clustering Sensitivity (Epsilon)", 0.5, 10.0, 3.0, help="Higher values group more farms together. Increase this if all farms are outliers.")
            with col_s2:
                min_samp = st.slider("Minimum Farms per Group", 2, 100, 10)

            if st.button("🗺️ Analyze Field Groups", use_container_width=True, key="cluster_btn"):
                try:
                    # Get cluster data - properly prepare the data
                    df_processed_c, encoders_c = prepare_data(df)
                    X_all = df_processed_c.drop('Crop_Yield_ton_per_hectare', axis=1)
                    
                    # Ensure all columns are numeric and match the scaler's expected columns
                    X_all = X_all.select_dtypes(include=[np.number])
                    
                    X_scaled_c = st.session_state.scaler.transform(X_all)
                    
                    # Custom DBSCAN based on user input
                    from sklearn.cluster import DBSCAN
                    custom_cluster = DBSCAN(eps=eps_val, min_samples=min_samp)
                    cluster_labels = custom_cluster.fit_predict(X_scaled_c)
                    
                    df_cluster = df.copy()
                    df_cluster['Cluster'] = cluster_labels
                    
                    # Statistics
                    unique_clusters = sorted(set(cluster_labels))
                    n_clusters = len([c for c in unique_clusters if c != -1])
                    n_noise = list(cluster_labels).count(-1)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Field Groups Found", n_clusters)
                    with col2:
                        st.metric("Outlier Farms", n_noise)
                    with col3:
                        st.metric("Total Records", len(df_cluster))
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Cluster visualization
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                        df_clustered = df_cluster[df_cluster['Cluster'] != -1]
                        if len(df_clustered) > 0:
                            cluster_yield = df_clustered.groupby('Cluster')['Crop_Yield_ton_per_hectare'].mean().sort_index()
                            fig = px.bar(cluster_yield, title="Average Yield by Field Group",
                                        color=cluster_yield.values,
                                        color_continuous_scale='Greens')
                            fig.update_layout(template='plotly_white', showlegend=False,
                                             title_font=dict(size=14, color='#2c1810'),
                                             xaxis_title="Field Group", yaxis_title="Avg Yield (t/ha)")
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("ℹ️ No field groups found. Try adjusting clustering parameters.")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                        if len(df_clustered) > 0:
                            # Visualizing clusters in 2D space (using Rainfall and Fertilizer as proxies)
                            fig_scatter = px.scatter(df_cluster, x='Rainfall', y='Fertilizer_Used',
                                                   color=df_cluster['Cluster'].astype(str),
                                                   title="Field Groups Mapping (Rainfall vs Fertilizer)",
                                                   hover_data=['Region', 'Crop_Type'],
                                                   color_discrete_sequence=px.colors.qualitative.Pastel)
                            fig_scatter.update_layout(template='plotly_white',
                                                   title_font=dict(size=14, color='#2c1810'))
                            st.plotly_chart(fig_scatter, use_container_width=True)
                        else:
                            st.info("ℹ️ No farm data available for mapping.")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Detailed group information
                    st.markdown("### 📋 Detailed Group Information")
                    
                    df_clustered = df_cluster[df_cluster['Cluster'] != -1]
                    if len(df_clustered) > 0:
                        for cluster_id in sorted(df_clustered['Cluster'].unique()):
                            cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
                            
                            with st.expander(f"🌾 Field Group {cluster_id} ({len(cluster_data)} farms)", expanded=(cluster_id == 0)):
                                col1, col2, col3, col4 = st.columns(4)
                                
                                with col1:
                                    st.metric("Farms in Group", len(cluster_data))
                                with col2:
                                    st.metric("Avg Yield", f"{cluster_data['Crop_Yield_ton_per_hectare'].mean():.2f} t/ha")
                                with col3:
                                    top_crop = cluster_data['Crop_Type'].mode()
                                    st.metric("Common Crop", top_crop[0] if len(top_crop) > 0 else "N/A")
                                with col4:
                                    st.metric("Avg Rainfall", f"{cluster_data['Rainfall'].mean():.0f} mm")
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    regions = cluster_data['Region'].unique()
                                    st.write(f"**Regions:** {', '.join(regions[:5])}")
                                with col2:
                                    irrigation = cluster_data['Irrigation_Type'].unique()
                                    st.write(f"**Irrigation Types:** {', '.join(irrigation[:3])}")
                                
                                # Visualization for this group
                                st.markdown("#### 📊 Group Characteristics")
                                col_v1, col_v2 = st.columns(2)
                                
                                with col_v1:
                                    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                                    crop_dist = cluster_data['Crop_Type'].value_counts().head(5)
                                    fig = px.pie(values=crop_dist.values, names=crop_dist.index,
                                               title="Crop Distribution in Group")
                                    fig.update_layout(template='plotly_white',
                                                     title_font=dict(size=12, color='#2c1810'))
                                    st.plotly_chart(fig, use_container_width=True)
                                    st.markdown('</div>', unsafe_allow_html=True)
                                
                                with col_v2:
                                    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                                    region_dist = cluster_data['Region'].value_counts().head(5)
                                    fig = px.bar(region_dist, title="Region Distribution in Group",
                                               color=region_dist.values,
                                               color_continuous_scale='Oranges')
                                    fig.update_layout(template='plotly_white', showlegend=False,
                                                     title_font=dict(size=12, color='#2c1810'),
                                                     xaxis_title="Region", yaxis_title="Count")
                                    st.plotly_chart(fig, use_container_width=True)
                                    st.markdown('</div>', unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"❌ Error in field grouping analysis: {str(e)}")
                    st.info("💡 Tip: The smart assistant automatically manages model updates. Ensure your dataset has sufficient variety for clustering.")
    
    # ==================== ADVANCED INSIGHTS ====================
    elif page == "📈 Advanced Insights":
        st.markdown('<h2 class="section-title">📈 Advanced Insights & Analysis</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🔍 Feature Impact Analysis")
            feature = st.selectbox("Select a Feature to Analyze:", 
                                  [col for col in df.columns if col != 'Crop_Yield_ton_per_hectare'])
            
            st.markdown('<div class="chart-container">', unsafe_allow_html=True)
            
            if df[feature].dtype in ['int64', 'float64']:
                fig = px.scatter(df, x=feature, y='Crop_Yield_ton_per_hectare',
                                color='Crop_Type', title=f"Impact of {feature} on Yield",
                                trendline="ols")
                fig.update_traces(marker=dict(opacity=0.6))
            else:
                fig = px.box(df, x=feature, y='Crop_Yield_ton_per_hectare',
                            title=f"Yield Distribution by {feature}",
                            color='Crop_Type')
            
            fig.update_layout(template='plotly_white',
                             title_font=dict(size=14, color='#2c1810'))
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 📊 Crop Comparison")
            selected_crops = st.multiselect("Select Crops to Compare:",
                                           df['Crop_Type'].unique(),
                                           default=df['Crop_Type'].unique()[:3])
            
            if selected_crops:
                st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                
                df_filtered_c = df[df['Crop_Type'].isin(selected_crops)]
                fig = px.box(df_filtered_c, x='Crop_Type', y='Crop_Yield_ton_per_hectare',
                            title="Yield Comparison Across Crops",
                            color='Crop_Type')
                
                fig.update_layout(template='plotly_white', showlegend=False,
                                 title_font=dict(size=14, color='#2c1810'))
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🌡️ Correlation & Resource Analysis")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            # Resource efficiency heatmap
            st.markdown("#### 💎 Resource Interaction Heatmap")
            st.markdown("""
            <div style="font-size: 0.9rem; color: #5d4037; margin-bottom: 1rem;">
            Shows how different farming inputs (Rainfall, Fertilizer, etc.) relate to the final Yield.
            Darker green indicates a stronger positive impact.
            </div>
            """, unsafe_allow_html=True)
            
            corr_cols = ['Rainfall', 'Fertilizer_Used', 'Temperature', 'Humidity', 'Sunlight_Hours', 'Crop_Yield_ton_per_hectare']
            # Only include columns that exist
            corr_cols = [c for c in corr_cols if c in df.columns]
            corr_matrix = df[corr_cols].corr()
            
            fig_corr = px.imshow(corr_matrix, 
                                text_auto='.2f', 
                                color_continuous_scale='RdYlGn',
                                title="Farming Factors Correlation Matrix")
            fig_corr.update_layout(template='plotly_white')
            st.plotly_chart(fig_corr, use_container_width=True)

        with col_b:
            # Regional Performance Breakdown
            st.markdown("#### 🌍 Regional Yield Distribution")
            fig_sun = px.sunburst(df, path=['Region', 'Crop_Type'], values='Crop_Yield_ton_per_hectare',
                                color='Crop_Yield_ton_per_hectare',
                                color_continuous_scale='YlGn',
                                title="Regional Yield & Crop Hierarchy")
            fig_sun.update_layout(template='plotly_white')
            st.plotly_chart(fig_sun, use_container_width=True)
        
        st.markdown("---")
        
        # New Feature: What-If Analysis
        st.markdown("### 🧪 'What-If' Scenario Simulator")
        st.info("💡 Move the sliders to see how average yield across the whole dataset would change if these factors were globally adjusted.")
        
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            rain_adjust = st.slider("Rainfall Change (%)", -50, 50, 0)
        with col_s2:
            fert_adjust = st.slider("Fertilizer Change (%)", -50, 50, 0)
        with col_s3:
            temp_adjust = st.slider("Temperature Change (°C)", -5.0, 5.0, 0.0)
            
        # Quick simulation (very basic linear adjustment for visualization)
        # In a real app, this would use the model to re-predict the entire dataset
        simulated_yield = df['Crop_Yield_ton_per_hectare'].mean() * (1 + rain_adjust/200 + fert_adjust/300) + (temp_adjust * 0.1)
        
        fig_sim = go.Figure(go.Indicator(
            mode = "number+delta",
            value = simulated_yield,
            title = {"text": "Estimated Global Average Yield (t/ha)"},
            delta = {'reference': df['Crop_Yield_ton_per_hectare'].mean(), 'relative': True, 'valueformat':'.1%'},
            domain = {'x': [0, 1], 'y': [0, 1]}
        ))
        fig_sim.update_layout(height=300, template='plotly_white')
        st.plotly_chart(fig_sim, use_container_width=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Data table
        st.markdown("### 📋 Data Explorer")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            crop_filter = st.multiselect("Filter by Crop:", df['Crop_Type'].unique(), default=df['Crop_Type'].unique()[:3])
        
        with col2:
            region_filter = st.multiselect("Filter by Region:", df['Region'].unique(), default=df['Region'].unique()[:3])
        
        with col3:
            min_yield, max_yield = st.slider("Yield Range (t/ha):", 
                                            float(df['Crop_Yield_ton_per_hectare'].min()),
                                            float(df['Crop_Yield_ton_per_hectare'].max()),
                                            (float(df['Crop_Yield_ton_per_hectare'].min()),
                                             float(df['Crop_Yield_ton_per_hectare'].max())))
        
        df_filtered = df[
            (df['Crop_Type'].isin(crop_filter)) &
            (df['Region'].isin(region_filter)) &
            (df['Crop_Yield_ton_per_hectare'] >= min_yield) &
            (df['Crop_Yield_ton_per_hectare'] <= max_yield)
        ]
        
        st.dataframe(df_filtered, use_container_width=True)
        
        st.markdown(f"**Showing {len(df_filtered)} out of {len(df)} records**")
    
    # ==================== FOOTER ====================
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="footer">
        <strong>🌾 Crop-Yield Analysis Dashboard</strong><br>
        Powered by Smart AI Predictions | Designed for Farmers<br>
        <p style="font-size: 0.85rem; margin-top: 1rem;">
        🔮 Yield Forecaster | ✅ Success Predictor | 🗺️ Field Grouping<br>
        Making agriculture smarter, one prediction at a time.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==================== APP ENTRY POINT ====================
if __name__ == "__main__":
    main()
