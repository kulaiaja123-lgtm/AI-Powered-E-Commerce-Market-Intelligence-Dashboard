"""
================================================================================
E-COMMERCE MARKET INTELLIGENCE DASHBOARD
================================================================================
A professional Streamlit dashboard for e-commerce analytics with AI prediction
Author: Mhd Hanafi Akbar
Tech: Streamlit, Pandas, Plotly, Scikit-learn
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import warnings
import os
import glob
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
from io import BytesIO

warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="E-Commerce Market Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    
    .metric-card {
        background-color: #161B22;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #2D333B;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: #4FC3F7;
        transform: translateY(-2px);
    }
    
    .metric-value {
        font-size: 32px;
        font-weight: 700;
        color: #FFFFFF;
        margin: 10px 0;
    }
    
    .metric-label {
        font-size: 14px;
        color: #8B949E;
        letter-spacing: 0.5px;
    }
    
    .metric-delta {
        font-size: 12px;
        margin-top: 8px;
        color: #22C55E;
    }
    
    .section-header {
        font-size: 20px;
        font-weight: 600;
        color: #FFFFFF;
        margin: 20px 0 15px 0;
        padding-bottom: 10px;
        border-bottom: 2px solid #4FC3F7;
        display: inline-block;
    }
    
    .insight-box {
        background-color: #161B22;
        border-left: 4px solid #4FC3F7;
        border-radius: 8px;
        padding: 15px;
        margin: 15px 0;
    }
    
    .insight-title {
        font-size: 14px;
        font-weight: 600;
        color: #4FC3F7;
        margin-bottom: 8px;
    }
    
    .insight-text {
        font-size: 13px;
        color: #C9D1D9;
        line-height: 1.5;
    }
    
    .key-insight-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #161B22 100%);
        border-radius: 16px;
        padding: 20px;
        margin: 10px 0;
        border: 1px solid #4FC3F7;
        box-shadow: 0 4px 15px rgba(79, 195, 247, 0.1);
        transition: all 0.3s ease;
    }
    
    .key-insight-card:hover {
        transform: translateY(-3px);
        border-color: #22C55E;
        box-shadow: 0 6px 20px rgba(34, 197, 94, 0.15);
    }
    
    .key-insight-number {
        font-size: 42px;
        font-weight: 800;
        color: #22C55E;
        margin: 10px 0;
        line-height: 1;
    }
    
    .key-insight-title {
        font-size: 16px;
        font-weight: 700;
        color: #4FC3F7;
        margin-bottom: 12px;
    }
    
    .key-insight-description {
        font-size: 13px;
        color: #C9D1D9;
        line-height: 1.5;
    }
    
    .key-insight-compare {
        font-size: 12px;
        color: #F59E0B;
        margin-top: 10px;
        padding-top: 10px;
        border-top: 1px solid #2D333B;
    }
    
    .alert-box {
        background-color: #161B22;
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 15px;
        margin: 15px 0;
    }
    
    .ai-prediction-box {
        background: linear-gradient(135deg, #1a1f2e 0%, #0d1117 100%);
        border-radius: 16px;
        padding: 25px;
        margin: 20px 0;
        border: 2px solid #4FC3F7;
        box-shadow: 0 4px 20px rgba(79, 195, 247, 0.2);
    }
    
    .prediction-high {
        background: linear-gradient(135deg, #1a2e1a 0%, #0d1f0d 100%);
        border-left: 4px solid #22C55E;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        text-align: center;
    }
    
    .export-section {
        background-color: #161B22;
        border-radius: 12px;
        padding: 20px;
        margin: 20px 0;
        text-align: center;
        border: 1px solid #2D333B;
    }
    
    .export-title {
        font-size: 18px;
        font-weight: 600;
        color: #4FC3F7;
        margin-bottom: 15px;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .stDataFrame {
        background-color: #161B22;
    }
    
    hr {
        border-color: #2D333B;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD DATA (SESUAI FORMAT DATA CLEANING)
# ============================================================================
@st.cache_data
def load_data():
    """Load and cache the cleaned data from data_cleaning.py output"""
    
    # Cari file hasil cleaning
    data_files = ['data_clean.xlsx', 'data_clean2.xlsx']
    data_files.extend(glob.glob('cleaned_data_*.xlsx'))
    
    file_path = None
    for f in data_files:
        if os.path.exists(f):
            file_path = f
            break
    
    if file_path is None:
        st.error("❌ No data file found!")
        st.info("Please run data_cleaning.py first to generate cleaned data")
        return None
    
    try:
        # Baca file Excel
        excel_file = pd.ExcelFile(file_path)
        
        # Coba baca sheet CLEAN_DATA jika ada
        if 'CLEAN_DATA' in excel_file.sheet_names:
            df = pd.read_excel(file_path, sheet_name='CLEAN_DATA')
        else:
            df = pd.read_excel(file_path)
        
        # Standardisasi nama kolom
        rename_map = {
            'price_usd': 'price',
            'price_clean': 'price',
            'sold': 'sold',
            'brand': 'brand',
            'title': 'title',
            'type': 'type',
            'available': 'available',
            'availableText': 'available_text',
            'city': 'city',
            'province': 'province',
            'lastUpdated': 'last_updated',
            'days_since_update': 'days_since_update'
        }
        
        for old, new in rename_map.items():
            if old in df.columns:
                df = df.rename(columns={old: new})
        
        # Pastikan kolom price ada
        if 'price' not in df.columns:
            st.error("❌ Column 'price' not found in data!")
            st.write("Available columns:", list(df.columns))
            return None
        
        # Convert ke numeric
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        df['sold'] = pd.to_numeric(df['sold'], errors='coerce').fillna(0).astype(int)
        df['available'] = pd.to_numeric(df['available'], errors='coerce').fillna(1).astype(int)
        
        # Dynamic price segments
        price_max = df['price'].max()
        
        if price_max <= 5000:
            bins = [0, price_max]
            labels = ['Low (<$5K)']
        elif price_max <= 10000:
            bins = [0, 5000, price_max]
            labels = ['Low (<$5K)', 'Mid ($5-10K)']
        elif price_max <= 20000:
            bins = [0, 5000, 10000, price_max]
            labels = ['Low (<$5K)', 'Mid ($5-10K)', 'Premium ($10-20K)']
        else:
            bins = [0, 5000, 10000, 20000, price_max + 1]
            labels = ['Low (<$5K)', 'Mid ($5-10K)', 'Premium ($10-20K)', 'Luxury (>$20K)']
        
        df['price_segment'] = pd.cut(df['price'], bins=bins, labels=labels, right=False)
        
        # Buat revenue
        df['revenue'] = df['sold'] * df['price']
        
        # Fill missing values
        df['brand'] = df['brand'].fillna('Unknown')
        if 'type' in df.columns:
            df['type'] = df['type'].fillna('General')
        if 'city' in df.columns:
            df['city'] = df['city'].fillna('Unknown')
        
        # Drop rows with missing price
        df = df.dropna(subset=['price'])
        
        # TAMPILAN CLEAN - Hanya satu baris sukses tanpa detail
        
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        import traceback
        st.code(traceback.format_exc())
        return None
# ============================================================================
# TRAIN AI SALES PREDICTION MODEL
# ============================================================================

@st.cache_resource
def train_sales_prediction_model(df):
    """Train Random Forest model to predict product sales"""
    try:
        price = df['price'].values.reshape(-1, 1)
        
        brand_encoder = LabelEncoder()
        brand_encoded = brand_encoder.fit_transform(df['brand']).reshape(-1, 1)
        
        availability = df['available'].values.reshape(-1, 1)
        
        X = np.hstack([price, brand_encoded, availability])
        y = df['sold'].values
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=15, min_samples_split=5)
        model.fit(X_scaled, y)
        
        y_pred = model.predict(X_scaled)
        r2 = r2_score(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        
        return model, scaler, brand_encoder, r2, mae
        
    except Exception as e:
        st.warning(f"Model training failed: {e}")
        return None, None, None, None, None

# ============================================================================
# PREDICT SALES FUNCTION
# ============================================================================

def predict_sales(price, brand, available, model, scaler, brand_encoder):
    """Predict sales based on price, brand, and availability"""
    try:
        if brand in brand_encoder.classes_:
            brand_encoded = brand_encoder.transform([brand])[0]
        else:
            brand_encoded = 0
        
        features = np.array([[price, brand_encoded, 1 if available else 0]])
        features_scaled = scaler.transform(features)
        
        prediction = model.predict(features_scaled)[0]
        
        return max(0, int(prediction))
        
    except Exception as e:
        return None

# ============================================================================
# EXPORT FUNCTIONS
# ============================================================================

def to_excel_download(df):
    """Convert DataFrame to Excel bytes"""
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Filtered_Data', index=False)
    return output.getvalue()

# ============================================================================
# MAIN APP
# ============================================================================

df = load_data()

if df is None:
    st.stop()

model, scaler, brand_encoder, model_r2, model_mae = train_sales_prediction_model(df)

# ============================================================================
# SIDEBAR FILTERS
# ============================================================================

st.sidebar.markdown("""
<div style="text-align: center; padding: 10px 0;">
    <h2 style="color: #4FC3F7;">🔍 Filters</h2>
    <p style="color: #8B949E; font-size: 12px;">Refine your analysis</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

brands = ['All'] + sorted(df['brand'].unique().tolist())
selected_brand = st.sidebar.selectbox("📦 Brand", brands)

min_price = float(df['price'].min())
max_price = float(df['price'].max())
price_range = st.sidebar.slider(
    "💰 Price Range (USD)",
    min_value=min_price,
    max_value=max_price,
    value=(min_price, max_price),
    step=100.0
)

if 'type' in df.columns:
    types = ['All'] + sorted(df['type'].dropna().unique().tolist())
    selected_type = st.sidebar.selectbox("🏷️ Product Type", types)
else:
    selected_type = 'All'

if 'city' in df.columns:
    cities = ['All'] + sorted(df['city'].dropna().unique().tolist())
    selected_city = st.sidebar.selectbox("📍 City", cities)
else:
    selected_city = 'All'

avail_filter = st.sidebar.radio("📊 Stock Status", ['All', 'In Stock', 'Out of Stock'])

st.sidebar.markdown("---")

# Apply filters
filtered_df = df.copy()

if selected_brand != 'All':
    filtered_df = filtered_df[filtered_df['brand'] == selected_brand]

filtered_df = filtered_df[
    (filtered_df['price'] >= price_range[0]) & 
    (filtered_df['price'] <= price_range[1])
]

if selected_type != 'All' and 'type' in df.columns:
    filtered_df = filtered_df[filtered_df['type'] == selected_type]

if selected_city != 'All' and 'city' in df.columns:
    filtered_df = filtered_df[filtered_df['city'] == selected_city]

if avail_filter == 'In Stock':
    filtered_df = filtered_df[filtered_df['available'] == 1]
elif avail_filter == 'Out of Stock':
    filtered_df = filtered_df[filtered_df['available'] == 0]

st.sidebar.markdown(f"""
<div style="text-align: center; padding: 10px;">
    <p style="color: #8B949E; font-size: 11px;">
        📊 Data updated<br>
        <span style="font-size: 24px; color: #4FC3F7;">{len(filtered_df)}</span><br>
        products shown
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# HEADER
# ============================================================================

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    <h1 style="color: #FFFFFF; margin-bottom: 0;">📊 E-Commerce Market Intelligence</h1>
    <p style="color: #8B949E; margin-top: 5px;">AI-powered insights for pricing & sales performance</p>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div style="text-align: right; padding-top: 10px;">
        <p style="color: #4FC3F7; font-size: 12px;">🎯 AI Dashboard</p>
        <p style="color: #8B949E; font-size: 11px;">{datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# KPI ROW
# ============================================================================

total_revenue = filtered_df['revenue'].sum()
total_products = len(filtered_df)

if len(filtered_df) > 0:
    top_brand_name = filtered_df.groupby('brand')['sold'].sum().idxmax()
    top_brand_sales = filtered_df.groupby('brand')['sold'].sum().max()
else:
    top_brand_name = "N/A"
    top_brand_sales = 0

avg_price = filtered_df['price'].mean()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">💰 Revenue</div>
        <div class="metric-value">${total_revenue:,.0f}</div>
        <div class="metric-delta">Total sales value</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">📦 Products</div>
        <div class="metric-value">{total_products:,}</div>
        <div class="metric-delta">Active SKUs</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">🏆 Top Brand</div>
        <div class="metric-value">{top_brand_name[:20] if top_brand_name != 'N/A' else 'N/A'}</div>
        <div class="metric-delta">{top_brand_sales:,} units sold</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">📊 Avg Price</div>
        <div class="metric-value">${avg_price:,.2f}</div>
        <div class="metric-delta">Per product</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# KEY INSIGHTS SECTION
# ============================================================================

st.markdown('<div class="section-header">💡 Key Business Insights</div>', unsafe_allow_html=True)

# Calculate insights
mid_price_products = df[(df['price'] >= 5000) & (df['price'] <= 10000)]
low_price_products = df[df['price'] < 5000]
high_price_products = df[df['price'] > 10000]

mid_avg_sales = mid_price_products['sold'].mean() if len(mid_price_products) > 0 else 0
low_avg_sales = low_price_products['sold'].mean() if len(low_price_products) > 0 else 1
high_avg_sales = high_price_products['sold'].mean() if len(high_price_products) > 0 else 1

mid_vs_low_pct = ((mid_avg_sales - low_avg_sales) / low_avg_sales * 100) if low_avg_sales > 0 else 0
mid_vs_high_pct = ((mid_avg_sales - high_avg_sales) / high_avg_sales * 100) if high_avg_sales > 0 else 0

# Brand dominance
brand_sales = df.groupby('brand')['sold'].sum().sort_values(ascending=False)
top_3_brands = brand_sales.head(3)
top_3_concentration = (top_3_brands.sum() / brand_sales.sum() * 100) if brand_sales.sum() > 0 else 0
top_1_brand = brand_sales.index[0] if len(brand_sales) > 0 else "N/A"
top_1_share = (brand_sales.iloc[0] / brand_sales.sum() * 100) if len(brand_sales) > 0 and brand_sales.sum() > 0 else 0

# Availability impact
in_stock_avg = df[df['available'] == 1]['sold'].mean() if len(df[df['available'] == 1]) > 0 else 0
out_stock_avg = df[df['available'] == 0]['sold'].mean() if len(df[df['available'] == 0]) > 0 else 1
availability_impact_pct = ((in_stock_avg - out_stock_avg) / out_stock_avg * 100) if out_stock_avg > 0 else 0

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="key-insight-card">
        <div class="key-insight-title">🎯 Mid-Price Segment Dominance</div>
        <div class="key-insight-number">{mid_avg_sales:.0f} units</div>
        <div class="key-insight-description">
            Mid-priced products ($5K-10K) outperform both low and high-end segments
        </div>
        <div class="key-insight-compare">
            📈 vs Low-end: +{mid_vs_low_pct:.0f}% | vs High-end: +{mid_vs_high_pct:.0f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="key-insight-card">
        <div class="key-insight-title">👑 Brand Dominance</div>
        <div class="key-insight-number">{top_1_brand[:15]}</div>
        <div class="key-insight-description">
            Top brand controls {top_1_share:.1f}% of total market sales
        </div>
        <div class="key-insight-compare">
            🏆 Top 3 brands: {top_3_concentration:.1f}% market concentration
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="key-insight-card">
        <div class="key-insight-title">📦 Availability Impact</div>
        <div class="key-insight-number">+{availability_impact_pct:.0f}%</div>
        <div class="key-insight-description">
            Products in stock generate significantly higher sales
        </div>
        <div class="key-insight-compare">
            📊 In-stock: {in_stock_avg:.0f} units | Out-of-stock: {out_stock_avg:.0f} units
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# SECTION 1: MARKET DOMINATION
# ============================================================================

st.markdown('<div class="section-header">🏆 Market Domination</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    if len(filtered_df) > 0:
        top_brands = filtered_df.groupby('brand')['sold'].sum().sort_values(ascending=False).head(10)
        if len(top_brands) > 0:
            fig = px.bar(
                x=top_brands.values,
                y=top_brands.index,
                orientation='h',
                title="Top 10 Brands by Sales Volume",
                labels={'x': 'Units Sold', 'y': 'Brand'},
                color=top_brands.values,
                color_continuous_scale='Blues'
            )
            fig.update_layout(
                height=450,
                plot_bgcolor='#161B22',
                paper_bgcolor='#161B22',
                font_color='#C9D1D9',
                margin=dict(l=0, r=0, t=40, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)

with col2:
    if len(filtered_df) > 0:
        market_share = filtered_df.groupby('brand')['revenue'].sum().sort_values(ascending=False).head(8)
        if len(market_share) > 0:
            fig = px.pie(
                values=market_share.values,
                names=market_share.index,
                title="Market Share by Revenue",
                hole=0.4,
                color_discrete_sequence=px.colors.sequential.Blues_r
            )
            fig.update_layout(
                height=450,
                plot_bgcolor='#161B22',
                paper_bgcolor='#161B22',
                font_color='#C9D1D9',
                margin=dict(l=0, r=0, t=40, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# SECTION 2: PRICING INTELLIGENCE
# ============================================================================

st.markdown('<div class="section-header">💰 Pricing Intelligence</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    if len(filtered_df) > 0:
        fig = px.histogram(
            filtered_df,
            x='price',
            nbins=50,
            title="Price Distribution",
            labels={'price': 'Price (USD)', 'count': 'Number of Products'},
            color_discrete_sequence=['#4FC3F7']
        )
        fig.add_vline(
            x=filtered_df['price'].median(),
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text=f"Median: ${filtered_df['price'].median():.2f}"
        )
        fig.update_layout(
            height=450,
            plot_bgcolor='#161B22',
            paper_bgcolor='#161B22',
            font_color='#C9D1D9',
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

with col2:
    if len(filtered_df) > 0:
        segment_performance = filtered_df.groupby('price_segment')['sold'].mean().reset_index()
        fig = px.bar(
            segment_performance,
            x='price_segment',
            y='sold',
            title="Average Sales by Price Segment",
            labels={'price_segment': 'Price Segment', 'sold': 'Avg Units Sold'},
            color='sold',
            color_continuous_scale='Greens'
        )
        fig.update_layout(
            height=450,
            plot_bgcolor='#161B22',
            paper_bgcolor='#161B22',
            font_color='#C9D1D9',
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# SECTION 3: AVAILABILITY ANALYSIS
# ============================================================================

st.markdown('<div class="section-header">📦 Availability Analysis</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    if len(filtered_df) > 0:
        in_stock = (filtered_df['available'] == 1).sum()
        out_stock = (filtered_df['available'] == 0).sum()
        
        fig = go.Figure(data=[go.Pie(
            labels=['In Stock', 'Out of Stock'],
            values=[in_stock, out_stock],
            hole=0.6,
            marker_colors=['#22C55E', '#F59E0B'],
            textinfo='label+percent',
            textposition='auto'
        )])
        fig.update_layout(
            title="Stock Availability Status",
            height=400,
            plot_bgcolor='#161B22',
            paper_bgcolor='#161B22',
            font_color='#C9D1D9',
            margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

with col2:
    if len(filtered_df) > 0:
        high_demand_out = filtered_df[
            (filtered_df['sold'] > filtered_df['sold'].quantile(0.75)) & 
            (filtered_df['available'] == 0)
        ]
        lost_revenue = high_demand_out['revenue'].sum()
        
        st.markdown(f"""
        <div class="alert-box">
            <div class="insight-title">⚠️ Demand vs Supply Gap</div>
            <div class="insight-text">
                <strong>High-demand products out of stock:</strong> {len(high_demand_out)} products<br>
                <strong>Estimated lost revenue:</strong> ${lost_revenue:,.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# SECTION 4: AI SALES PREDICTION
# ============================================================================

st.markdown('<div class="section-header">🤖 AI Sales Prediction Engine</div>', unsafe_allow_html=True)

if model is not None:
    st.markdown('<div class="ai-prediction-box">', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📊 Input Product Data")
        
        available_brands = df['brand'].unique().tolist()
        selected_brand_pred = st.selectbox("Brand", available_brands, key="pred_brand")
        
        selected_price = st.number_input(
            "Price (USD)", 
            min_value=100.0, 
            max_value=50000.0, 
            value=5000.0, 
            step=500.0
        )
        
        is_available_pred = st.radio("Stock Status", ["In Stock", "Out of Stock"], key="pred_avail")
        is_available_bool = is_available_pred == "In Stock"
        
        predict_button = st.button("🚀 Predict Sales", use_container_width=True)
    
    with col2:
        st.markdown("### 🎯 Sales Prediction Result")
        
        if predict_button:
            predicted_sales = predict_sales(
                selected_price, selected_brand_pred, is_available_bool,
                model, scaler, brand_encoder
            )
            
            if predicted_sales is not None:
                confidence = model_r2 * 100 if model_r2 else 75
                
                st.markdown(f"""
                <div class="prediction-high">
                    <h2 style="color: #22C55E; margin: 0;">📈 {predicted_sales:,} units</h2>
                    <p style="color: #C9D1D9; font-size: 14px; margin: 10px 0;">Predicted annual sales volume</p>
                    <hr style="margin: 15px 0;">
                    <p style="color: #C9D1D9; text-align: left; font-size: 13px;">
                        <strong>🎯 Model Confidence:</strong> {confidence:.1f}%<br>
                        <strong>💰 Estimated Revenue:</strong> ${predicted_sales * selected_price:,.2f}<br>
                        <strong>📊 Model Features:</strong> Price | Brand | Availability
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                avg_sales = df['sold'].mean()
                if predicted_sales > avg_sales * 1.5:
                    st.success("💡 High potential product! Consider increasing marketing budget.")
                elif predicted_sales < avg_sales * 0.5:
                    st.warning("⚠️ Low potential. Reconsider pricing or target different segment.")
                else:
                    st.info("📊 Moderate potential. Standard marketing approach recommended.")
            else:
                st.error("Prediction failed. Please try different inputs.")
        else:
            st.markdown(f"""
            <div class="insight-box">
                <div class="insight-title">🤖 AI Model Ready</div>
                <div class="insight-text">
                    <strong>Model Performance:</strong><br>
                    • R² Score: {model_r2:.3f}<br>
                    • MAE: {model_mae:.0f} units<br>
                    • Training Data: {len(df):,} products
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.warning("⚠️ AI Model could not be trained. Please ensure sufficient data quality.")

# ============================================================================
# DATA TABLE
# ============================================================================

st.markdown('<div class="section-header">📋 Product Data Explorer</div>', unsafe_allow_html=True)

display_cols = ['brand', 'price', 'sold', 'available', 'revenue']
if 'title' in filtered_df.columns:
    display_cols.insert(1, 'title')
if 'type' in filtered_df.columns:
    display_cols.insert(2, 'type')
if 'city' in filtered_df.columns:
    display_cols.append('city')

display_df = filtered_df[display_cols].copy()
display_df['price'] = display_df['price'].apply(lambda x: f"${x:,.2f}")
display_df['revenue'] = display_df['revenue'].apply(lambda x: f"${x:,.2f}")
display_df['available'] = display_df['available'].map({1: '✅ In Stock', 0: '❌ Out of Stock'})

st.dataframe(display_df, use_container_width=True, hide_index=True)

# ============================================================================
# EXPORT SECTION
# ============================================================================

st.markdown("""
<div class="export-section">
    <div class="export-title">📁 Export Data</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    csv_data = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data (CSV)",
        data=csv_data,
        file_name=f"filtered_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True
    )

with col2:
    excel_data = to_excel_download(filtered_df)
    st.download_button(
        label="📊 Download Report (Excel)",
        data=excel_data,
        file_name=f"ecommerce_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

st.markdown("</div>", unsafe_allow_html=True)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(f"""
<div style="text-align: center; padding: 20px 0;">
    <p style="color: #8B949E; font-size: 12px;">
        Built with Python, Pandas, Scikit-learn, Plotly & Streamlit | 
        📂 Data: E-Commerce Product Scan (USD) | 
        🤖 AI Model: Random Forest (R²: {model_r2:.3f}) |
        🏗️ Created by Mhd Hanafi Akbar
    </p>
</div>
""", unsafe_allow_html=True)