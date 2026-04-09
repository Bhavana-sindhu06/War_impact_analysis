import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Advanced War Impact Analysis Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        border: 1px solid rgba(255,255,255,0.18);
        backdrop-filter: blur(4px);
        transition: transform 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .stDataFrame {
        border-radius: 15px;
        overflow: hidden;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stSelectbox > div > div {
        background: white;
        border-radius: 10px;
    }
    .section-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class DataProcessor:
    def __init__(self, df):
        self.df = df.copy()
        self.original_df = df.copy()
        self.missing_values = {}
        self.outliers = {}
        self.clean_data()
    
    def clean_data(self):
        """Handle missing values and outliers"""
        # Check for missing values
        self.missing_values = self.df.isnull().sum().to_dict()
        
        # Fill missing values with median for numeric columns
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].median(), inplace=True)
        
        # Detect outliers using Isolation Forest
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        numeric_data = self.df[numeric_columns]
        outlier_labels = iso_forest.fit_predict(numeric_data)
        
        # Store outlier information
        self.outliers['count'] = (outlier_labels == -1).sum()
        self.outliers['indices'] = np.where(outlier_labels == -1)[0]
        
        # Remove extreme outliers
        self.df = self.df.iloc[outlier_labels == 1].reset_index(drop=True)
        
        return self.df
    
    def get_pre_war_post_war_data(self, war_start_date='2026-02-15'):
        """Split data into pre-war and post-war periods"""
        war_start = pd.to_datetime(war_start_date)
        
        pre_war = self.df[self.df['Date'] < war_start].copy()
        post_war = self.df[self.df['Date'] >= war_start].copy()
        
        return pre_war, post_war

class MLModels:
    def __init__(self, df):
        self.df = df.copy()
        self.models = {}
        self.results = {}
        self.prepare_data()
    
    def prepare_data(self):
        """Prepare data for ML models"""
        # Encode categorical variables
        le = LabelEncoder()
        self.df['Country_encoded'] = le.fit_transform(self.df['Country'])
        
        # Feature engineering
        self.df['Day_of_Year'] = self.df['Date'].dt.dayofyear
        self.df['Month'] = self.df['Date'].dt.month
        
        # Select features and target
        self.features = ['Country_encoded', 'Day_of_Year', 'Month', 
                        'Fuel_Index', 'Gold_Price_INR', 'Silver_Price_INR']
        self.target = 'Oil_Price_INR'
        
        X = self.df[self.features]
        y = self.df[self.target]
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
    
    def train_models(self):
        """Train multiple ML models"""
        models_config = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Decision Tree': DecisionTreeRegressor(random_state=42),
            'SVM': SVR(kernel='rbf', C=100, gamma=0.1),
            'XGBoost': XGBRegressor(n_estimators=100, random_state=42)
        }
        
        for name, model in models_config.items():
            st.write(f"🔄 Training {name}...")
            
            if name == 'SVM':
                model.fit(self.X_train_scaled, self.y_train)
                y_pred = model.predict(self.X_test_scaled)
            else:
                model.fit(self.X_train, self.y_train)
                y_pred = model.predict(self.X_test)
            
            # Calculate metrics
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            self.models[name] = model
            self.results[name] = {
                'MSE': mse,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2,
                'predictions': y_pred
            }
        
        return self.results

def load_data():
    """Load and prepare the war impact analysis dataset"""
    try:
        df = pd.read_csv("war_impact_analysis_with_gas_prices.csv")
        # Convert Date column to datetime immediately after loading
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    except FileNotFoundError:
        st.error("Dataset file not found. Please run the Python script first to generate the dataset.")
        return None

def create_data_quality_section(df):
    """Create data quality analysis section"""
    st.markdown('<div class="section-header">📊 Data Quality Analysis</div>', unsafe_allow_html=True)
    
    processor = DataProcessor(df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔍 Missing Values Analysis")
        missing_df = pd.DataFrame(list(processor.missing_values.items()), 
                                 columns=['Column', 'Missing Count'])
        missing_df['Percentage'] = (missing_df['Missing Count'] / len(df) * 100).round(2)
        st.dataframe(missing_df, use_container_width=True)
        
        # Missing values visualization
        if missing_df['Missing Count'].sum() > 0:
            fig = px.bar(missing_df, x='Column', y='Missing Count', 
                        title="Missing Values by Column",
                        color='Percentage', color_continuous_scale='Reds')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No missing values found in the dataset!")
    
    with col2:
        st.subheader("🚨 Outlier Detection")
        st.info(f"📊 **Outlier Summary:**")
        st.write(f"- Total outliers detected: {processor.outliers['count']}")
        st.write(f"- Outlier percentage: {(processor.outliers['count']/len(df)*100):.2f}%")
        
        # Outlier visualization
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:6]  # Limit to 6 columns
        fig = make_subplots(rows=2, cols=3, subplot_titles=numeric_cols)
        
        for i, col in enumerate(numeric_cols):
            row = (i // 3) + 1
            col_num = (i % 3) + 1
            
            fig.add_trace(
                go.Box(y=df[col], name=col, boxpoints='outliers'),
                row=row, col=col_num
            )
        
        fig.update_layout(height=400, showlegend=False, 
                         title_text="Box Plot Analysis for Outlier Detection")
        st.plotly_chart(fig, use_container_width=True)
    
    return processor.clean_data()

def create_war_impact_comparison(df):
    """Create before vs after war comparison"""
    st.markdown('<div class="section-header">⚔️ Before vs After War Analysis</div>', unsafe_allow_html=True)
    
    processor = DataProcessor(df)
    pre_war, post_war = processor.get_pre_war_post_war_data()
    
    # Calculate differences
    comparison_metrics = ['Oil_Price_INR', 'Gas_Price_INR', 'Gold_Price_INR', 
                         'Silver_Price_INR', 'Inflation_Rate', 'Population_Displaced',
                         'Infra_Damage_Index', 'Health_Stress_Index', 'Fuel_Index']
    
    pre_avg = pre_war[comparison_metrics].mean()
    post_avg = post_war[comparison_metrics].mean()
    difference = post_avg - pre_avg
    percentage_change = (difference / pre_avg * 100).round(2)
    
    # Create comparison table
    comparison_df = pd.DataFrame({
        'Pre-War Average': pre_avg.round(2),
        'Post-War Average': post_avg.round(2),
        'Absolute Difference': difference.round(2),
        'Percentage Change (%)': percentage_change
    })
    
    st.dataframe(comparison_df.style.background_gradient(cmap='RdYlBu_r'), 
                use_container_width=True)
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Price comparison bar chart
        price_metrics = ['Oil_Price_INR', 'Gas_Price_INR', 'Gold_Price_INR', 'Silver_Price_INR']
        price_comparison = comparison_df.loc[price_metrics, ['Pre-War Average', 'Post-War Average']]
        
        fig = go.Figure()
        for metric in price_comparison.index:
            fig.add_trace(go.Bar(
                name=metric.replace('_INR', ''),
                x=['Pre-War', 'Post-War'],
                y=price_comparison.loc[metric],
                text=price_comparison.loc[metric].round(0),
                textposition='auto'
            ))
        
        fig.update_layout(title="Price Comparison: Before vs After War",
                         barmode='group', height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Impact indicators comparison
        impact_metrics = ['Inflation_Rate', 'Population_Displaced', 
                          'Infra_Damage_Index', 'Health_Stress_Index']
        impact_comparison = comparison_df.loc[impact_metrics, ['Pre-War Average', 'Post-War Average']]
        
        fig = go.Figure()
        for metric in impact_comparison.index:
            fig.add_trace(go.Bar(
                name=metric.replace('_', ' '),
                x=['Pre-War', 'Post-War'],
                y=impact_comparison.loc[metric],
                text=impact_comparison.loc[metric].round(1),
                textposition='auto'
            ))
        
        fig.update_layout(title="Impact Indicators: Before vs After War",
                         barmode='group', height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Percentage change visualization
    st.subheader("📈 Percentage Change Analysis")
    
    # Filter out infinite values for visualization
    valid_changes = percentage_change.replace([np.inf, -np.inf], np.nan).dropna()
    
    fig = px.bar(x=valid_changes.index, y=valid_changes.values,
                 title="Percentage Change in Key Metrics (Post-War vs Pre-War)",
                 labels={'x': 'Metrics', 'y': 'Percentage Change (%)'},
                 color=valid_changes.values, color_continuous_scale='RdYlBu')
    
    fig.update_layout(height=500)
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    st.plotly_chart(fig, use_container_width=True)
    
    return pre_war, post_war

def create_ml_analysis(df):
    """Create machine learning analysis section"""
    st.markdown('<div class="section-header">🤖 Machine Learning Analysis</div>', unsafe_allow_html=True)
    
    # Initialize and train models
    ml_models = MLModels(df)
    
    with st.spinner("🔄 Training ML models..."):
        results = ml_models.train_models()
    
    # Model performance comparison
    st.subheader("📊 Model Performance Comparison")
    
    performance_data = []
    for model_name, metrics in results.items():
        performance_data.append({
            'Model': model_name,
            'RMSE': metrics['RMSE'],
            'MAE': metrics['MAE'],
            'R² Score': metrics['R2']
        })
    
    performance_df = pd.DataFrame(performance_data)
    st.dataframe(performance_df.style.background_gradient(cmap='RdYlBu_r'), 
                use_container_width=True)
    
    # Visualize model performance
    col1, col2 = st.columns(2)
    
    with col1:
        # RMSE comparison
        fig = px.bar(performance_df, x='Model', y='RMSE',
                    title="Model Comparison - RMSE (Lower is Better)",
                    color='RMSE', color_continuous_scale='Reds')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # R² Score comparison
        fig = px.bar(performance_df, x='Model', y='R² Score',
                    title="Model Comparison - R² Score (Higher is Better)",
                    color='R² Score', color_continuous_scale='Greens')
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance (for Random Forest)
    if 'Random Forest' in ml_models.models:
        st.subheader("🎯 Feature Importance Analysis")
        
        rf_model = ml_models.models['Random Forest']
        feature_importance = pd.DataFrame({
            'Feature': ml_models.features,
            'Importance': rf_model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        fig = px.bar(feature_importance, x='Importance', y='Feature',
                    title="Random Forest Feature Importance",
                    orientation='h', color='Importance',
                    color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
    
    # Prediction vs Actual visualization
    st.subheader("🎯 Predictions vs Actual Values")
    
    fig = make_subplots(rows=2, cols=2, 
                       subplot_titles=list(results.keys()))
    
    for i, (model_name, metrics) in enumerate(results.items()):
        row = (i // 2) + 1
        col = (i % 2) + 1
        
        fig.add_trace(
            go.Scatter(
                x=ml_models.y_test, 
                y=metrics['predictions'],
                mode='markers',
                name=model_name,
                text=f'R² = {metrics["R2"]:.3f}'
            ),
            row=row, col=col
        )
        
        # Add perfect prediction line
        min_val = min(ml_models.y_test.min(), metrics['predictions'].min())
        max_val = max(ml_models.y_test.max(), metrics['predictions'].max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val], 
                y=[min_val, max_val],
                mode='lines',
                line=dict(dash='dash', color='red'),
                name='Perfect Prediction',
                showlegend=False
            ),
            row=row, col=col
        )
    
    fig.update_layout(height=600, title_text="Model Predictions vs Actual Values")
    st.plotly_chart(fig, use_container_width=True)

def create_comprehensive_visualizations(df):
    """Create comprehensive data visualizations"""
    st.markdown('<div class="section-header">📊 Comprehensive Data Visualizations</div>', unsafe_allow_html=True)
    
    # Time series analysis
    st.subheader("📈 Time Series Analysis")
    
    daily_avg = df.groupby('Date').agg({
        'Oil_Price_INR': 'mean',
        'Gas_Price_INR': 'mean',
        'Gold_Price_INR': 'mean',
        'Silver_Price_INR': 'mean',
        'Inflation_Rate': 'mean'
    }).reset_index()
    
    fig = make_subplots(rows=3, cols=1, 
                       subplot_titles=('Oil & Gas Prices', 'Precious Metals', 'Inflation Rate'),
                       vertical_spacing=0.08)
    
    # Oil & Gas
    fig.add_trace(go.Scatter(x=daily_avg['Date'], y=daily_avg['Oil_Price_INR'],
                           name='Oil Price', line=dict(color='blue')), row=1, col=1)
    fig.add_trace(go.Scatter(x=daily_avg['Date'], y=daily_avg['Gas_Price_INR'],
                           name='Gas Price', line=dict(color='orange')), row=1, col=1)
    
    # Precious Metals
    fig.add_trace(go.Scatter(x=daily_avg['Date'], y=daily_avg['Gold_Price_INR'],
                           name='Gold Price', line=dict(color='gold')), row=2, col=1)
    fig.add_trace(go.Scatter(x=daily_avg['Date'], y=daily_avg['Silver_Price_INR'],
                           name='Silver Price', line=dict(color='gray')), row=2, col=1)
    
    # Inflation
    fig.add_trace(go.Scatter(x=daily_avg['Date'], y=daily_avg['Inflation_Rate'],
                           name='Inflation Rate', line=dict(color='red')), row=3, col=1)
    
    fig.update_layout(height=800, title_text="Time Series Analysis of Key Indicators")
    st.plotly_chart(fig, use_container_width=True)
    
    # Country-wise analysis
    st.subheader("🌍 Country-wise Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Pie chart for population displacement
        country_displaced = df.groupby('Country')['Population_Displaced'].sum().sort_values(ascending=False)
        
        fig = px.pie(values=country_displaced.values, names=country_displaced.index,
                    title="Population Displacement by Country")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Box plot for oil prices by country
        fig = px.box(df, x='Country', y='Oil_Price_INR',
                    title="Oil Price Distribution by Country")
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    st.subheader("🔗 Correlation Analysis")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                   title="Correlation Heatmap of All Variables",
                   color_continuous_scale='RdBu_r')
    st.plotly_chart(fig, use_container_width=True)

def create_executive_dashboard(df):
    """Create executive summary dashboard"""
    st.markdown('<div class="section-header">📊 Executive Dashboard</div>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_oil = df['Oil_Price_INR'].mean()
        st.metric("🛢️ Avg Oil Price", f"₹{avg_oil:,.0f}")
    
    with col2:
        total_displaced = df['Population_Displaced'].sum()
        st.metric("👥 Total Displaced", f"{total_displaced:,}")
    
    with col3:
        avg_inflation = df['Inflation_Rate'].mean()
        st.metric("📈 Avg Inflation", f"{avg_inflation:.1f}%")
    
    with col4:
        max_damage = df['Infra_Damage_Index'].max()
        st.metric("🏢 Max Damage", f"{max_damage:.0f}")
    
    # War timeline
    st.subheader("📅 War Impact Timeline")
    
    timeline_data = df.groupby('Date').agg({
        'Infra_Damage_Index': 'mean',
        'Health_Stress_Index': 'mean',
        'Population_Displaced': 'sum'
    }).reset_index()
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(go.Scatter(x=timeline_data['Date'], y=timeline_data['Infra_Damage_Index'],
                           name='Infrastructure Damage', line=dict(color='red')),
                 secondary_y=False)
    fig.add_trace(go.Scatter(x=timeline_data['Date'], y=timeline_data['Health_Stress_Index'],
                           name='Health Stress', line=dict(color='orange')),
                 secondary_y=False)
    fig.add_trace(go.Scatter(x=timeline_data['Date'], y=timeline_data['Population_Displaced'],
                           name='Population Displaced', line=dict(color='blue')),
                 secondary_y=True)
    
    fig.update_yaxes(title_text="Damage Index", secondary_y=False)
    fig.update_yaxes(title_text="Population Displaced", secondary_y=True)
    fig.update_layout(title="War Impact Timeline")
    st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">🎯 Advanced War Impact Analysis Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666; margin-bottom: 2rem;">Comprehensive ML-Driven Analysis of Iran-Israel Conflict Impact</p>', unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    
    if df is None:
        return
    
    # Sidebar navigation
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.selectbox(
        "Choose Analysis Section",
        ["📈 Executive Dashboard", "🔍 Data Quality Analysis", "⚔️ Before vs After War",
         "🤖 Machine Learning Analysis", "📊 Comprehensive Visualizations", "📋 Data Explorer"]
    )
    
    # Display selected page
    if page == "📈 Executive Dashboard":
        create_executive_dashboard(df)
    
    elif page == "🔍 Data Quality Analysis":
        clean_df = create_data_quality_section(df)
        st.success(f"✅ Data cleaning completed. Dataset now has {len(clean_df)} rows.")
    
    elif page == "⚔️ Before vs After War":
        create_war_impact_comparison(df)
    
    elif page == "🤖 Machine Learning Analysis":
        create_ml_analysis(df)
    
    elif page == "📊 Comprehensive Visualizations":
        create_comprehensive_visualizations(df)
    
    elif page == "📋 Data Explorer":
        st.subheader("📋 Interactive Data Explorer")
        
        # Filters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            selected_countries = st.multiselect(
                "Select Countries",
                options=df['Country'].unique(),
                default=df['Country'].unique()[:5]
            )
        
        with col2:
            date_range = st.date_input(
                "Select Date Range",
                value=[df['Date'].min().date(), df['Date'].max().date()]
            )
        
        with col3:
            show_columns = st.multiselect(
                "Select Columns",
                options=df.columns.tolist(),
                default=['Date', 'Country', 'Oil_Price_INR', 'Gas_Price_INR']
            )
        
        # Filter and display data
        filtered_df = df.copy()
        if selected_countries:
            filtered_df = filtered_df[filtered_df['Country'].isin(selected_countries)]
        if len(date_range) == 2:
            filtered_df = filtered_df[
                (filtered_df['Date'].dt.date >= date_range[0]) & 
                (filtered_df['Date'].dt.date <= date_range[1])
            ]
        if show_columns:
            filtered_df = filtered_df[show_columns]
        
        st.dataframe(filtered_df, use_container_width=True, height=400)
        
        # Download button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data",
            data=csv,
            file_name="filtered_war_impact_data.csv",
            mime="text/csv"
        )
    
    # Footer
    st.markdown("---")
    st.markdown('<p style="text-align: center; color: #666;">Advanced War Impact Analysis Dashboard © 2026 | Powered by Machine Learning</p>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
