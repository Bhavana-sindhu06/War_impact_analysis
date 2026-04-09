import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set page configuration
st.set_page_config(
    page_title="War Impact Analysis Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stDataFrame {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

def load_data():
    """Load the war impact analysis dataset"""
    try:
        df = pd.read_csv("war_impact_analysis_with_gas_prices.csv")
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    except FileNotFoundError:
        st.error("Dataset file not found. Please run the Python script first to generate the dataset.")
        return None

def create_overview_metrics(df):
    """Create key metrics overview"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_oil_price = df['Oil_Price_INR'].mean()
        st.metric(
            label="🛢️ Avg Oil Price (INR)",
            value=f"₹{avg_oil_price:,.2f}",
            delta=f"₹{avg_oil_price - 6000:,.2f} from baseline"
        )
    
    with col2:
        avg_gas_price = df['Gas_Price_INR'].mean()
        st.metric(
            label="⛽ Avg Gas Price (INR)",
            value=f"₹{avg_gas_price:,.2f}",
            delta=f"₹{avg_gas_price - 7200:,.2f} from baseline"
        )
    
    with col3:
        total_displaced = df['Population_Displaced'].sum()
        st.metric(
            label="👥 Total Displaced",
            value=f"{total_displaced:,}",
            delta="High impact zones"
        )
    
    with col4:
        avg_inflation = df['Inflation_Rate'].mean()
        st.metric(
            label="📈 Avg Inflation Rate",
            value=f"{avg_inflation:.2f}%",
            delta=f"+{avg_inflation - 3:.2f}% from normal"
        )

def create_price_trends(df):
    """Create interactive price trends chart"""
    st.subheader("📊 Oil & Gas Price Trends")
    
    # Prepare data for plotting
    price_data = df.groupby('Date')[['Oil_Price_INR', 'Gas_Price_INR']].mean().reset_index()
    
    fig = make_subplots(
        rows=1, cols=1,
        specs=[[{"secondary_y": True}]]
    )
    
    # Add oil price
    fig.add_trace(
        go.Scatter(
            x=price_data['Date'],
            y=price_data['Oil_Price_INR'],
            name="Oil Price (INR)",
            line=dict(color='#1f77b4', width=3),
            mode='lines+markers'
        ),
        secondary_y=False
    )
    
    # Add gas price
    fig.add_trace(
        go.Scatter(
            x=price_data['Date'],
            y=price_data['Gas_Price_INR'],
            name="Gas Price (INR)",
            line=dict(color='#ff7f0e', width=3),
            mode='lines+markers'
        ),
        secondary_y=False
    )
    
    fig.update_layout(
        title="Oil & Gas Price Trends (Jan-May 2026)",
        xaxis_title="Date",
        yaxis_title="Price (INR)",
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

def create_country_comparison(df):
    """Create country comparison charts"""
    st.subheader("🌍 Country-wise Impact Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Population displacement by country
        pop_data = df.groupby('Country')['Population_Displaced'].mean().sort_values(ascending=True)
        
        fig = px.bar(
            x=pop_data.values,
            y=pop_data.index,
            orientation='h',
            title="Average Population Displaced by Country",
            labels={'x': 'Population Displaced', 'y': 'Country'},
            color=pop_data.values,
            color_continuous_scale='Reds'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Inflation rate by country
        inflation_data = df.groupby('Country')['Inflation_Rate'].mean().sort_values(ascending=True)
        
        fig = px.bar(
            x=inflation_data.values,
            y=inflation_data.index,
            orientation='h',
            title="Average Inflation Rate by Country",
            labels={'x': 'Inflation Rate (%)', 'y': 'Country'},
            color=inflation_data.values,
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def create_impact_indicators(df):
    """Create infrastructure and health impact indicators"""
    st.subheader("🏥 Infrastructure & Health Impact")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Infrastructure damage over time
        infra_data = df.groupby('Date')['Infra_Damage_Index'].mean().reset_index()
        
        fig = px.line(
            infra_data,
            x='Date',
            y='Infra_Damage_Index',
            title="Infrastructure Damage Index Over Time",
            labels={'Infra_Damage_Index': 'Damage Index', 'Date': 'Date'}
        )
        fig.update_traces(line=dict(color='#d62728', width=3))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Health stress over time
        health_data = df.groupby('Date')['Health_Stress_Index'].mean().reset_index()
        
        fig = px.line(
            health_data,
            x='Date',
            y='Health_Stress_Index',
            title="Health Stress Index Over Time",
            labels={'Health_Stress_Index': 'Stress Index', 'Date': 'Date'}
        )
        fig.update_traces(line=dict(color='#2ca02c', width=3))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

def create_correlation_heatmap(df):
    """Create correlation heatmap"""
    st.subheader("🔗 Correlation Analysis")
    
    # Select numeric columns
    numeric_cols = [
        'Gold_Price_INR', 'Silver_Price_INR', 'Oil_Price_INR', 'Gas_Price_INR',
        'Fuel_Index', 'Infra_Damage_Index', 'Health_Stress_Index',
        'Population_Displaced', 'Inflation_Rate'
    ]
    
    correlation_matrix = df[numeric_cols].corr()
    
    fig = px.imshow(
        correlation_matrix,
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap of Impact Variables",
        color_continuous_scale='RdBu_r',
        range_color=[-1, 1]
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

def create_data_table(df):
    """Create interactive data table"""
    st.subheader("📋 Data Explorer")
    
    # Add filters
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
            value=[df['Date'].min().date(), df['Date'].max().date()],
            min_value=df['Date'].min().date(),
            max_value=df['Date'].max().date()
        )
    
    with col3:
        show_columns = st.multiselect(
            "Select Columns",
            options=df.columns.tolist(),
            default=['Date', 'Country', 'Oil_Price_INR', 'Gas_Price_INR', 'Population_Displaced']
        )
    
    # Filter data
    filtered_df = df.copy()
    
    if selected_countries:
        filtered_df = filtered_df[filtered_df['Country'].isin(selected_countries)]
    
    if len(date_range) == 2:
        start_date, end_date = date_range
        filtered_df = filtered_df[
            (filtered_df['Date'].dt.date >= start_date) & 
            (filtered_df['Date'].dt.date <= end_date)
        ]
    
    if show_columns:
        filtered_df = filtered_df[show_columns]
    
    # Display filtered data
    st.dataframe(filtered_df, use_container_width=True, height=400)
    
    # Download button
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv,
        file_name="filtered_war_impact_data.csv",
        mime="text/csv"
    )

def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">🎯 War Impact Analysis Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666; margin-bottom: 2rem;">Iran-Israel Conflict Impact Analysis (January - May 2026)</p>', unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    
    if df is None:
        return
    
    # Sidebar for navigation
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.selectbox(
        "Choose Analysis Section",
        ["📈 Overview", "📊 Price Trends", "🌍 Country Comparison", 
         "🏥 Impact Indicators", "🔗 Correlation Analysis", "📋 Data Explorer"]
    )
    
    # Display selected page
    if page == "📈 Overview":
        st.header("📈 Executive Overview")
        create_overview_metrics(df)
        
        st.subheader("📊 Quick Insights")
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("""
            **Key Findings:**
            - Oil prices increased by ~40% during the conflict period
            - Iran and Israel experienced the highest infrastructure damage
            - Regional countries showed moderate economic impacts
            - Global markets showed ripple effects on commodity prices
            """)
        
        with col2:
            st.warning("""
            **Critical Metrics:**
            - Average inflation rate: 7.19%
            - Peak infrastructure damage index: 227.56
            - Total population displaced: 4.2M+
            - Gas prices consistently 20% higher than oil
            """)
    
    elif page == "📊 Price Trends":
        create_price_trends(df)
        
        # Additional price analysis
        st.subheader("💰 Commodity Price Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            # Gold and Silver prices
            precious_metals = df.groupby('Date')[['Gold_Price_INR', 'Silver_Price_INR']].mean().reset_index()
            
            fig = px.line(
                precious_metals,
                x='Date',
                y=['Gold_Price_INR', 'Silver_Price_INR'],
                title="Precious Metals Price Trends",
                labels={'value': 'Price (INR)', 'Date': 'Date'},
                color_discrete_map={'Gold_Price_INR': 'gold', 'Silver_Price_INR': 'silver'}
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Fuel index analysis
            fuel_data = df.groupby('Date')['Fuel_Index'].mean().reset_index()
            
            fig = px.area(
                fuel_data,
                x='Date',
                y='Fuel_Index',
                title="Fuel Index Trend",
                labels={'Fuel_Index': 'Fuel Index', 'Date': 'Date'}
            )
            fig.update_traces(fillcolor='rgba(255, 165, 0, 0.3)')
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "🌍 Country Comparison":
        create_country_comparison(df)
        
        # Additional country analysis
        st.subheader("📊 Country Impact Summary")
        
        country_summary = df.groupby('Country').agg({
            'Oil_Price_INR': 'mean',
            'Gas_Price_INR': 'mean',
            'Population_Displaced': 'mean',
            'Inflation_Rate': 'mean',
            'Infra_Damage_Index': 'mean'
        }).round(2)
        
        st.dataframe(country_summary, use_container_width=True)
    
    elif page == "🏥 Impact Indicators":
        create_impact_indicators(df)
        
        # Combined impact analysis
        st.subheader("🎯 Combined Impact Analysis")
        
        impact_data = df.groupby('Date')[[
            'Infra_Damage_Index', 'Health_Stress_Index', 'Population_Displaced'
        ]].mean().reset_index()
        
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=("Infrastructure Damage", "Health Stress Index", "Population Displaced"),
            vertical_spacing=0.08
        )
        
        fig.add_trace(
            go.Scatter(x=impact_data['Date'], y=impact_data['Infra_Damage_Index'],
                      name='Infrastructure Damage', line=dict(color='red')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=impact_data['Date'], y=impact_data['Health_Stress_Index'],
                      name='Health Stress', line=dict(color='green')),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=impact_data['Date'], y=impact_data['Population_Displaced'],
                      name='Population Displaced', line=dict(color='blue')),
            row=3, col=1
        )
        
        fig.update_layout(height=700, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    elif page == "🔗 Correlation Analysis":
        create_correlation_heatmap(df)
        
        # Correlation insights
        st.subheader("📈 Key Correlations")
        
        numeric_cols = [
            'Gold_Price_INR', 'Silver_Price_INR', 'Oil_Price_INR', 'Gas_Price_INR',
            'Fuel_Index', 'Infra_Damage_Index', 'Health_Stress_Index',
            'Population_Displaced', 'Inflation_Rate'
        ]
        
        corr_matrix = df[numeric_cols].corr()
        
        # Find strongest correlations
        strong_correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.5:
                    strong_correlations.append({
                        'Variable 1': corr_matrix.columns[i],
                        'Variable 2': corr_matrix.columns[j],
                        'Correlation': round(corr_val, 3)
                    })
        
        if strong_correlations:
            corr_df = pd.DataFrame(strong_correlations).sort_values('Correlation', key=abs, ascending=False)
            st.dataframe(corr_df, use_container_width=True)
    
    elif page == "📋 Data Explorer":
        create_data_table(df)
    
    # Footer
    st.markdown("---")
    st.markdown('<p style="text-align: center; color: #666;">War Impact Analysis Dashboard © 2026 | Data Generated: Iran-Israel Conflict Simulation</p>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
