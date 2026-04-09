import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_war_impact_dataset():
    """
    Generate a comprehensive war impact analysis dataset for Iran-Israel conflict
    """
    
    # Define parameters
    num_rows = 50
    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 5, 31)
    
    # Countries list
    countries = ['Iran', 'Israel', 'India', 'USA', 'China', 'Germany', 'SaudiArabia', 'UAE', 'Turkey', 'Egypt']
    
    # Generate date range
    date_range = []
    current_date = start_date
    while current_date <= end_date and len(date_range) < num_rows:
        date_range.append(current_date)
        current_date += timedelta(days=3)  # Every 3 days to get ~50 rows
    
    # Create base dataset
    data = []
    
    for i, date in enumerate(date_range):
        for country in countries:
            # Base prices with some randomness and trends
            date_factor = i / len(date_range)  # Progress factor for trends
            
            # Gold price (USD) - starting around $2000, increasing with conflict
            gold_price = 2000 + (date_factor * 300) + np.random.normal(0, 50)
            
            # Silver price (USD) - starting around $25, increasing with conflict
            silver_price = 25 + (date_factor * 5) + np.random.normal(0, 2)
            
            # Oil price (USD) - starting around $80, increasing significantly with conflict
            oil_price = 80 + (date_factor * 40) + np.random.normal(0, 5)
            
            # Country-specific adjustments
            if country in ['Iran', 'Israel']:
                # Direct conflict countries have higher impacts
                infra_damage = 50 + (date_factor * 150) + np.random.normal(0, 20)
                health_stress = 60 + (date_factor * 120) + np.random.normal(0, 15)
                population_displaced = 10000 + (date_factor * 50000) + np.random.normal(0, 5000)
                inflation_rate = 8 + (date_factor * 12) + np.random.normal(0, 2)
                fuel_index = 100 + (date_factor * 80) + np.random.normal(0, 10)
            elif country in ['SaudiArabia', 'UAE', 'Turkey', 'Egypt']:
                # Regional countries have moderate impacts
                infra_damage = 20 + (date_factor * 40) + np.random.normal(0, 10)
                health_stress = 30 + (date_factor * 50) + np.random.normal(0, 8)
                population_displaced = 1000 + (date_factor * 5000) + np.random.normal(0, 1000)
                inflation_rate = 4 + (date_factor * 6) + np.random.normal(0, 1)
                fuel_index = 100 + (date_factor * 40) + np.random.normal(0, 8)
            else:
                # Global countries have lower direct impacts
                infra_damage = 5 + (date_factor * 15) + np.random.normal(0, 5)
                health_stress = 10 + (date_factor * 25) + np.random.normal(0, 5)
                population_displaced = 100 + (date_factor * 1000) + np.random.normal(0, 200)
                inflation_rate = 2 + (date_factor * 4) + np.random.normal(0, 0.5)
                fuel_index = 100 + (date_factor * 20) + np.random.normal(0, 5)
            
            # Ensure non-negative values
            infra_damage = max(0, infra_damage)
            health_stress = max(0, health_stress)
            population_displaced = max(0, population_displaced)
            inflation_rate = max(0, inflation_rate)
            fuel_index = max(0, fuel_index)
            
            data.append({
                'Date': date.strftime('%Y-%m-%d'),
                'Country': country,
                'Gold_Price_USD': round(gold_price, 2),
                'Silver_Price_USD': round(silver_price, 2),
                'Oil_Price_USD': round(oil_price, 2),
                'Fuel_Index': round(fuel_index, 2),
                'Infra_Damage_Index': round(infra_damage, 2),
                'Health_Stress_Index': round(health_stress, 2),
                'Population_Displaced': int(population_displaced),
                'Inflation_Rate': round(inflation_rate, 2)
            })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Convert USD to INR (1 USD = 83 INR)
    conversion_rate = 83
    
    df['Gold_Price_INR'] = df['Gold_Price_USD'] * conversion_rate
    df['Silver_Price_INR'] = df['Silver_Price_USD'] * conversion_rate
    df['Oil_Price_INR'] = df['Oil_Price_USD'] * conversion_rate
    
    # Add Gas_Price_INR = Oil_Price_INR * 1.2
    df['Gas_Price_INR'] = df['Oil_Price_INR'] * 1.2
    
    # Remove USD columns
    df = df.drop(['Gold_Price_USD', 'Silver_Price_USD', 'Oil_Price_USD'], axis=1)
    
    # Round INR prices to 2 decimal places
    df['Gold_Price_INR'] = df['Gold_Price_INR'].round(2)
    df['Silver_Price_INR'] = df['Silver_Price_INR'].round(2)
    df['Oil_Price_INR'] = df['Oil_Price_INR'].round(2)
    df['Gas_Price_INR'] = df['Gas_Price_INR'].round(2)
    
    return df

def create_visualizations(df):
    """
    Create data visualizations for the war impact analysis
    """
    
    # Set style for better looking plots
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('War Impact Analysis - Iran-Israel Conflict 2026', fontsize=16, fontweight='bold')
    
    # Convert Date column to datetime for plotting
    df['Date'] = pd.to_datetime(df['Date'])
    
    # 1. Oil Price Trend
    oil_avg = df.groupby('Date')['Oil_Price_INR'].mean()
    axes[0, 0].plot(oil_avg.index, oil_avg.values, linewidth=2, color='darkblue')
    axes[0, 0].set_title('Oil Price Trend (INR)', fontweight='bold')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Oil Price (INR)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Gas Price Trend
    gas_avg = df.groupby('Date')['Gas_Price_INR'].mean()
    axes[0, 1].plot(gas_avg.index, gas_avg.values, linewidth=2, color='darkgreen')
    axes[0, 1].set_title('Gas Price Trend (INR)', fontweight='bold')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Gas Price (INR)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. Population Displacement by Country
    pop_displaced = df.groupby('Country')['Population_Displaced'].mean().sort_values(ascending=False)
    axes[1, 0].bar(pop_displaced.index, pop_displaced.values, color='coral')
    axes[1, 0].set_title('Average Population Displaced by Country', fontweight='bold')
    axes[1, 0].set_xlabel('Country')
    axes[1, 0].set_ylabel('Population Displaced')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 4. Inflation Rate by Country
    inflation_avg = df.groupby('Country')['Inflation_Rate'].mean().sort_values(ascending=False)
    axes[1, 1].bar(inflation_avg.index, inflation_avg.values, color='purple')
    axes[1, 1].set_title('Average Inflation Rate by Country', fontweight='bold')
    axes[1, 1].set_xlabel('Country')
    axes[1, 1].set_ylabel('Inflation Rate (%)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('war_impact_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create correlation heatmap
    plt.figure(figsize=(12, 8))
    
    # Select numeric columns for correlation
    numeric_cols = ['Gold_Price_INR', 'Silver_Price_INR', 'Oil_Price_INR', 'Gas_Price_INR', 
                   'Fuel_Index', 'Infra_Damage_Index', 'Health_Stress_Index', 
                   'Population_Displaced', 'Inflation_Rate']
    
    correlation_matrix = df[numeric_cols].corr()
    
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f', cbar_kws={"shrink": .8})
    plt.title('Correlation Heatmap - War Impact Variables', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('war_impact_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """
    Main function to generate dataset and create visualizations
    """
    print("=" * 60)
    print("WAR IMPACT ANALYSIS - IRAN-ISRAEL CONFLICT 2026")
    print("=" * 60)
    
    # Generate dataset
    print("\n📊 Generating war impact analysis dataset...")
    df = generate_war_impact_dataset()
    
    # Display first 5 rows
    print("\n📋 First 5 rows of the dataset:")
    print("-" * 50)
    print(df.head())
    
    # Display dataset info
    print("\n📈 Dataset Information:")
    print("-" * 50)
    df.info()
    
    # Display summary statistics
    print("\n📊 Summary Statistics:")
    print("-" * 50)
    print(df.describe())
    
    # Save dataset to CSV
    output_file = "war_impact_analysis_with_gas_prices.csv"
    df.to_csv(output_file, index=False)
    print(f"\n✅ Dataset successfully saved as '{output_file}'")
    print(f"📁 Total rows: {len(df)}")
    print(f"📁 Total columns: {len(df.columns)}")
    
    # Create visualizations
    print("\n🎨 Creating data visualizations...")
    create_visualizations(df)
    
    print("\n📊 Visualizations saved:")
    print("   - war_impact_visualizations.png")
    print("   - war_impact_correlation_heatmap.png")
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE! 🎯")
    print("=" * 60)

if __name__ == "__main__":
    main()
