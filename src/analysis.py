"""
Data Analysis Module for Smart City Wellbeing Index
Author: Nettikoppula Abhinay
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def perform_eda(df):
    """
    Perform Exploratory Data Analysis
    
    Parameters:
    df (pandas.DataFrame): Dataframe with calculated WellbeingIndex
    """
    print("🔍 Performing Exploratory Data Analysis...")
    
    # Basic statistics
    print("\n📊 Basic Statistics:")
    print(df[['WellbeingIndex', 'AirQualityIndex', 'GreenCoverPercentage', 
              'TrafficCongestionIndex', 'CrimeRate', 'HealthInfraScore']].describe())
    
    # Top and bottom cities
    print("\n🏆 Top 3 Cities by Wellbeing Index:")
    print(df[['City', 'WellbeingIndex', 'Rank']].head(3))
    
    print("\n📉 Bottom 3 Cities by Wellbeing Index:")
    print(df[['City', 'WellbeingIndex', 'Rank']].tail(3))

def create_visualizations(df, save_path=None):
    """
    Create analysis visualizations
    
    Parameters:
    df (pandas.DataFrame): Data for visualization
    save_path (str): Path to save visuals (optional)
    """
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. City ranking by Wellbeing Index
    sns.barplot(x='City', y='WellbeingIndex', data=df, ax=axes[0,0], palette='viridis')
    axes[0,0].set_title('City Ranking by Wellbeing Index', fontsize=14, fontweight='bold')
    axes[0,0].tick_params(axis='x', rotation=45)
    
    # 2. Correlation heatmap
    numeric_cols = ['AirQualityIndex', 'GreenCoverPercentage', 'TrafficCongestionIndex', 
                    'CrimeRate', 'HealthInfraScore', 'WellbeingIndex']
    correlation_matrix = df[numeric_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                ax=axes[0,1], fmt='.2f')
    axes[0,1].set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    
    # 3. Feature importance (correlation with WellbeingIndex)
    wellbeing_corr = correlation_matrix['WellbeingIndex'].drop('WellbeingIndex')
    wellbeing_corr.sort_values().plot(kind='barh', ax=axes[1,0], color='skyblue')
    axes[1,0].set_title('Feature Correlation with Wellbeing Index', fontsize=14, fontweight='bold')
    axes[1,0].axvline(x=0, color='gray', linestyle='--')
    
    # 4. City comparison radar chart (simplified)
    top_cities = df.nlargest(3, 'WellbeingIndex')['City'].tolist()
    bottom_cities = df.nsmallest(3, 'WellbeingIndex')['City'].tolist()
    
    comparison_data = df[df['City'].isin(top_cities + bottom_cities)]
    pivot_data = comparison_data.pivot_table(values='WellbeingIndex', index='City')
    
    pivot_data.plot(kind='bar', ax=axes[1,1], color=['#2E8B57', '#FF6347', '#1E90FF', '#FFD700', '#9370DB', '#FF69B4'])
    axes[1,1].set_title('Top vs Bottom Cities Comparison', fontsize=14, fontweight='bold')
    axes[1,1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(f'{save_path}/analysis_visualizations.png', dpi=300, bbox_inches='tight')
        print(f"✅ Visualizations saved to {save_path}/analysis_visualizations.png")
    
    plt.show()

def forecast_wellbeing_2030(df):
    """
    Forecast Wellbeing Index for 2030 using Linear Regression
    
    Parameters:
    df (pandas.DataFrame): Current city data
    
    Returns:
    pandas.DataFrame: Data with 2030 predictions
    """
    print("📈 Forecasting Wellbeing Index for 2030...")
    
    # Create synthetic historical data (2020-2025)
    years_historical = np.array([2020, 2021, 2022, 2023, 2024, 2025]).reshape(-1, 1)
    predicted_2030 = {}
    r2_scores = {}
    
    for i, row in df.iterrows():
        city_name = row['City']
        base_score = row['WellbeingIndex']
        
        # Generate realistic trend with some randomness
        np.random.seed(i)  # For reproducible results
        trend_noise = np.random.uniform(-0.02, 0.03, size=len(years_historical))
        historical_scores = base_score + np.cumsum(trend_noise)
        
        # Fit linear regression model
        model = LinearRegression()
        model.fit(years_historical, historical_scores)
        
        # Predict 2030
        future_year = np.array([[2030]])
        forecast_2030 = model.predict(future_year)[0]
        
        # Calculate R² score for model quality
        y_pred = model.predict(years_historical)
        r2 = r2_score(historical_scores, y_pred)
        
        predicted_2030[city_name] = forecast_2030
        r2_scores[city_name] = r2
    
    # Add predictions to dataframe
    df_forecast = df.copy()
    df_forecast['Predicted_2030_WBI'] = df_forecast['City'].map(predicted_2030)
    df_forecast['Change_by_2030'] = df_forecast['Predicted_2030_WBI'] - df_forecast['WellbeingIndex']
    df_forecast['Forecast_R2_Score'] = df_forecast['City'].map(r2_scores)
    
    # Display forecast results
    print("\n🎯 2030 Wellbeing Forecast Results:")
    forecast_summary = df_forecast[['City', 'WellbeingIndex', 'Predicted_2030_WBI', 
                                   'Change_by_2030', 'Forecast_R2_Score']].sort_values('Predicted_2030_WBI', ascending=False)
    print(forecast_summary.round(4))
    
    # Average R² score
    avg_r2 = df_forecast['Forecast_R2_Score'].mean()
    print(f"\n📊 Average Forecast Model R² Score: {avg_r2:.4f}")
    
    return df_forecast

def create_forecast_visualization(df_forecast, save_path=None):
    """
    Create forecast comparison visualization
    
    Parameters:
    df_forecast (pandas.DataFrame): Data with 2030 predictions
    save_path (str): Path to save visualization (optional)
    """
    plt.figure(figsize=(12, 8))
    
    # Sort by current wellbeing for better visualization
    df_sorted = df_forecast.sort_values('WellbeingIndex')
    
    x = range(len(df_sorted))
    width = 0.35
    
    plt.bar([i - width/2 for i in x], df_sorted['WellbeingIndex'], 
            width, label='2025 Current', alpha=0.7, color='blue')
    plt.bar([i + width/2 for i in x], df_sorted['Predicted_2030_WBI'], 
            width, label='2030 Forecast', alpha=0.7, color='green')
    
    # Add change indicators
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        change = row['Change_by_2030']
        color = 'green' if change > 0 else 'red'
        marker = '▲' if change > 0 else '▼'
        plt.annotate(f'{marker} {change:.3f}', 
                    xy=(i, max(row['WellbeingIndex'], row['Predicted_2030_WBI']) + 0.05),
                    ha='center', color=color, fontweight='bold')
    
    plt.xlabel('Cities')
    plt.ylabel('Wellbeing Index')
    plt.title('Wellbeing Index Forecast: 2025 vs 2030', fontsize=16, fontweight='bold')
    plt.xticks(x, df_sorted['City'], rotation=45)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(f'{save_path}/forecast_comparison.png', dpi=300, bbox_inches='tight')
        print(f"✅ Forecast visualization saved to {save_path}/forecast_comparison.png")
    
    plt.show()