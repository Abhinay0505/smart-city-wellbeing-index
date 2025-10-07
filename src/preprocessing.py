"""
Data Preprocessing Module for Smart City Wellbeing Index
Author: Nettikoppula Abhinay
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_clean_data(file_path):
    """
    Load and clean the city data
    
    Parameters:
    file_path (str): Path to the CSV file
    
    Returns:
    pandas.DataFrame: Cleaned dataset
    """
    try:
        df = pd.read_csv(file_path)
        print(f"✅ Data loaded successfully: {len(df)} cities")
        
        # Check for missing values
        missing_values = df.isnull().sum()
        if missing_values.any():
            print(f"⚠️  Missing values found: {missing_values[missing_values > 0]}")
            # Fill missing values with column mean
            df = df.fillna(df.mean())
        
        return df
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

def normalize_data(df, columns_to_scale):
    """
    Normalize data to 0-1 scale
    
    Parameters:
    df (pandas.DataFrame): Input dataframe
    columns_to_scale (list): List of columns to normalize
    
    Returns:
    pandas.DataFrame: Normalized dataframe
    """
    scaler = MinMaxScaler()
    df_normalized = df.copy()
    df_normalized[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])
    print("✅ Data normalized successfully")
    return df_normalized

def calculate_wellbeing_index(df):
    """
    Calculate Wellbeing Index using weighted formula
    
    Formula: WBI = (GreenCover*0.3 + HealthInfra*0.3) - 
                   (AirQuality*0.15 + Traffic*0.15 + CrimeRate*0.1)
    
    Parameters:
    df (pandas.DataFrame): Normalized dataframe
    
    Returns:
    pandas.DataFrame: Dataframe with WellbeingIndex column
    """
    df_calculated = df.copy()
    
    df_calculated['WellbeingIndex'] = (
        (df_calculated['GreenCoverPercentage'] * 0.3) +
        (df_calculated['HealthInfraScore'] * 0.3) -
        (df_calculated['AirQualityIndex'] * 0.15) -
        (df_calculated['TrafficCongestionIndex'] * 0.15) -
        (df_calculated['CrimeRate'] * 0.1)
    )
    
    # Rank cities by Wellbeing Index
    df_calculated['Rank'] = df_calculated['WellbeingIndex'].rank(ascending=False)
    df_calculated = df_calculated.sort_values(by='WellbeingIndex', ascending=False)
    
    print("✅ Wellbeing Index calculated and cities ranked")
    return df_calculated

def prepare_year_wise_data(df):
    """
    Prepare data for Power BI visualization (2025 vs 2030)
    
    Parameters:
    df (pandas.DataFrame): Dataframe with WellbeingIndex and Predicted_2030_WBI
    
    Returns:
    pandas.DataFrame: Year-wise formatted data
    """
    # Create 2025 data
    df_2025 = df[['City', 'WellbeingIndex']].copy()
    df_2025['Year'] = 2025
    df_2025.rename(columns={'WellbeingIndex': 'Wellbeing_Score'}, inplace=True)
    
    # Create 2030 data
    df_2030 = df[['City', 'Predicted_2030_WBI']].copy()
    df_2030['Year'] = 2030
    df_2030.rename(columns={'Predicted_2030_WBI': 'Wellbeing_Score'}, inplace=True)
    
    # Combine both years
    final_df = pd.concat([df_2025, df_2030], ignore_index=True)
    
    print("✅ Year-wise data prepared for Power BI")
    return final_df