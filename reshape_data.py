import pandas as pd

# 👇 Correct path to your CSV file inside the "data" folder
df = pd.read_csv(r"C:\Users\abhin\OneDrive\Desktop\Abhi\WID\data\city_forecast_2030.csv")

# Create 2025 data
df_2025 = df[["City", "WellbeingIndex"]].copy()
df_2025["Year"] = 2025
df_2025.rename(columns={"WellbeingIndex": "Wellbeing_Score"}, inplace=True)

# Create 2030 data
df_2030 = df[["City", "Predicted_2030_WBI"]].copy()
df_2030["Year"] = 2030
df_2030.rename(columns={"Predicted_2030_WBI": "Wellbeing_Score"}, inplace=True)

# Combine both datasets
final_df = pd.concat([df_2025, df_2030], ignore_index=True)

# Save the reshaped data (this will be created in the main folder)
final_df.to_csv("city_wellbeing_yearwise.csv", index=False)

print("✅ city_wellbeing_yearwise.csv created successfully!")
