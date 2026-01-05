from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import numpy as np
import requests

#API url
url = "https://archive-api.open-meteo.com/v1/archive"

# Asking for Temp, Cloud Cover, and Diffusion
params = {
    "latitude": 19.997,
    "longitude": 73.75,
    "start_date": "2020-05-15",
    "end_date": "2020-06-17",
    "hourly": "temperature_2m,cloudcover,shortwave_radiation,diffuse_radiation",
    "timezone": "Asia/Kolkata" 
}

#Get the data
try:
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()
except requests.exceptions.RequestException as e:
    print(f"Error fetching weather data: {e}")
    exit(1)

#Convert to Pandas DataFrame
try:
    weather_df = pd.DataFrame(data['hourly'])
    weather_df = weather_df.rename(columns={'temperature_2m': 'temperature', 'shortwave_radiation': 'GHI', 'diffuse_radiation': 'DHI'})
except (KeyError, ValueError) as e:
    print(f"Error processing weather data: {e}")
    exit(1)

#solar_farm_df
try:
    solar_df = pd.read_csv('02_Plant_1_Generation_Data.csv')
except FileNotFoundError:
    print("Error: Plant_1_Generation_Data.csv not found. Ensure the file is in the project directory.")
    exit(1)
except Exception as e:
    print(f"Error reading CSV file: {e}")
    exit(1)
solar_df = solar_df.rename(columns={'DATE_TIME': 'time', 'DC_POWER': 'DC_power', 'AC_POWER': 'AC_power'})

#Fixing dates
weather_df['time'] = pd.to_datetime(weather_df['time']).dt.tz_localize(None)
solar_df['time'] = pd.to_datetime(solar_df['time'], dayfirst=True)

#Fixing time period
solar_df = solar_df.set_index('time')
solar_hourly = solar_df.resample('1h').mean(numeric_only=True)
solar_hourly = solar_hourly.reset_index()
solar_hourly = solar_hourly.drop(columns=['PLANT_ID', 'DAILY_YIELD', 'TOTAL_YIELD'])

#Merging DataFrames
final_df = pd.merge(weather_df, solar_hourly, on='time', how='inner')

#Fixing missing values
final_df = final_df.interpolate(method='linear')

#Feature Engineering
#column showing the power generated 24 hours ago
final_df['AC_power_lag_24h'] = final_df['AC_power'].shift(24)

#column showing the power generated 48 hours ago
final_df['AC_power_lag_48h'] = final_df['AC_power'].shift(48)

#rolling mean (The "general vibe" around that time)
final_df['AC_power_rolling_24h'] = final_df['AC_power'].shift(24).rolling(window=3, center=True).mean()

#feature that relates Sunlight to Temperature (solar efficiency decreases with rising temp)
final_df['Sun_Temp_Ratio'] = final_df['GHI'] / (final_df['temperature'] + 1) 

#gives the model understanding of hour 23 and 0 
final_df['Hour_Sin'] = np.sin(2 * np.pi * final_df['time'].dt.hour / 24)
final_df['Hour_Cos'] = np.cos(2 * np.pi * final_df['time'].dt.hour / 24)

#making final changes
final_df = final_df.dropna()
print(final_df.head())

#Defining X and y for ML
features = ['temperature', 'cloudcover', 'GHI', 'DHI', 
            'AC_power_lag_24h', 'AC_power_lag_48h', 'AC_power_rolling_24h', 
            'Sun_Temp_Ratio', 'Hour_Sin', 'Hour_Cos']
X = final_df[features]
y = final_df['AC_power']

#Training the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, shuffle=False)
model = RandomForestRegressor(n_estimators=500, max_depth=25, min_samples_leaf=4, min_samples_split=10, random_state=123)
model.fit(X_train, y_train)

#Testing
predictions = model.predict(X_test)

#night time constraint
night_indices = X_test['GHI'] == 0
predictions[night_indices] = 0

#metrics
errors = mean_absolute_error(y_test, predictions)
accuracy = r2_score(y_test, predictions)

print(f"Mean Absolute Error: {errors} kW")
print(f"Accuracy: {accuracy}")

#visualizing accuracy
import matplotlib.pyplot as plt

comparison = pd.DataFrame({'Actual': y_test, 'Predicted': predictions})
comparison = comparison.sort_index() 

plt.figure(figsize=(12, 6))
plt.plot(comparison['Actual'].iloc[:100].values, label='Reality', color='black')
plt.plot(comparison['Predicted'].iloc[:100].values, label='AI Prediction', color='green', linestyle='--')
plt.title("Prediction vs Reality")
plt.ylabel("AC Power (kW)")
plt.xlabel("Hours")
plt.legend()
plt.show()

