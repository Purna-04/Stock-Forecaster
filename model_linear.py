import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. FETCH & PREPARE DATA

print("Fetching Data")
stock = yf.download("AAPL", start= "2022-01-01", end = "2024-01-01")
stock.columns = stock.columns.droplevel(1)
df = stock[['Close']].copy()     # Use only the Close price

df['Days'] = np.arange(len(df))  # Create feature: number of days since start
print(f"Data ready: {len(df)} trading days")

# 2. SPLIT DATA — Train vs Test

x = df[['Days']] # Input: Day number
y = df['Close']  # Output: Closing price

# 80% train, 20% test — standard ML split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, shuffle = False)
print(f"Training on {len(x_train)}days")
print(f"Testing on {len(x_test)} days")

# 3. TRAIN THE MODEL

print("\n Training Linear Regression Model")
model = LinearRegression()
model.fit(x_train, y_train)
print("Model trained successfully")

# 4. MAKE PREDICTIONS

y_pred = model.predict(x_test)

# 5. Calculate metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("\n MODEL PERFORMANCE:")
print(f"   RMSE : ${rmse:.2f}  (avg prediction error)")
print(f"   MAE  : ${mae:.2f}  (avg absolute error)")
print(f"   R²   : {r2:.4f}  (1.0 = perfect, 0 = useless)")

# 6. VISUALIZE RESULTS

plt.figure(figsize=(15,7))
plt.plot(df.index, df['Close'], label = 'Actual Price', color = 'royalblue', linewidth = 1)
plt.plot(df.index[len(x_train):], y_pred, label = "Predicted Price", color= 'red', linewidth = 2, linestyle = '--')
split_date = df.index[len(x_train)]
plt.axvline(x = split_date, color = 'gray', linestyle = ':', linewidth = 1.5)
plt.text(split_date, df['Close'].max() * 0.98, ' ← Train | Test →', fontsize=10, color='gray')

plt.title('AAPL Stock Price — Linear Regression Prediction', fontsize=16)
plt.xlabel('Date')
plt.ylabel('Price(USD)')
plt.legend()
plt.grid(True, alpha = 0.3)
plt.tight_layout()
plt.savefig('aapl_linear_prediction.png')
plt.show()    
print("\n Chart saved..!")

# 7. PREDICT FUTURE PRICES

print("\n Predicting next 30 days..")
last_day = df['Days'].max()
fututre_days = np.arange(last_day + 1, last_day + 31).reshape(-1, 1)
future_prices = model.predict(fututre_days)

print("\n Next 30 Day Predictions..")
for i, price in enumerate(future_prices, 1):
    print(f" Day +{i:2d}: ${price:.2f}")






