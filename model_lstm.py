import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# 1. FETCH DATA

print("Fetching Data")
stock = yf.download("AAPL", start= "2020-01-01", end = "2024-01-01")
stock.columns = stock.columns.droplevel(1)
close_prices = stock['Close'].values.reshape(-1, 1)
print(f" {len(close_prices)} days of data loaded")

# 2. SCALE DATA

scaler = MinMaxScaler(feature_range = (0,1))
scaled_data = scaler.fit_transform(close_prices)    
print("Data scaled to 0-1 range")

# 3. CREATE SEQUENCES

SEQ_LENGTH = 60 #  Look back 60 trading days

x, y = [], []
for i in range(SEQ_LENGTH, len(scaled_data)):
    x.append(scaled_data[i-SEQ_LENGTH: i, 0])
    y.append(scaled_data[i, 0])

x, y = np.array(x), np.array(y)
x = x.reshape(x.shape[0], x.shape[1], 1 )
print(f" Sequences created: {x.shape[0]} samples of {SEQ_LENGTH} days each")

# 4. TRAIN / TEST SPLIT (80/20)

split = int(len(x) * 0.8)
x_train, x_test = x[split:], x[:split]
y_train, y_test = y[split:], y[:split]
print(f" Training: {len(x_train)} sequences")
print(f" Testing: {len(x_test)} sequences")

# 5. BUILD THE LSTM MODEL

print("n\ Building LSTM Model")
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(SEQ_LENGTH, 1)),
    Dropout(0.2),   
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),      # Fully connected layer
    Dense(1)        # Output: next day's price
])

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

# 6. TRAIN THE MODEL

print("\n Training LSTM Model..")
history = model.fit(
    x_train, y_train,
    batch_size=32,
    epochs=20,          # 20 passes through the data
    validation_split=0.1,
    verbose=1
)
print('Training completed')

# 7. MAKE PREDICTIONS

predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# 8. EVALUATE

rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
mae = mean_absolute_error(y_test_actual, predictions)

print("\n LSTM MODEL PERFORMANCE:")
print(f" RMSE: ${rmse:2f} (avg prediction error)")
print(f" MAE: ${mae:2f} (avg absolute error)")
print(f"\n Compare to Linear Regression - LSTM should be significantly better!")

# 9. VISUALIZE

test_dates = stock.index[len(stock) - len(y_test_actual):]

plt.figure(figsize=(14, 6))
plt.plot(stock.index, stock['Close'],
label='Full History', color='lightblue', linewidth=1)
plt.plot(test_dates, y_test_actual,
       label='Actual Price (Test)', color='royalblue', linewidth=1.5)
plt.plot(test_dates, predictions,
         label='LSTM Predicted', color='red', linewidth=1.5, linestyle='--')
plt.title('AAPL Stock Price — LSTM Neural Network Prediction', fontsize=16)
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lstm_prediction.png')
plt.show()

print("Chart Saved..!")

# 10. PREDICT NEXT 30 DAYS

print("\n Predicting next 30 days into the future..")
last_60_days = scaled_data[-60:]
future_predictions = []

current_input = last_60_days.copy()

for _ in range(30):
    input_seq = current_input[-60:].reshape(1, 60, 1)
    next_price = model.predict(input_seq, verbose=0)
    future_predictions.append(next_price[0, 0])
    current_input = np.append(current_input, next_price)[1:]
    current_input = current_input.reshape(-1, 1)

future_prices = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))
print("\n Next 30 Day Forecast:")
for i, price in enumerate(future_prices, 1):
    print(f"   Day +{i:2d}: ${price[0]:.2f}")
