import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

print("Fetching Stock Data..")

ticker = "AAPL"
stock = yf.download(ticker, start="2022-01-01", end="2024-01-01")

print("\n Shape of Data: (rows, column):", stock.shape)
print("\n First 5 rows: ")
print(stock.head())

print("\n Last 5 rows: ")
print(stock.tail())

print("\n Basic Statistics: ")
print(stock.describe())

print("\n Column Names: ", stock.columns.tolist())

stock.columns = stock.columns.droplevel(1) # Simplifies column names
plt.figure(figsize = (15,7))
plt.plot(stock['Close'], color = 'royalblue', linewidth = 1.5)
plt.title('AAPL Closing Price (2022-2024)', fontsize = 16)
plt.xlabel('Date')
plt.ylabel('Price(USD)')
plt.grid(True, alpha = 0.3)
plt.tight_layout()
plt.savefig('aapl_price.png')
plt.show()

stock['MA_50'] = stock['Close'].rolling(window = 50).mean()
stock['MA_200'] = stock['Close'].rolling(window = 50).mean()

plt.figure(figsize = (15,7))
plt.plot(stock['Close'], label = 'Closing Price', color = 'royalblue', linewidth = 1)
plt.plot(stock['MA_50'], label = '5-Day MA', color = 'orange', linewidth = 1.5)
plt.plot(stock = ['MA_200'], label = '200-Day MA', color = 'red', linewidth = 1.5)
plt.title ('AAPL Closing Price with Moving Averages', fontsize = 16)
plt.xlabel('Date')
plt.ylabel('Proce(USD)')
plt.legend()
plt.grid(True, alpha = 0.3)
plt.tight_layout()
plt.savefig('aapl_moving_averages.png')
plt.show()

print("\n Done..!")
               
               
