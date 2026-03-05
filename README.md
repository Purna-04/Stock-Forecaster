# 📈 AI Stock Price Forecaster

A machine learning web app that predicts stock prices using LSTM Neural Networks and Linear Regression — built with Python, TensorFlow, and Streamlit.

🔗 **Live App:** [Click here to try it](https://stock-forecaster-seappgpmks5zjyzqxh5yb78.streamlit.app/)

---

## 🚀 Features

- 📥 Fetch real-time stock data for any ticker (AAPL, TSLA, BTC-USD)
- 📊 Visualize price history with moving averages (50-day & 200-day)
- 🤖 Predict prices using Linear Regression
- 🧠 Predict prices using LSTM Neural Network
- 🔮 Forecast up to 60 days into the future
- 📈 Works with stocks, ETFs, and cryptocurrency

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | LSTM Neural Network |
| Scikit-learn | Linear Regression |
| yFinance | Real-time stock data |
| Streamlit | Web app deployment |
| Plotly | Interactive charts |
| Pandas / NumPy | Data processing |

---

## 📦 Installation
```bash
git clone https://github.com/Purna-04/Stock-Forecaster.git
cd Stock-Forecaster
pip install -r requirements.txt
streamlit run app.py
```

---

## 📊 How It Works

1. Enter any stock ticker (e.g. AAPL, TSLA, BTC-USD)
2. Select date range and model type
3. Click **Run Forecast**
4. View predictions and future forecast charts

---

## 🧠 Models Used

**Linear Regression**
- Uses day number as input feature
- Fast and simple baseline model

**LSTM Neural Network**
- Uses 60-day sequences to learn price patterns
- 2-layer LSTM with Dropout regularization
- Much more accurate than Linear Regression

---

## 📁 Project Structure
```
Stock-Forecaster/
├── app.py              # Main Streamlit web app
├── explore.py          # Data exploration script
├── model_linear.py     # Linear Regression model
├── model_lstm.py       # LSTM Neural Network model
├── requirements.txt    # Dependencies
└── README.md           # Project documentation
```

---

## 🙋 Author

**Purna** — Aspiring FinTech AI Engineer

[![GitHub](https://img.shields.io/badge/GitHub-Purna--04-black?logo=github)](https://github.com/Purna-04)