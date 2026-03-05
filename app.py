import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

st.set_page_config(
    page_title="Stock Price Forecaster",
    page_icon=" ",
    layout="wide"
)

st.title(" AI Stock Price Forecaster")
st.markdown("*Built with LSTM Neural Networks & Linear Regression*")


st.sidebar.header(" Settings")

ticker = st.sidebar.text_input(
    "Stock Ticker", 
    value="AAPL",
    help="Try: AAPL, TSLA, GOOGL, MSFT, BTC-USD"
).upper()

start_date = st.sidebar.date_input(
    "Start Date", 
    value=pd.to_datetime("2020-01-01")
)

end_date = st.sidebar.date_input(
    "End Date", 
    value=pd.to_datetime("2024-01-01")
)

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Linear Regression", "LSTM Neural Network", "Compare Both"]
)

forecast_days = st.sidebar.slider(
    "Forecast Days", 
    min_value=7, 
    max_value=60, 
    value=30
)

run_button = st.sidebar.button(" Run Forecast", type="primary")

# HELPER FUNCTIONS

@st.cache_data
def load_data(ticker, start, end):
    stock = yf.download(ticker, start=start, end=end, auto_adjust=True)
    stock.columns = stock.columns.droplevel(1)
    return stock

def run_linear_regression(df):
    df = df.copy()
    df['Days'] = np.arange(len(df))
    X = df[['Days']]
    y = df['Close']
    split = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    # Future forecast
    last_day = df['Days'].max()
    future_X = np.arange(last_day + 1, last_day + forecast_days + 1).reshape(-1, 1)
    future_pred = model.predict(future_X)
    return predictions, y_test.values, df.index[split:], future_pred

def run_lstm(df):
    if len(df) < 80:
        st.error(" LSTM needs at least 80 days of data. Please select a wider date range!")
        st.stop()
    close = df['Close'].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(close)
    SEQ = 60
    X, y = [], []
    for i in range(SEQ, len(scaled)):
        X.append(scaled[i-SEQ:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(SEQ, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=20, batch_size=32,
              validation_split=0.1, verbose=0)
    predictions = scaler.inverse_transform(model.predict(X_test))
    y_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    current = scaled[-60:].copy()
    future_pred = []
    for _ in range(forecast_days):
        seq = current[-60:].reshape(1, 60, 1)
        nxt = model.predict(seq, verbose=0)
        future_pred.append(nxt[0, 0])
        current = np.append(current, nxt)[1:].reshape(-1, 1)
    future_pred = scaler.inverse_transform(
        np.array(future_pred).reshape(-1, 1)
    )
    test_dates = df.index[len(df) - len(y_actual):]
    return predictions.flatten(), y_actual.flatten(), test_dates, future_pred.flatten()

# MAIN APP

if run_button:
    with st.spinner(f" Loading {ticker} data..."):
        try:
            df = load_data(ticker, start_date, end_date)
            if df.empty:
                st.error(" No data found. Check the ticker symbol!")
                st.stop()
        except Exception as e:
            st.error(f" Error: {e}")
            st.stop()

    # --- Stock Overview ---
    st.subheader(f" {ticker} Stock Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price",  f"${df['Close'].iloc[-1]:.2f}")
    col2.metric("Highest Price",  f"${df['High'].max():.2f}")
    col3.metric("Lowest Price",   f"${df['Low'].min():.2f}")
    col4.metric("Trading Days",   len(df))

    # --- Price Chart ---
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Close'],
        name='Closing Price', line=dict(color='royalblue', width=1.5)
    ))
    # Moving averages
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Close'].rolling(50).mean(),
        name='50-Day MA', line=dict(color='orange', width=1.5, dash='dot')
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Close'].rolling(200).mean(),
        name='200-Day MA', line=dict(color='red', width=1.5, dash='dot')
    ))
    fig.update_layout(
        title=f"{ticker} Historical Price",
        xaxis_title="Date", yaxis_title="Price (USD)",
        height=400, template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Run Models ---
    if model_choice in ["Linear Regression", "Compare Both"]:
        with st.spinner(" Running Linear Regression..."):
            lr_pred, lr_actual, lr_dates, lr_future = run_linear_regression(df)

    if model_choice in ["LSTM Neural Network", "Compare Both"]:
        with st.spinner(" Training LSTM (1-2 mins)..."):
            lstm_pred, lstm_actual, lstm_dates, lstm_future = run_lstm(df)

    # --- Prediction Chart ---
    st.subheader(" Model Predictions")
    fig2 = go.Figure()

    if model_choice in ["Linear Regression", "Compare Both"]:
        fig2.add_trace(go.Scatter(
            x=lr_dates, y=lr_actual,
            name='Actual Price', line=dict(color='royalblue', width=2)
        ))
        fig2.add_trace(go.Scatter(
            x=lr_dates, y=lr_pred,
            name='Linear Regression', line=dict(color='green', width=2, dash='dash')
        ))

    if model_choice in ["LSTM Neural Network", "Compare Both"]:
        if model_choice == "LSTM Neural Network":
            fig2.add_trace(go.Scatter(
                x=lstm_dates, y=lstm_actual,
                name='Actual Price', line=dict(color='royalblue', width=2)
            ))
        fig2.add_trace(go.Scatter(
            x=lstm_dates, y=lstm_pred,
            name='LSTM Prediction', line=dict(color='red', width=2, dash='dash')
        ))

    fig2.update_layout(
        title="Predicted vs Actual Price",
        xaxis_title="Date", yaxis_title="Price (USD)",
        height=400, template="plotly_dark"
    )
    st.plotly_chart(fig2, use_container_width=True)

    # --- Future Forecast ---
    st.subheader(f" {forecast_days}-Day Future Forecast")
    future_dates = pd.date_range(
        start=df.index[-1], periods=forecast_days + 1, freq='B'
    )[1:]

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=df.index[-60:], y=df['Close'].iloc[-60:],
        name='Recent Price', line=dict(color='royalblue', width=2)
    ))

    if model_choice in ["Linear Regression", "Compare Both"]:
        fig3.add_trace(go.Scatter(
            x=future_dates, y=lr_future,
            name='LR Forecast', line=dict(color='green', width=2, dash='dash')
        ))

    if model_choice in ["LSTM Neural Network", "Compare Both"]:
        fig3.add_trace(go.Scatter(
            x=future_dates, y=lstm_future,
            name='LSTM Forecast', line=dict(color='red', width=2, dash='dash')
        ))

    fig3.update_layout(
        title=f"Next {forecast_days} Days Forecast",
        xaxis_title="Date", yaxis_title="Price (USD)",
        height=400, template="plotly_dark"
    )
    st.plotly_chart(fig3, use_container_width=True)

    # --- Forecast Table ---
    if model_choice != "Compare Both":
        future_vals = lr_future if model_choice == "Linear Regression" else lstm_future
        forecast_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted Price': [f"${p:.2f}" for p in future_vals]
        })
        st.dataframe(forecast_df, use_container_width=True)

    st.success(" Forecast complete! Try different tickers in the sidebar.")

else:
    # Welcome screen
    st.info(" Configure settings in the sidebar and click **Run Forecast** to start!")
    st.markdown("""
    ###  What this app can do:
    -  Fetch **real-time stock data** for any ticker
    -  Visualize price history with **moving averages**
    -  Predict prices using **Linear Regression**
    -  Predict prices using **LSTM Neural Network**
    -  Forecast up to **60 days** into the future
    -  Works with **stocks, ETFs, and crypto** (BTC-USD, ETH-USD)
    """)