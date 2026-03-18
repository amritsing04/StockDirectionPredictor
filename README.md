# StockDirectionPredictor
A machine learning pipeline predicting daily AAPL stock price direction using Random Forest with technical indicators (RSI, lags, moving averages). Achieves ~51% accuracy on 2010-2020 data.
This project implements a complete ML workflow to predict whether AAPL stock closes UP (1) or DOWN (0) the next trading day. Using 10+ years of daily OHLCV data (2010-2020) from Yahoo Finance, it engineers key technical indicators and trains a Random Forest classifier (100 trees) achieving ~51% test accuracy on a 40/60 train-test split.

🏗️ Feature Engineering
text
Core Features:
├── Daily Returns: Close.pct_change()
├── Target: (Return.shift(-1) > 0).astype(int)
├── Lagged Prices: Close.shift([1,2,3,5])
├── Moving Average: Close.rolling(5).mean()
└── RSI: 14-period (gain/loss ratio)
📊 Model Pipeline
text
1. Data: yf.download("AAPL", 2010-2020)
2. Preprocessing: StandardScaler on features
3. Split: 60% train / 40% test
4. Model: RandomForestClassifier(n_estimators=100)
5. Metrics: Classification report + Confusion Matrix
6. Viz: Actual vs Predicted time series
🔧 Tech Stack
text
Data: yfinance, pandas
ML: scikit-learn (scaling, RF, metrics)
Viz: matplotlib, seaborn
🎯 Results
Test Accuracy: ~51%

Visualizations: Scatter plots (Close vs OHLCV), confusion matrix, direction time series

Ready for HFT/Quant Research portfolio projects

Built for quantitative finance preparation - Jane Street, Citadel, Tower Research style coding interviews. Next: LSTM, walk-forward validation, multi-asset expansion.

Amritpal Singh | Quantitative Finance Aspirant | Nadalon,Hoshiarpur, Punjab | March 2026
