# Stock Price Prediction with Linear Regression

A Python project that uses machine learning to predict stock prices using historical data and technical indicators.

## Features

- Fetches real-time stock data using yfinance
- Creates 16 technical features including:
  - Moving averages (5, 10, 20, 50-day)
  - Exponential moving averages (12, 26-day)
  - Price momentum indicators
  - Volatility measures
  - Volume analysis
  - RSI (Relative Strength Index)
- Trains a Linear Regression model
- Predicts next day's closing price
- Evaluates model performance with multiple metrics
- Visualizes actual vs predicted prices

## Setup Instructions

### 1. Install Python
Make sure you have Python 3.8 or higher installed on your computer.

### 2. Create a Virtual Environment (Recommended)
Open VS Code terminal and run:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Script
```bash
python stock_price_predictor.py
```

## Customization

You can modify the stock ticker and time period in the `main()` function:

```python
TICKER = 'AAPL'  # Change to any stock (e.g., 'TSLA', 'GOOGL', 'MSFT')
PERIOD = '2y'    # Change period ('1y', '2y', '5y', 'max')
```

## Output

The script will:
1. Display training and test set performance metrics (R², RMSE, MAE)
2. Show the top 10 most important features
3. Generate a visualization saved as `stock_prediction_results.png`
4. Predict the next day's closing price with expected change

## Understanding the Results

- **R² Score**: Measures how well the model fits the data (closer to 1 is better)
- **RMSE**: Root Mean Squared Error - average prediction error in dollars
- **MAE**: Mean Absolute Error - average absolute prediction error in dollars

## Example Output

```
MODEL PERFORMANCE
==================================================

Training Set:
  R² Score: 0.9987
  RMSE: $2.45
  MAE: $1.89

Test Set:
  R² Score: 0.9923
  RMSE: $3.12
  MAE: $2.34
==================================================

NEXT DAY PREDICTION
==================================================
Stock: AAPL
Current Close Price: $225.50
Predicted Next Close: $226.75
Expected Change: +$1.25 (+0.55%)
==================================================
```

## Limitations

- Linear regression assumes linear relationships
- Stock markets are influenced by many unpredictable factors
- Past performance doesn't guarantee future results
- This is for educational purposes only - not financial advice!

## Next Steps to Improve

1. Try different models (Random Forest, XGBoost, LSTM)
2. Add more features (sentiment analysis, macroeconomic indicators)
3. Implement cross-validation
4. Add feature scaling/normalization
5. Experiment with different time windows
6. Backtest the strategy

## Resources

- [yfinance Documentation](https://pypi.org/project/yfinance/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Technical Analysis Indicators](https://www.investopedia.com/terms/t/technicalindicator.asp)

## License

This project is for educational purposes only.
