"""
Stock Price Prediction with Linear Regression
Predicts next day's closing price using historical data and technical indicators
"""

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

def fetch_stock_data(ticker, period='2y'):
    """
    Fetch historical stock data using yfinance
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL')
        period (str): Time period to fetch ('1y', '2y', '5y', etc.)
    
    Returns:
        pandas.DataFrame: Historical stock data
    """
    print(f"Fetching data for {ticker}...")
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    print(f"Retrieved {len(df)} days of data")
    return df

def create_features(df):
    """
    Create technical indicator features for the model
    
    Args:
        df (pandas.DataFrame): Stock data with OHLCV columns
    
    Returns:
        pandas.DataFrame: Data with added features
    """
    df = df.copy()
    
    # Moving Averages
    df['MA_5'] = df['Close'].rolling(window=5).mean()
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_20'] = df['Close'].rolling(window=20).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    
    # Exponential Moving Averages
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    
    # Price momentum
    df['Momentum_5'] = df['Close'] - df['Close'].shift(5)
    df['Momentum_10'] = df['Close'] - df['Close'].shift(10)
    
    # Volatility (standard deviation)
    df['Volatility_5'] = df['Close'].rolling(window=5).std()
    df['Volatility_10'] = df['Close'].rolling(window=10).std()
    
    # Volume features
    df['Volume_MA_5'] = df['Volume'].rolling(window=5).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA_5']
    
    # Price range
    df['Daily_Range'] = df['High'] - df['Low']
    df['Price_Change'] = df['Close'] - df['Open']
    
    # RSI (Relative Strength Index) - simplified version
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Target: Next day's closing price
    df['Target'] = df['Close'].shift(-1)
    
    # Drop rows with NaN values
    df = df.dropna()
    
    return df

def prepare_data(df):
    """
    Prepare features and target for model training
    
    Args:
        df (pandas.DataFrame): DataFrame with features
    
    Returns:
        tuple: X_train, X_test, y_train, y_test, feature_names
    """
    # Select feature columns
    feature_columns = ['Close', 'Volume', 'MA_5', 'MA_10', 'MA_20', 'MA_50',
                      'EMA_12', 'EMA_26', 'Momentum_5', 'Momentum_10',
                      'Volatility_5', 'Volatility_10', 'Volume_Ratio',
                      'Daily_Range', 'Price_Change', 'RSI']
    
    X = df[feature_columns]
    y = df['Target']
    
    # Split data (80% train, 20% test) - use temporal split
    split_index = int(len(df) * 0.8)
    X_train = X[:split_index]
    X_test = X[split_index:]
    y_train = y[:split_index]
    y_test = y[split_index:]
    
    return X_train, X_test, y_train, y_test, feature_columns

def train_model(X_train, y_train):
    """
    Train linear regression model
    
    Args:
        X_train: Training features
        y_train: Training target
    
    Returns:
        LinearRegression: Trained model
    """
    print("\nTraining Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Model training complete!")
    return model

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """
    Evaluate model performance
    
    Args:
        model: Trained model
        X_train, X_test: Features
        y_train, y_test: Targets
    """
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    
    # Metrics
    print("\n" + "="*50)
    print("MODEL PERFORMANCE")
    print("="*50)
    
    print("\nTraining Set:")
    print(f"  R² Score: {r2_score(y_train, train_pred):.4f}")
    print(f"  RMSE: ${np.sqrt(mean_squared_error(y_train, train_pred)):.2f}")
    print(f"  MAE: ${mean_absolute_error(y_train, train_pred):.2f}")
    
    print("\nTest Set:")
    print(f"  R² Score: {r2_score(y_test, test_pred):.4f}")
    print(f"  RMSE: ${np.sqrt(mean_squared_error(y_test, test_pred)):.2f}")
    print(f"  MAE: ${mean_absolute_error(y_test, test_pred):.2f}")
    print("="*50)
    
    return test_pred

def plot_predictions(y_test, predictions, ticker):
    """
    Plot actual vs predicted prices
    
    Args:
        y_test: Actual prices
        predictions: Predicted prices
        ticker (str): Stock ticker symbol
    """
    plt.figure(figsize=(14, 7))
    
    # Plot actual vs predicted
    plt.subplot(2, 1, 1)
    plt.plot(y_test.index, y_test.values, label='Actual Price', color='blue', linewidth=2)
    plt.plot(y_test.index, predictions, label='Predicted Price', color='red', linewidth=2, alpha=0.7)
    plt.title(f'{ticker} Stock Price: Actual vs Predicted', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot prediction errors
    plt.subplot(2, 1, 2)
    errors = y_test.values - predictions
    plt.plot(y_test.index, errors, label='Prediction Error', color='green', linewidth=1.5)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
    plt.title('Prediction Errors', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Error ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('stock_prediction_results.png', dpi=300, bbox_inches='tight')
    print("\n📊 Plot saved as 'stock_prediction_results.png'")
    plt.close()

def predict_next_day(model, df, feature_columns, ticker):
    """
    Predict the next day's closing price
    
    Args:
        model: Trained model
        df: DataFrame with features
        feature_columns: List of feature column names
        ticker (str): Stock ticker symbol
    """
    # Get the most recent data point
    latest_data = df[feature_columns].iloc[-1:]
    
    # Make prediction
    next_day_prediction = model.predict(latest_data)[0]
    
    current_price = df['Close'].iloc[-1]
    predicted_change = next_day_prediction - current_price
    percent_change = (predicted_change / current_price) * 100
    
    print("\n" + "="*50)
    print("NEXT DAY PREDICTION")
    print("="*50)
    print(f"Stock: {ticker}")
    print(f"Current Close Price: ${current_price:.2f}")
    print(f"Predicted Next Close: ${next_day_prediction:.2f}")
    print(f"Expected Change: ${predicted_change:+.2f} ({percent_change:+.2f}%)")
    print("="*50)
    
    return next_day_prediction

def show_feature_importance(model, feature_columns):
    """
    Display feature importance (coefficients)
    
    Args:
        model: Trained model
        feature_columns: List of feature names
    """
    # Get coefficients
    coef_df = pd.DataFrame({
        'Feature': feature_columns,
        'Coefficient': model.coef_
    })
    coef_df['Abs_Coefficient'] = abs(coef_df['Coefficient'])
    coef_df = coef_df.sort_values('Abs_Coefficient', ascending=False)
    
    print("\n" + "="*50)
    print("TOP 10 MOST IMPORTANT FEATURES")
    print("="*50)
    for idx, row in coef_df.head(10).iterrows():
        print(f"{row['Feature']:20s}: {row['Coefficient']:+.6f}")
    print("="*50)

def main():
    """
    Main function to run the stock price prediction pipeline
    """
    # Configuration
    TICKER = 'AAPL'  # Change this to any stock ticker
    PERIOD = '2y'    # Historical data period
    
    print("="*50)
    print("STOCK PRICE PREDICTION WITH LINEAR REGRESSION")
    print("="*50)
    
    # 1. Fetch data
    df = fetch_stock_data(TICKER, PERIOD)
    
    # 2. Create features
    print("\nCreating features...")
    df = create_features(df)
    print(f"Created {len(df.columns) - 1} features")
    
    # 3. Prepare data
    X_train, X_test, y_train, y_test, feature_columns = prepare_data(df)
    print(f"\nData split: {len(X_train)} training samples, {len(X_test)} test samples")
    
    # 4. Train model
    model = train_model(X_train, y_train)
    
    # 5. Evaluate model
    predictions = evaluate_model(model, X_train, X_test, y_train, y_test)
    
    # 6. Show feature importance
    show_feature_importance(model, feature_columns)
    
    # 7. Plot results
    plot_predictions(y_test, predictions, TICKER)
    
    # 8. Predict next day
    predict_next_day(model, df, feature_columns, TICKER)
    
    print("\n✅ Analysis complete!")

if __name__ == "__main__":
    main()