# Netflix Stock Price Forecasting (ARIMA)

Time series forecasting project that models and predicts Netflix (NFLX) stock prices using the ARIMA (AutoRegressive Integrated Moving Average) methodology, based on historical daily price data from 2018 to 2022.

## Problem Statement

The dataset contains Netflix's daily stock price data from 2018 to 2022. The goal of this project is to build an ARIMA model to:
- Model and understand the underlying stock price trend
- Predict historical stock prices for model validation
- Forecast stock prices for the next 30 days

## Dataset Description

| Column | Description |
|---|---|
| Date | Trading date |
| Open | Price when the market opened |
| High | Highest price of the day |
| Low | Lowest price of the day |
| Close | Final market closing price |
| Adj Close (Target) | Adjusted/corrected stock price — used as the forecasting target |
| Volume | Number of shares traded |

Only the `Date` and `Adj Close` columns are used for modeling; the remaining columns are dropped during preprocessing.

## Methodology

1. **Data Preprocessing**
   - Loaded raw NFLX price data and dropped unused columns (`Open`, `High`, `Low`, `Close`, `Volume`)
   - Converted `Date` to datetime format and set it as the time series index

2. **Exploratory Data Analysis**
   - Visualized the `Adj Close` price series over time
   - Observed a clear upward trend through mid-2021, peaking around December 2021, followed by a decline from January 2022 onward
   - No strong repeating seasonal pattern was detected

3. **Seasonal Decomposition**
   - Decomposed the series into trend, seasonality, and residual components using `statsmodels.seasonal_decompose`
   - Confirmed a non-stationary trend, weak seasonality, and random residual fluctuation typical of stock price data

4. **Stationarity Testing**
   - Applied the Augmented Dickey-Fuller (ADF) test on the raw series — data was found to be **non-stationary**
   - Applied first-order differencing to the series
   - Re-ran the ADF test on the differenced data, confirming the series became **stationary** (d = 1)

5. **Model Order Selection**
   - Used ACF and PACF plots on the differenced series to estimate candidate `p` and `q` values
   - Performed a grid search over `p` (1–7), `d` (1), and `q` (1–7) combinations
   - Split data into training (80%) and test (20%) sets
   - Fit an ARIMA model for each `(p, d, q)` combination and evaluated using RMSE (Root Mean Squared Error) on the test set
   - Ranked all combinations by RMSE to identify the best-performing order

## Results

The optimal ARIMA order identified through grid search evaluation was **ARIMA(7, 1, 6)**, selected based on the lowest RMSE across all tested `(p, d, q)` combinations.

## Tech Stack

- **Language:** Python
- **Data Handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Time Series & Statistics:** statsmodels (`seasonal_decompose`, `adfuller`, `ARIMA`, `plot_acf`, `plot_pacf`)
- **Model Evaluation:** scikit-learn (`mean_squared_error`)

## Project Structure

```
├── Netflix_Stock_Price_Forecasting.ipynb   # Main notebook: EDA, stationarity testing, ARIMA modeling
├── NFLX.csv                                 # Raw dataset (Netflix stock prices, 2018–2022)
└── README.md
```

## How to Run

1. Clone the repository
   ```bash
   git clone <repo-url>
   cd netflix-stock-price-forecasting
   ```
2. Install dependencies
   ```bash
   pip install numpy pandas matplotlib seaborn statsmodels scikit-learn
   ```
3. Place `NFLX.csv` in the project directory (update the file path in the notebook if needed)
4. Run the notebook
   ```bash
   jupyter notebook Netflix_Stock_Price_Forecasting.ipynb
   ```

## Key Insights

- Netflix stock exhibited a strong upward trend through 2021, peaking around December 2021, before declining into early 2022
- The raw price series is non-stationary; first-order differencing was required to achieve stationarity
- Seasonality in the data is weak, consistent with the general unpredictability of stock price movements
- ARIMA(7, 1, 6) produced the lowest RMSE among all tested parameter combinations on the hold-out test set

## Future Scope

- Generate and visualize the 30-day forward forecast using the selected ARIMA(7,1,6) model
- Compare ARIMA performance against SARIMA, Prophet, or LSTM-based models
- Incorporate exogenous variables (e.g., trading volume, market indices) via a SARIMAX approach
- Automate parameter selection using `auto_arima` (pmdarima) for faster tuning
