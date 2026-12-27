# Volatility Forecasting: Rolling Average vs GARCH vs Neural Network

## Question
Which method best predicts the S&P 500's volatility over the next 5 trading days?

## Data
Daily S&P 500 index prices (^GSPC) from January 2008 to December 2024, downloaded with `yfinance`.

## Method
1. Converted prices to daily log returns.
2. **Target:** realised volatility over the next 5 trading days, annualised.
3. **Three forecasting methods:**
   - **Rolling average:** the volatility of the last 21 trading days.
   - **GARCH(1,1):** refitted every test week on the previous 1,000 days only.
   - **Neural network:** a small network (two hidden layers of 16 and 8 units) that uses the past 5, 21 and 63-day volatilities as inputs, trained on data before 2018.
4. **Test:** 351 non-overlapping weeks from 2018 to 2024. Each forecast uses only information available at the time.
5. **Error measures:** RMSE (penalises large misses) and MAE (typical miss), in annualised volatility points. Lower is better.

## Plot
<img width="1005" height="428" alt="Unknown-2" src="https://github.com/user-attachments/assets/ef88df6d-7d84-4876-bf89-113d532d023c" />

(Forecasts against actual weekly volatility, 2018-2024.)

## Results

All 351 test weeks:

| Model | RMSE | MAE |
|---|---|---|
| Rolling average | 10.36 | 6.40 |
| GARCH | 8.64 | 5.81 |
| Neural network | 9.26 | 5.50 |

Excluding the Feb-Jun 2020 crash:

| Model | RMSE | MAE |
|---|---|---|
| Rolling average | 7.12 | 5.37 |
| GARCH | 6.71 | 5.14 |
| Neural network | 6.63 | 4.67 |

Neural network across 5 random seeds: RMSE 8.95-9.40 and MAE 5.44-5.54 (average of the 5: RMSE 9.05, MAE 5.41).

## Conclusion
- The **neural network** is the most accurate in typical weeks (lowest MAE). This held for every random seed.
- **GARCH** is best when volatility jumps suddenly (lowest RMSE on all weeks), mostly because of its response to March 2020. Without the crash, GARCH and the neural network are roughly tied on RMSE.
- The **rolling average** is the least accurate on every measure because it reacts slowly to changes in volatility.

## Limitations
- One index (S&P 500) and one test period (2018-2024).
- One neural network design and a single train/test split.
- Weekly realised volatility from only 5 returns is a noisy target.
- Results should be read as a comparison of these methods in this setting, not as a general ranking.

## How to run
Open the notebook in Google Colab and run all cells from top to bottom. The GARCH step takes about 30 seconds.

## Tools
Python, pandas, NumPy, yfinance, arch, scikit-learn, matplotlib.
