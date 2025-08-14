import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Step 1 — Download data
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA']
data = yf.download(tickers, start='2018-01-01', end='2025-01-01', group_by='ticker', auto_adjust=True)

# Step 2 — Select 'Close' prices and clean data
prices = data.xs('Close', axis=1, level=1)
prices = prices.dropna()

# Step 3 — Compute daily returns
returns = prices.pct_change().dropna()
mu = returns.mean()           # mean daily returns
Sigma = returns.cov()         # covariance matrix

# Step 4 — Function to minimize portfolio variance
def minimize_variance(target_return, mean_returns, cov_matrix):
    n = len(mean_returns)
    init_guess = np.ones(n) / n  # equal weights
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},                  # sum of weights = 1
        {'type': 'eq', 'fun': lambda w: np.dot(w, mean_returns) - target_return}  # target return
    ]
    bounds = [(0, 1) for _ in range(n)]  # no shorting

    def portfolio_variance(w):
        return np.dot(w.T, np.dot(cov_matrix, w))

    result = minimize(portfolio_variance, init_guess, method='SLSQP',
                      bounds=bounds, constraints=constraints)
    return result.x

# Step 5 — Compute optimal weights for a single target return
target_return = mu.mean()
optimal_weights = minimize_variance(target_return, mu.values, Sigma.values)

print("Optimal Weights for target return {:.4f}:".format(target_return))
for ticker, w in zip(prices.columns, optimal_weights):
    print(f"{ticker}: {w:.4f}")

print("\nSum of weights:", optimal_weights.sum())
print("Expected portfolio return:", np.dot(optimal_weights, mu.values))
print("Portfolio variance:", np.dot(optimal_weights.T, np.dot(Sigma.values, optimal_weights)))

# Step 6 — Efficient Frontier
target_returns = np.linspace(mu.min(), mu.max(), 50)
frontier_volatility = []

for r in target_returns:
    w = minimize_variance(r, mu.values, Sigma.values)
    var = np.dot(w.T, np.dot(Sigma.values, w))
    frontier_volatility.append(np.sqrt(var))
# Step 7 — Plot efficient frontier
plt.figure(figsize=(10,6))
plt.plot(frontier_volatility, target_returns, 'r--', linewidth=2)
plt.xlabel('Portfolio Volatility (Std. Dev.)')
plt.ylabel('Expected Return')
plt.title('Efficient Frontier')
plt.grid(True)
plt.show()
# Step 8 — Maximum Sharpe Ratio Portfolio
def maximize_sharpe(mean_returns, cov_matrix, risk_free_rate=0.02/252):  
    """
    Find portfolio weights that maximize Sharpe ratio.
    risk_free_rate: daily risk-free rate (annual 2% divided by ~252 trading days)
    """
    n = len(mean_returns)
    init_guess = np.ones(n) / n  # equal weights

    # Sharpe ratio function (negative because we minimize in scipy)
    def neg_sharpe(w):
        ret = np.dot(w, mean_returns)
        vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
        return -(ret - risk_free_rate) / vol

    # constraints: weights sum to 1
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = [(0, 1) for _ in range(n)]

    result = minimize(neg_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x

# Compute Max Sharpe portfolio
max_sharpe_weights = maximize_sharpe(mu.values, Sigma.values)

# Portfolio stats
ret = np.dot(max_sharpe_weights, mu.values)
vol = np.sqrt(np.dot(max_sharpe_weights.T, np.dot(Sigma.values, max_sharpe_weights)))
sharpe = (ret - 0.02/252) / vol

print("\n📌 Maximum Sharpe Ratio Portfolio:")
for ticker, w in zip(prices.columns, max_sharpe_weights):
    print(f"{ticker}: {w:.4f}")
print("Expected Return:", ret)
print("Volatility:", vol)
print("Sharpe Ratio:", sharpe)
# Step 9 — Plot Efficient Frontier + Max Sharpe Portfolio
plt.figure(figsize=(10,6))
plt.plot(frontier_volatility, target_returns, 'r--', linewidth=2, label="Efficient Frontier")

# Mark the Max Sharpe Portfolio
plt.scatter(vol, ret, c='g', marker='*', s=200, label='Max Sharpe Portfolio')

plt.xlabel('Portfolio Volatility (Std. Dev.)')
plt.ylabel('Expected Return')
plt.title('Efficient Frontier with Max Sharpe Portfolio')
plt.legend()
plt.grid(True)
plt.show()
