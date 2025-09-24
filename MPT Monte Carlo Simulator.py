import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

def dataReformat(t):
    data = yf.download(t, start="2024-09-11", end="2025-09-11")
    print(data.head(5))
    data.columns = ["Close", "High", "Low", "Open", "Volume"]
    return data["Close"].pct_change(1)

stocks = ["COST", "AAPL", "MSFT", "TSLA"]
stockData = pd.concat(map(dataReformat, stocks), axis=1)
stockData.columns = stocks
stockData = stockData[1:]

#Generating Returns
meanReturns = stockData.mean() * 255
covMatrix = stockData.cov() * 255

#containers
returns = []
volatility = []
sharpeRatio = []
weightsList = []

#Loop
for i in range(6900):
    #generating weights
    weightsSim = np.random.rand(4)
    weightsSim = weightsSim / np.sum(weightsSim)
    weightsList.append(weightsSim)

    #generating portfolio return
    portReturn = np.dot(weightsSim, meanReturns)
    returns.append(portReturn)

    #generating volatility
    annualStd = np.sqrt(np.dot(weightsSim.T, np.dot(covMatrix, weightsSim)))
    volatility.append(annualStd)

    #sharpeRatio
    sharpeRatio.append(portReturn / annualStd)

#convert to arrays
returns = np.array(returns)
volatility = np.array(volatility)
sharpeRatio = np.array(sharpeRatio)
weightsList = np.array(weightsList)

# find max Sharpe ratio
maxIdx = sharpeRatio.argmax()
print("Max Sharpe Ratio:", sharpeRatio[maxIdx])
print("Corresponding Weights: ", weightsList[maxIdx])

plt.scatter(volatility, returns)
plt.show()

