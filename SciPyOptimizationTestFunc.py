def functionToMinimize(weights, meanReturns, covMatrix):
    portReturn = np.dot(weights, meanReturns)
    portVol = np.sqrt(np.dot(weights.T, np.dot(covMatrix, weights)))
    return -1 * (portReturn / portVol)

constraints = ({
    'type': 'eq',
    'fun': lambda weights: np.sum(weights) - 1
})

bounds = tuple((0, 1) for _ in range(len(stocks)))

initGuess = [1/len(stocks)] * len(stocks)

optResult = minimize(
    functionToMinimize,
    initGuess,
    args=(meanReturns, covMatrix),
    method='SLSQP',
    bounds=bounds,
    constraints=constraints
)
