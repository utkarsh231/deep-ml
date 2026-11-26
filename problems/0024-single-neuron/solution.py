import math

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Your code here
    probabilities = []
    for i in range(len(features)):

        z = 0.0

        for j in range(len(weights)):
            z += weights[j] * features[i][j]
        z += bias

        sigma = 1 / (1 + math.exp(-z))

        probabilities.append(sigma)

    mse = 0
    for i in range(len(labels)):
        mse += (probabilities[i] - labels[i])**2
    mse = mse/len(labels)

    probabilities = [round(p, 5) for p in probabilities]
    mse = round(mse, 5)

    return probabilities, mse