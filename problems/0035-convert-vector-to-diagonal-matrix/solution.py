import numpy as np

def make_diagonal(x):
    # Your code here
    arr = [[0 for _ in range(len(x))] for _ in range(len(x))]

    for i in range(len(x)):
        arr[i][i] = x[i]
    

    return arr