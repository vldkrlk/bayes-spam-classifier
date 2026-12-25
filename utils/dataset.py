import random

def train_test_split(x, y, test_size_ratio, seed=1):
    size = len(x)

    if size != len(y):
        raise ValueError("X and y must be the same length")
   
    indices = list(range(size))    
    random.Random(seed).shuffle(indices)

    test_size = int(size * test_size_ratio)
    train_size = size - test_size

    x_train = [x[i] for i in indices[:train_size]]
    y_train = [y[i] for i in indices[:train_size]]

    x_test = [x[i] for i in indices[train_size:]]
    y_test = [y[i] for i in indices[train_size:]]

    return x_train, x_test, y_train, y_test 
