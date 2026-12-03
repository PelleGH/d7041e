import numpy as np
from torchvision.datasets import MNIST


def get_mnist_data(root="..", train=True, n_samples=None, seed=0):
    data = MNIST(root=root, train=train, download=True)

    X = data.data.numpy().reshape(len(data), -1).astype(np.float64) / 255.0
    y = data.targets.numpy()

    if n_samples is not None:
        idx = np.random.RandomState(seed).permutation(len(X))[:n_samples]
        X, y = X[idx], y[idx]
    else:
        idx = np.arange(len(X))

    input_database = {0: X}
    labels = [f"img_{i}" for i in idx]

    # digit 0-9 as indices 1-10
    classes = (y + 1).tolist()                    

    return input_database, labels, classes

# get_mnist_data()