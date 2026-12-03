import numpy as np
from torchvision.datasets import MNIST


def load_data(root=".."):
    train = MNIST(root=root, train=True, download=True)
    test = MNIST(root=root, train=False, download=True)

    Xtr = train.data.numpy().reshape(len(train), 784).astype("float32")
    X_test = test.data.numpy().reshape(len(test), 784).astype("float32")
    Xtr /= 255
    X_test /= 255

    Ltr = train.targets.numpy()
    L_test = test.targets.numpy()
    return (Xtr, Ltr), (X_test, L_test)