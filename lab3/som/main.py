import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")

import os

import matplotlib.pyplot as plt
import numpy as np
import numpy.matlib
from eval3 import SOM_Test
from mnist import get_mnist_data
from model3 import SOM
from tqdm import tqdm


def test(n_dim, som, db, classes, title):
    ndim=n_dim
    nrows=ndim
    ncols=ndim
    grid_color=np.zeros((nrows,ncols))
    nclasses=np.max(classes)

    Confusion_Matrix=np.zeros((nclasses,nclasses))

    grid_color,Confusion_Matrix=SOM_Test (db[0], som, classes, grid_color, Confusion_Matrix, ndim)

    # print(title)
    # np.set_printoptions(linewidth=200, suppress=True)
    # print("Confusion matrix (rows = true class, cols = predicted):")
    # print(Confusion_Matrix.astype(int))

    accuracy = np.trace(Confusion_Matrix) / np.sum(Confusion_Matrix)
    # print(f"\nOverall accuracy: {accuracy:.2%}")

    # per_class = np.diag(Confusion_Matrix) / np.maximum(Confusion_Matrix.sum(axis=1), 1)
    # for c, acc in enumerate(per_class):
    #     print(f"  digit {c}: {acc:.2%}")

    return accuracy, grid_color, Confusion_Matrix

def plot_cm(cm, title="Confusion matrix"):
    n = cm.shape[0]
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_title(title)
    return fig

def plot_grid(grid, title="SOM node labels", annotate=True):
    # grid values: 0 = empty node, 1..N = class (digit + 1)
    n = int(grid.max())
    masked = np.ma.masked_equal(grid, 0)          # empty nodes shown as the background colour
    cmap = plt.get_cmap("tab10", n).copy()
    cmap.set_bad("lightgray")

    fig, ax = plt.subplots()
    im = ax.imshow(masked, cmap=cmap, vmin=0.5, vmax=n + 0.5)

    cbar = fig.colorbar(im, ax=ax, ticks=range(1, n + 1))
    cbar.ax.set_yticklabels([str(c) for c in range(n)])   # class c+1 -> digit c
    cbar.set_label("Digit")

    if annotate:
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if grid[i, j] > 0:
                    ax.text(j, i, str(int(grid[i, j]) - 1), ha="center", va="center", color="white", fontsize=8)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    return fig

def run_pipeline(nr_epochs, n_dim, lr, lr_decay, width0, width_decay, input_vector_database, classes, input_shape, show, test_db, test_classes, saveDir):
    os.makedirs(saveDir, exist_ok=True)

    som_trained=SOM (input_shape,input_vector_database[0], ndim=n_dim, nepochs=nr_epochs, eta0=lr, etadecay=lr_decay, sgm0=width0, sgmdecay=width_decay, showMode=show, saveDir=saveDir)
    # plt.show()


    t_acc, t_grid, t_cm = test(n_dim, som_trained, input_vector_database, classes, "Test on train set")
    e_acc, e_grid, e_cm = test(n_dim, som_trained, test_db, test_classes, "Test on test set")

    plot_grid(t_grid).savefig(Path(saveDir) / "train_grid.png")
    plot_cm(t_cm, title=f"Train CM | Acc = {t_acc}").savefig(Path(saveDir) / "train_cm.png")
    plot_grid(e_grid).savefig(Path(saveDir) / "test_grid.png")
    plot_cm(e_cm, title=f"Test CM | Acc = {e_acc}").savefig(Path(saveDir) / "test_cm.png")

    plt.close("all")


def grid_pipeline():
    n_samples = None
    nr_epochs = 100
    # n_dim = 20 # Variable to change

    lr = 0.01
    lr_decay = 0.05

    # width0 = 2
    width_decay = 0.05

    input_vector_database, _, classes = get_mnist_data(n_samples=n_samples)
    test_db, _, test_classes = get_mnist_data(train=False)
    input_shape = [28,28]
    show = 1

    for n_dim, width0 in tqdm([(20, 2), (40, 4), (80, 8)], desc="Grid Sizes"):
        saveDir = f"out/grid3/{n_dim}x{n_dim}"
        run_pipeline(
            nr_epochs,
            n_dim,
            lr,
            lr_decay,
            width0,
            width_decay,
            input_vector_database,
            classes,
            input_shape,
            show,
            test_db,
            test_classes,
            saveDir
        )

def lr_pipeline():
    n_samples = None
    nr_epochs = 100
    n_dim = 20

    # lr = 0.01
    lr_decay = 0.05

    width0 = 2
    width_decay = 0.05

    input_vector_database, _, classes = get_mnist_data(n_samples=n_samples)
    test_db, _, test_classes = get_mnist_data(train=False)
    input_shape = [28,28]
    show = 1

    for lr in tqdm([0.01, 0.005, 0.001], desc="Learning Rate"):
        saveDir = f"out/lr/{lr}"
        run_pipeline(
            nr_epochs,
            n_dim,
            lr,
            lr_decay,
            width0,
            width_decay,
            input_vector_database,
            classes,
            input_shape,
            show,
            test_db,
            test_classes,
            saveDir
        )

def width_pipeline():
    n_samples = None
    nr_epochs = 100
    n_dim = 20

    lr = 0.01
    lr_decay = 0.05

    width0 = 2
    # width_decay = 0.05

    input_vector_database, _, classes = get_mnist_data(n_samples=n_samples)
    test_db, _, test_classes = get_mnist_data(train=False)
    input_shape = [28,28]
    show = 1

    for width_decay in tqdm([0.05, 0.01, 0.005, 0.001], desc="Width Decay"):
        saveDir = f"out/width/{width_decay}"
        run_pipeline(
            nr_epochs,
            n_dim,
            lr,
            lr_decay,
            width0,
            width_decay,
            input_vector_database,
            classes,
            input_shape,
            show,
            test_db,
            test_classes,
            saveDir
        )

def main():

    grid_pipeline()
    lr_pipeline()
    width_pipeline()

if __name__ == "__main__":
    main()