import math
import time
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm

# Optimised drop-in replacement for model.py (same API: SOM, getEuclideanDistance).


def getEuclideanDistance(single_point, array):
    # Kept for compatibility with eval.py.
    nrows, ncols, nfeatures = array.shape
    points = array.reshape((nrows * ncols, nfeatures))
    dist = np.sqrt(np.sum((points - single_point) ** 2, axis=1))
    return dist.reshape((nrows, ncols))


def _plot_som(som, dispRes, title, saveDir, fname):
    nrows, ncols = som.shape[0], som.shape[1]
    fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 15))
    fig.suptitle(title, fontsize=18)
    for k in range(nrows):
        for l in range(ncols):
            A = som[k, l, :].reshape((dispRes[0], dispRes[1]))
            ax[k, l].imshow(A, cmap="plasma")
            ax[k, l].set_yticks([])
            ax[k, l].set_xticks([])
    if saveDir is not None:
        fig.savefig(Path(saveDir) / fname)


def SOM(dispRes, trainingData, ndim=10, nepochs=10, eta0=0.1, etadecay=0.05, sgm0=20, sgmdecay=0.05, showMode=0, saveDir=None):
    nfeatures = trainingData.shape[1]
    ntrainingvectors = trainingData.shape[0]

    nrows = ndim
    ncols = ndim

    mu, sigma = 0, 0.1
    np.random.seed(int(time.time()))
    som = np.random.normal(mu, sigma, (nrows, ncols, nfeatures))

    if showMode >= 1:
        _plot_som(som, dispRes, "SOM features before training", saveDir, "before.png")

    # Preallocated scratch buffer: avoids allocating multi-MB temporaries per vector
    buf = np.empty_like(som)

    # Coordinate system
    x, y = np.meshgrid(range(ncols), range(nrows))

    for t in tqdm(range(1, nepochs + 1), desc="Epoch", unit="e", leave=False):
        eta = eta0 * math.exp(-t * etadecay)
        sgm = sgm0 * math.exp(-t * sgmdecay)
        width = math.ceil(sgm * 3)
        inv2s2 = 1.0 / (2 * sgm * sgm)

        for ntraining in tqdm(range(ntrainingvectors), desc="Vec", unit="v", leave=False):
            trainingVector = trainingData[ntraining, :]

            # BMU: squared distance gives the same argmin as the Euclidean distance
            np.subtract(som, trainingVector, out=buf)
            dist2 = np.einsum("ijk,ijk->ij", buf, buf)
            bmurow, bmucol = np.unravel_index(np.argmin(dist2), dist2.shape)

            # Neighbourhood boundary (same bounds as model.py)
            fromrow = max(0, bmurow - width)
            torow = min(bmurow + width, nrows)
            fromcol = max(0, bmucol - width)
            tocol = min(bmucol + width, ncols)

            # Gaussian only over the neighbourhood slice
            g = np.exp(-((x[fromrow:torow, fromcol:tocol] - bmucol) ** 2
                         + (y[fromrow:torow, fromcol:tocol] - bmurow) ** 2) * inv2s2)

            # In-place update via broadcasting (no repmat/dstack), using the scratch buffer
            nb = som[fromrow:torow, fromcol:tocol, :]
            d = buf[: nb.shape[0], : nb.shape[1], :]
            np.subtract(trainingVector, nb, out=d)
            d *= (eta * g)[:, :, None]
            nb += d

        if t == int(nepochs / 2) and showMode >= 1:
            _plot_som(som, dispRes, "SOM features halfway through training", saveDir, "half.png")

    if showMode >= 1:
        _plot_som(som, dispRes, "SOM features after training", saveDir, "after.png")
    return som
