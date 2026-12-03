import numpy as np

# Vectorised drop-in replacement for eval.py (same SOM_Test signature and results).


def _bmu_indices(trainingData, som_, chunk=2048):
    """Flat index of the best matching neuron for every training vector."""
    nrows, ncols, nfeatures = som_.shape
    W = som_.reshape(nrows * ncols, nfeatures)
    w2 = np.einsum("ij,ij->i", W, W)
    bmu = np.empty(trainingData.shape[0], dtype=np.intp)
    for s in range(0, trainingData.shape[0], chunk):
        X = trainingData[s:s + chunk]
        # argmin ||x-w||^2 = argmin (||w||^2 - 2 x.w)  (||x||^2 is constant per row)
        bmu[s:s + chunk] = np.argmin(w2 - 2.0 * (X @ W.T), axis=1)
    return bmu


def SOM_Test(trainingData, som_, classes, grid_, ConfusionMatrix, ndim=60):
    nclasses = np.max(classes)
    classes = np.asarray(classes)

    # BMU of every sample, computed once (the original computed it twice, per sample)
    bmu = _bmu_indices(trainingData, som_)
    bmurow, bmucol = np.unravel_index(bmu, (ndim, ndim))

    # Per-neuron class histogram
    som_cl = np.zeros((ndim, ndim, nclasses + 1))
    np.add.at(som_cl, (bmurow, bmucol, classes), 1)

    # Majority class of each neuron
    grid_[:ndim, :ndim] = np.argmax(som_cl, axis=2)

    # Confusion matrix (keeps the original class-1 / predicted-1 indexing)
    predicted = np.argmax(som_cl[bmurow, bmucol, :], axis=1)
    np.add.at(ConfusionMatrix, (classes - 1, predicted - 1), 1)

    return grid_, ConfusionMatrix
