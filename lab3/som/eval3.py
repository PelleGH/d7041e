import numpy as np
import torch

# GPU drop-in replacement for eval.py / eval2.py (same SOM_Test signature).
# Uses CUDA if available, otherwise falls back to CPU.
# float32 by default (fast on consumer GPUs); pass dtype=torch.float64 to match the numpy versions exactly
# (a few near-tie samples may otherwise pick a different BMU).


def _bmu_indices(X, W, chunk=8192):
    """Flat index of the best matching neuron for every row of X (both torch tensors)."""
    w2 = (W * W).sum(dim=1)
    out = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
    for s in range(0, X.shape[0], chunk):
        # argmin ||x-w||^2 = argmin (||w||^2 - 2 x.w)
        out[s:s + chunk] = torch.argmin(w2 - 2.0 * (X[s:s + chunk] @ W.T), dim=1)
    return out


def SOM_Test(trainingData, som_, classes, grid_, ConfusionMatrix, ndim=60, device=None, dtype=torch.float32):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    classes_np = np.asarray(classes)
    nclasses = int(np.max(classes_np))

    X = torch.as_tensor(np.asarray(trainingData), dtype=dtype, device=device)
    W = torch.as_tensor(np.asarray(som_), dtype=dtype, device=device).reshape(-1, X.shape[1])
    cls = torch.as_tensor(classes_np, dtype=torch.long, device=device)

    bmu = _bmu_indices(X, W)  # (n,)

    # Per-neuron class histogram, built on the GPU with a single scatter-add
    ncls = nclasses + 1
    som_cl = torch.zeros(ndim * ndim * ncls, dtype=dtype, device=device)
    som_cl.index_add_(0, bmu * ncls + cls, torch.ones_like(bmu, dtype=dtype))
    som_cl = som_cl.reshape(ndim * ndim, ncls)

    # Majority class of each neuron
    grid_[:ndim, :ndim] = som_cl.argmax(dim=1).reshape(ndim, ndim).cpu().numpy()

    # Predicted class per sample = majority class of its BMU
    predicted = som_cl[bmu].argmax(dim=1)

    # Confusion matrix built on the GPU. torch.remainder wraps -1 like numpy's negative indexing,
    # so the original class-1 / predicted-1 indexing behaviour is preserved.
    n = ConfusionMatrix.shape[0]
    idx = torch.remainder(cls - 1, n) * n + torch.remainder(predicted - 1, n)
    cm = torch.bincount(idx, minlength=n * n).reshape(n, n)
    ConfusionMatrix += cm.cpu().numpy()

    return grid_, ConfusionMatrix
