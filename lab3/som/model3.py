import math
import time
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm

# Mini-batch SOM on GPU (falls back to CPU if CUDA is unavailable).
# Drop-in for model.py: same SOM(...) signature plus an optional batch_size,
# returns a numpy array of shape (ndim, ndim, nfeatures).
#
# Unlike the online SOM in model.py/model2.py, all vectors in a batch are matched
# against the same weights and the update is applied once per batch, so results
# are similar but not identical.


def getEuclideanDistance(single_point, array):
    # Kept for compatibility with eval.py (numpy, CPU).
    nrows, ncols, nfeatures = array.shape
    points = array.reshape((nrows * ncols, nfeatures))
    dist = np.sqrt(np.sum((points - single_point) ** 2, axis=1))
    return dist.reshape((nrows, ncols))


def _plot_som(som, dispRes, title, saveDir, fname):
    """Draw all neurons as ONE tiled image (a single axes instead of ndim*ndim) and close the figure."""
    nrows, ncols = som.shape[0], som.shape[1]
    h, w = dispRes[0], dispRes[1]
    tiles = som.reshape(nrows, ncols, h, w).astype(np.float64)
    # per-tile min-max normalisation, matching imshow's per-axes autoscale in the old plots
    lo = tiles.min(axis=(2, 3), keepdims=True)
    hi = tiles.max(axis=(2, 3), keepdims=True)
    tiles = (tiles - lo) / np.where(hi > lo, hi - lo, 1.0)
    tiles = np.pad(tiles, ((0, 0), (0, 0), (0, 1), (0, 1)), constant_values=np.nan)  # 1px gap
    img = tiles.transpose(0, 2, 1, 3).reshape(nrows * (h + 1), ncols * (w + 1))

    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(15, 15))
    fig.suptitle(title, fontsize=18)
    ax.imshow(np.ma.masked_invalid(img), cmap=cmap, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if saveDir is not None:
        fig.savefig(Path(saveDir) / fname)
    plt.close(fig)  # prevents the "more than 20 figures" leak


def SOM(dispRes, trainingData, ndim=10, nepochs=10, eta0=0.1, etadecay=0.05, sgm0=20, sgmdecay=0.05,
        showMode=0, saveDir=None, batch_size=512, shuffle=True, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float32

    nrows = ncols = ndim
    nneurons = nrows * ncols
    nfeatures = trainingData.shape[1]
    nvec = trainingData.shape[0]

    mu, sigma = 0, 0.1
    seed = int(time.time())
    torch.manual_seed(seed)
    W = torch.randn(nneurons, nfeatures, device=device, dtype=dtype) * sigma + mu  # (N, F)

    X = torch.as_tensor(np.asarray(trainingData), dtype=dtype, device=device)  # whole dataset on device

    def to_numpy():
        return W.detach().cpu().numpy().astype(np.float64).reshape(nrows, ncols, nfeatures)

    if showMode >= 1:
        _plot_som(to_numpy(), dispRes, "SOM features before training", saveDir, "before.png")

    # Neuron grid coordinates (N, 2) and squared grid distances between all neuron pairs (N, N)
    rr, cc = torch.meshgrid(torch.arange(nrows, device=device, dtype=dtype),
                            torch.arange(ncols, device=device, dtype=dtype), indexing="ij")
    coords = torch.stack([rr.reshape(-1), cc.reshape(-1)], dim=1)
    grid_d2 = torch.cdist(coords, coords).pow_(2)

    for t in tqdm(range(1, nepochs + 1), desc="Epoch", unit="e", leave=False):
        eta = eta0 * math.exp(-t * etadecay)
        sgm = sgm0 * math.exp(-t * sgmdecay)
        H_all = torch.exp(-grid_d2 / (2 * sgm * sgm))  # (N, N): neighbourhood of every possible BMU

        order = torch.randperm(nvec, device=device) if shuffle else torch.arange(nvec, device=device)

        for start in range(0, nvec, batch_size):
            xb = X[order[start:start + batch_size]]  # (B, F)

            # BMU for each vector in the batch (squared distance has the same argmin)
            # ||x-w||^2 = ||x||^2 - 2 x.w + ||w||^2; ||x||^2 is constant per row, so drop it (plain matmul, no cdist)
            bmu = (W.pow(2).sum(dim=1) - 2.0 * (xb @ W.T)).argmin(dim=1)  # (B,)

            # Neighbourhood weights of every neuron for each sample's BMU: (B, N)
            H = H_all[bmu]

            # Batch update: per neuron, move toward the H-weighted mean of the batch.
            # The step size 1 - exp(-eta * sum(h)) equals applying the online update
            # (1 - eta*h) once per sample, so it stays stable for any batch size.
            denom = H.sum(dim=0)  # (N,)
            target = (H.T @ xb) / denom.clamp_min(1e-12).unsqueeze(1)  # (N, F)
            alpha = (1.0 - torch.exp(-eta * denom)).unsqueeze(1)  # (N, 1)
            W += alpha * (target - W)

        if t == int(nepochs / 2) and showMode >= 1:
            _plot_som(to_numpy(), dispRes, "SOM features halfway through training", saveDir, "half.png")

    som = to_numpy()
    if showMode >= 1:
        _plot_som(som, dispRes, "SOM features after training", saveDir, "after.png")
    return som
