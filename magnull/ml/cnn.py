"""Small CNN on spectrogram patches (P8). Optional: needs the [cnn] extra (torch).

    pip install -e ".[cnn]"

Input: the 32 x 64 patch from ml.features (dB above the noise floor, clipped to
-10..40 dB), scaled by 1/20. Network: three conv blocks (16, 32, 64 channels,
3x3, batch-norm, ReLU, 2x2 max-pool on the first two), global average pooling,
one linear layer -> class logits. About 25 k parameters: small on purpose, the
patches are tiny and the dataset is a few thousand bursts per class.

Training: Adam (lr 1e-3, weight decay 1e-4), batch 128, at most 20 epochs, early
stopping on the loss of a held-out VALIDATION set of sessions (patience 3). The
same validation sessions fit the temperature (calibration) afterwards. CPU only;
fixed seeds so a run is repeatable on one machine.
"""

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:                                    # core install: no torch
    torch = None
    nn = None

PATCH_SCALE = 1 / 20.0


def available() -> bool:
    return torch is not None


def _require():
    if torch is None:
        raise ImportError('the CNN needs torch: pip install -e ".[cnn]"')


def build_net(n_classes: int):
    _require()
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, n_classes))


def _tensor(patches: np.ndarray):
    # A non-finite patch value would turn every loss into NaN; treat it as noise level (0 dB).
    x = np.nan_to_num(np.asarray(patches, dtype=np.float32), nan=0.0, posinf=40.0, neginf=-10.0)
    return torch.from_numpy(x[:, None] * PATCH_SCALE)


class PatchCNN:
    """fit / predict_logits wrapper with early stopping on validation sessions."""

    def __init__(self, n_classes: int, seed: int = 0, max_epochs: int = 20, patience: int = 3,
                 batch: int = 128, lr: float = 1e-3):
        _require()
        self.n_classes, self.seed, self.max_epochs = n_classes, seed, max_epochs
        self.patience, self.batch, self.lr = patience, batch, lr
        self.epochs_run = 0

    def fit(self, patches, y, val_patches, val_y) -> "PatchCNN":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = build_net(self.n_classes)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        xt, yt = _tensor(patches), torch.from_numpy(np.asarray(y, dtype=np.int64))
        xv, yv = _tensor(val_patches), torch.from_numpy(np.asarray(val_y, dtype=np.int64))
        best, waited = np.inf, 0
        best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
        for epoch in range(self.max_epochs):
            self.net.train()
            order = rng.permutation(len(yt))
            for i in range(0, len(order), self.batch):
                idx = torch.from_numpy(order[i:i + self.batch])
                opt.zero_grad()
                loss_fn(self.net(xt[idx]), yt[idx]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(loss_fn(self.net(xv), yv))
            self.epochs_run = epoch + 1
            if not np.isfinite(v):
                raise FloatingPointError(f"validation loss is {v} at epoch {epoch + 1}")
            if v < best - 1e-4:
                best, waited = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.val_loss = best
        return self

    def predict_logits(self, patches) -> np.ndarray:
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(patches), 1024):
                out.append(self.net(_tensor(patches[i:i + 1024])).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.n_classes))
