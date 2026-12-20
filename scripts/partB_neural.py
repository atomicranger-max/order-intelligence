"""Part B Stage 3: neural-network challenger for the cancellation task.
Run: PYTHONPATH=. python scripts/partB_neural.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
import torch 
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import src.features  # noqa: F401  (needed so the saved pipeline can be unpickled)
from src.reporting import md_table

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs("reports", exist_ok=True)
FN_COST, FP_COST = 120.0, 15.0

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_all, y_te = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()

# same fitted preprocessing as Stage 2 (everything except the last step), converted to dense arrays
stage2 = joblib.load("models/cancel_pipeline.joblib")
prep = stage2[:-1]
X_all = np.asarray(prep.transform(train), dtype=np.float32)
X_te = np.asarray(prep.transform(test), dtype=np.float32)
d_in = X_all.shape[1]
print("Preprocessed feature count:", d_in)

# 20% stratified validation split of the training set
X_tr, X_va, y_tr, y_va = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
print(f"NN train {len(y_tr)} ({int(y_tr.sum())} positives) | validation {len(y_va)} ({int(y_va.sum())} positives)")


class CancelMLP(nn.Module):
    """input -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1)."""

    def __init__(self, n_in: int):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)                       # no batch norm, no ReLU after the output layer
        for layer in (self.fc1, self.fc2, self.out):      # He (Kaiming) initialisation
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))             # batch norm BEFORE the activation
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                     # raw logit


model = CancelMLP(d_in)

# parameter count two ways
formula = (d_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32   # linear layers + BN scale/shift
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"Parameter count: formula = {formula}, sum(p.numel()) = {counted} (equal)")

pos_weight = torch.tensor(float((y_tr == 0).sum() / (y_tr == 1).sum()))
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)   # sigmoid + BCE, positive class up-weighted
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

g = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=256, shuffle=True, generator=g, drop_last=True)  # drop_last avoids a 1-row BN batch


def logits_of(m, X):
    m.eval()
    with torch.no_grad():                                  # evaluation without gradient tracking
        return m(torch.from_numpy(X)).numpy()


MAX_EPOCHS, PATIENCE = 60, 8
best_ap, best_epoch, best_state, bad, stopped_at = -1.0, 0, None, 0, None
rows = []
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    lr_used = optimizer.param_groups[0]["lr"]
    total, n = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()            # 1. zero the gradients
        logits = model(xb)               # 2. forward pass
        loss = criterion(logits, yb)     # 3. loss
        loss.backward()                  # 4. backward pass
        optimizer.step()                 # 5. optimiser step
        total += loss.item() * len(xb)
        n += len(xb)
    val_ap = float(average_precision_score(y_va, logits_of(model, X_va)))
    scheduler.step(val_ap)
    rows.append([epoch, total / n, val_ap, f"{lr_used:.2e}"])
    if val_ap > best_ap + 1e-6:
        best_ap, best_epoch, bad = val_ap, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            stopped_at = epoch
            break
epoch_tbl = pd.DataFrame(rows, columns=["epoch", "train loss", "validation PR-AUC", "learning rate"])
print(f"Best validation PR-AUC {best_ap:.4f} at epoch {best_epoch}; "
      + (f"early stopping triggered at epoch {stopped_at}" if stopped_at else f"ran the full {MAX_EPOCHS} epochs"))

# save best weights, reload into a fresh model, compare logits
model.load_state_dict(best_state)
torch.save(model.state_dict(), "models/cancel_mlp.pt")
fresh = CancelMLP(d_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
diff = float(np.abs(logits_of(model, X_va) - logits_of(fresh, X_va)).max())
assert diff < 1e-6
print(f"Checkpoint reload assertion passed (max |logit difference| = {diff:.2e})")


def cost_per_1000(y, pred):
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000


sigmoid = lambda z: 1 / (1 + np.exp(-z))
p_va = sigmoid(logits_of(model, X_va))
grid = np.round(np.arange(5, 96) / 100, 2)
costs = [cost_per_1000(y_va, (p_va >= t).astype(int)) for t in grid]
thr_nn = float(grid[int(np.argmin(costs))])               # lowest cost on VALIDATION predictions; ties -> lower threshold

# test comparison
p_nn = sigmoid(logits_of(model, X_te))
thr_tree = float(json.load(open("models/cancel_threshold.json"))["threshold"])
p_tree = stage2.predict_proba(test)[:, 1]


def row(name, p, t):
    pred = (p >= t).astype(int)
    return [name, t, average_precision_score(y_te, p), recall_score(y_te, pred, zero_division=0),
            precision_score(y_te, pred, zero_division=0), cost_per_1000(y_te, pred), int(pred.sum())]


cmp_tbl = pd.DataFrame([row("Stage 2 best model (XGBoost pipeline)", p_tree, thr_tree), row("PyTorch MLP", p_nn, thr_nn)],
                       columns=["model", "threshold", "test PR-AUC", "recall", "precision", "cost INR/1000 orders", "orders flagged"])
print(cmp_tbl.to_string(index=False))

R = ["# Part B Stage 3 - Neural-network challenger", "",
     "## 1. Architecture and parameter count", "",
     f"`CancelMLP(nn.Module)`: input ({d_in} preprocessed features) -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> "
     "Linear(1). Batch normalisation comes before the activation on both hidden layers; the output layer has neither. All linear layers use "
     "He (Kaiming normal) initialisation. The input is the Stage 2 fitted preprocessing (dense arrays).", "",
     f"Parameters by formula: ({d_in}x64+64) + (64x32+32) + (32x1+1) + BN (2x64 + 2x32) = **{formula}**; "
     f"`sum(p.numel())` = **{counted}**; equal (asserted).", "",
     "## 2. Training setup", "",
     "Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy) with `pos_weight` = negatives / positives of the NN training part "
     f"({float(pos_weight):.2f}). Optimiser: Adam (lr 1e-3, weight decay 1e-5). Scheduler: ReduceLROnPlateau on validation PR-AUC "
     "(factor 0.5, patience 3). Mini-batches of 256, shuffled. Each batch: zero gradients, forward, loss, backward, optimiser step; "
     "evaluation under `torch.no_grad()`. A stratified 20% of the training set (seed 42) is the validation set. Early stopping on validation "
     f"PR-AUC with patience {PATIENCE}, cap {MAX_EPOCHS} epochs. Note: the preprocessing statistics (imputation values, scaling) were fitted on the "
     "whole training set in Stage 2 (no labels involved), so the validation rows contributed to those statistics.", "",
     "## 3. Epoch log", "", md_table(epoch_tbl), "",
     f"Best validation PR-AUC {best_ap:.4f} at epoch {best_epoch}. "
     + (f"Early stopping triggered at epoch {stopped_at}." if stopped_at else f"Training ran the full {MAX_EPOCHS} epochs."), "",
     f"Checkpoint: `models/cancel_mlp.pt` saved with `torch.save(model.state_dict(), ...)`, reloaded into a freshly constructed model; "
     f"maximum absolute logit difference on the validation set = {diff:.2e} (< 1e-6, asserted).", "",
     "## 4. Test-set comparison", "",
     f"Both models are scored on the same test set. The Stage 2 model uses its saved threshold ({thr_tree:.2f}, chosen by cost on training "
     f"out-of-fold predictions). The MLP threshold ({thr_nn:.2f}) was chosen by the same cost rule on the validation predictions "
     "(never on the test set); with only about 125 validation positives that threshold is noisy.", "",
     md_table(cmp_tbl), "",
     "## 5. Recommendation (at most 150 words; write in your own words)", "",
     "(Which model should be served and why: accuracy, interpretability, operating cost. Use the table above.)", ""]
with open("reports/partB_neural_challenger.md", "w") as f:
    f.write("\n".join(R))
print("Wrote reports/partB_neural_challenger.md")