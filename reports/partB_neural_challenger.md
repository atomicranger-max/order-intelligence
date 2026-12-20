# Part B Stage 3 - Neural-network challenger

## 1. Architecture and parameter count

`CancelMLP(nn.Module)`: input (36 preprocessed features) -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). Batch normalisation comes before the activation on both hidden layers; the output layer has neither. All linear layers use He (Kaiming normal) initialisation. The input is the Stage 2 fitted preprocessing (dense arrays).

Parameters by formula: (36x64+64) + (64x32+32) + (32x1+1) + BN (2x64 + 2x32) = **4673**; `sum(p.numel())` = **4673**; equal (asserted).

## 2. Training setup

Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy) with `pos_weight` = negatives / positives of the NN training part (14.28). Optimiser: Adam (lr 1e-3, weight decay 1e-5). Scheduler: ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3). Mini-batches of 256, shuffled. Each batch: zero gradients, forward, loss, backward, optimiser step; evaluation under `torch.no_grad()`. A stratified 20% of the training set (seed 42) is the validation set. Early stopping on validation PR-AUC with patience 8, cap 60 epochs. Note: the preprocessing statistics (imputation values, scaling) were fitted on the whole training set in Stage 2 (no labels involved), so the validation rows contributed to those statistics.

## 3. Epoch log

| epoch | train loss | validation PR-AUC | learning rate |
|---|---|---|---|
| 1 | 1.3032 | 0.1769 | 1.00e-03 |
| 2 | 1.1705 | 0.2162 | 1.00e-03 |
| 3 | 1.1167 | 0.2350 | 1.00e-03 |
| 4 | 1.0851 | 0.2517 | 1.00e-03 |
| 5 | 1.0494 | 0.2567 | 1.00e-03 |
| 6 | 1.0212 | 0.2668 | 1.00e-03 |
| 7 | 1.0016 | 0.2667 | 1.00e-03 |
| 8 | 0.9817 | 0.2666 | 1.00e-03 |
| 9 | 0.9627 | 0.2632 | 1.00e-03 |
| 10 | 0.9484 | 0.2649 | 1.00e-03 |
| 11 | 0.9484 | 0.2660 | 5.00e-04 |
| 12 | 0.9333 | 0.2622 | 5.00e-04 |
| 13 | 0.9148 | 0.2673 | 5.00e-04 |
| 14 | 0.9191 | 0.2639 | 5.00e-04 |
| 15 | 0.9101 | 0.2666 | 5.00e-04 |
| 16 | 0.8980 | 0.2655 | 5.00e-04 |
| 17 | 0.8860 | 0.2657 | 5.00e-04 |
| 18 | 0.8874 | 0.2686 | 2.50e-04 |
| 19 | 0.8892 | 0.2662 | 2.50e-04 |
| 20 | 0.8865 | 0.2699 | 2.50e-04 |
| 21 | 0.8758 | 0.2668 | 2.50e-04 |
| 22 | 0.8747 | 0.2634 | 2.50e-04 |
| 23 | 0.8670 | 0.2635 | 2.50e-04 |
| 24 | 0.8652 | 0.2663 | 2.50e-04 |
| 25 | 0.8687 | 0.2660 | 1.25e-04 |
| 26 | 0.8652 | 0.2652 | 1.25e-04 |
| 27 | 0.8655 | 0.2642 | 1.25e-04 |
| 28 | 0.8608 | 0.2622 | 1.25e-04 |

Best validation PR-AUC 0.2699 at epoch 20. Early stopping triggered at epoch 28.

Checkpoint: `models/cancel_mlp.pt` saved with `torch.save(model.state_dict(), ...)`, reloaded into a freshly constructed model; maximum absolute logit difference on the validation set = 0.00e+00 (< 1e-6, asserted).

## 4. Test-set comparison

Both models are scored on the same test set. The Stage 2 model uses its saved threshold (0.55, chosen by cost on training out-of-fold predictions). The MLP threshold (0.66) was chosen by the same cost rule on the validation predictions (never on the test set); with only about 125 validation positives that threshold is noisy.

| model | threshold | test PR-AUC | recall | precision | cost INR/1000 orders | orders flagged |
|---|---|---|---|---|---|---|
| Stage 2 best model (XGBoost pipeline) | 0.5500 | 0.3113 | 0.6178 | 0.1972 | 5487.0401 | 492 |
| PyTorch MLP | 0.6600 | 0.2848 | 0.5032 | 0.2251 | 5618.7291 | 351 |

## 5. Recommendation 

Serve the XGBoost pipeline. It has the higher test PR-AUC (0.311 vs 0.285), catches more cancellations (recall 0.62 vs 0.50) and costs less per 1,000 orders (INR 5,487 vs 5,619). The MLP flags fewer orders with slightly better precision, but under a 120:15 cost ratio missed cancellations dominate. Both differences are small relative to the noise from only 157 test positives, so the network has not earned its place. XGBoost is also easier to explain (SHAP), saves as a 0.05 MB pipeline, and needs no PyTorch at serving time, which keeps the container small.
