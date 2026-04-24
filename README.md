# Self-Pruning Neural Network

A feed-forward network that **learns to prune itself during training** on CIFAR-10.
Each weight is gated by a sigmoid-activated scalar; an L1 sparsity penalty drives
most gates to zero, effectively removing unnecessary connections.

## Project Structure

```
self-pruning-nn/
├── train.py          # PrunableLinear, SelfPruningNet, training & evaluation
├── REPORT.md         # Analysis, results table, and methodology
├── requirements.txt
└── results/          # Generated plots and summary JSON (after training)
```

## Quick Start

```bash
pip install -r requirements.txt

# Run all three λ experiments (λ = 1e-5, 1e-4, 1e-3)
python train.py

# Single lambda, more epochs
python train.py --lam 1e-4 --epochs 50
```

## Key Ideas

| Concept | Implementation |
|---------|---------------|
| Prunable weight | `pruned_w = weight * sigmoid(gate_score)` |
| Sparsity loss | L1 norm of all gate values |
| Total loss | `CE + λ * Σ gates` |
| Sparsity metric | % of gates below threshold 1e-2 |

See [`REPORT.md`](REPORT.md) for a full explanation of why L1 encourages sparsity.
