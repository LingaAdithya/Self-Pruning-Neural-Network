import argparse
import os
import json
import math

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np


# Part 1: PrunableLinear Layer

class PrunableLinear(nn.Module):
   
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias — same init as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features)) if bias else None

        # Gate scores — same shape as weight; start near 0 so gates ≈ 0.5
        # (neutral initialisation; training will push them toward 0 or 1)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self):
        # Kaiming uniform (same as default nn.Linear)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates        = torch.sigmoid(self.gate_scores)   # ∈ (0, 1)
        pruned_w     = self.weight * gates               # element-wise
        return nn.functional.linear(x, pruned_w, self.bias)

    def gate_values(self) -> torch.Tensor:
        """Return detached gate values for analysis."""
        return torch.sigmoid(self.gate_scores).detach()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# Network definition

class SelfPruningNet(nn.Module):
    
    def __init__(self, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            PrunableLinear(3072, hidden),
            nn.ReLU(),
            PrunableLinear(hidden, hidden),
            nn.ReLU(),
            PrunableLinear(hidden, 256),
            nn.ReLU(),
            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten image
        return self.net(x)

    def prunable_layers(self):
        """Yield all PrunableLinear sub-modules."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        
        return sum(
            torch.sigmoid(layer.gate_scores).sum()
            for layer in self.prunable_layers()
        )

    @torch.no_grad()
    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        
        total = pruned = 0
        for layer in self.prunable_layers():
            gates = layer.gate_values()
            total   += gates.numel()
            pruned  += (gates < threshold).sum().item()
        return pruned / total if total > 0 else 0.0


# Part 2 & 3: Training + Evaluation

def get_dataloaders(batch_size: int = 128):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(root="./data", train=True,
                                             download=True, transform=train_tf)
    test_set  = torchvision.datasets.CIFAR10(root="./data", train=False,
                                             download=True, transform=test_tf)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size,
                                               shuffle=True, num_workers=2,
                                               pin_memory=True)
    test_loader  = torch.utils.data.DataLoader(test_set,  batch_size=256,
                                               shuffle=False, num_workers=2,
                                               pin_memory=True)
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, lam, device):
    model.train()
    total_loss = ce_loss_total = 0.0
    correct = n = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs)

        # Part 2: Total Loss = CE + λ * L1(gates)
        ce   = criterion(logits, labels)
        sp   = model.sparsity_loss()
        loss = ce + lam * sp

        loss.backward()
        optimizer.step()

        total_loss    += loss.item() * imgs.size(0)
        ce_loss_total += ce.item()  * imgs.size(0)
        correct       += (logits.argmax(1) == labels).sum().item()
        n             += imgs.size(0)

    return total_loss / n, ce_loss_total / n, correct / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = n = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        correct += (model(imgs).argmax(1) == labels).sum().item()
        n       += imgs.size(0)
    return correct / n


def run_experiment(lam: float, epochs: int, device, train_loader, test_loader,
                   results_dir: str):
    """Train a fresh model with a given lambda and return summary stats."""
    print(f"\n{'='*60}")
    print(f"  λ = {lam:.0e}  |  {epochs} epochs")
    print(f"{'='*60}")

    model     = SelfPruningNet(hidden=512).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"total_loss": [], "ce_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        tl, cel, ta = train_one_epoch(model, train_loader, optimizer,
                                      criterion, lam, device)
        va = evaluate(model, test_loader, device)
        scheduler.step()

        history["total_loss"].append(tl)
        history["ce_loss"].append(cel)
        history["train_acc"].append(ta)
        history["test_acc"].append(va)

        if epoch % 5 == 0 or epoch == epochs:
            sp = model.compute_sparsity()
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"CE {cel:.4f} | Train {ta:.3f} | Test {va:.3f} | "
                  f"Sparsity {sp:.1%}")

    # ── final metrics ──
    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.compute_sparsity()

    # ── save gate distribution plot ──
    all_gates = torch.cat([l.gate_values().flatten()
                           for l in model.prunable_layers()]).cpu().numpy()

    tag = f"lam_{lam:.0e}".replace("-", "m")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(all_gates, bins=100, color="steelblue", edgecolor="none")
    ax.set_title(f"Gate value distribution  (λ={lam:.0e})\n"
                 f"Sparsity={final_sparsity:.1%}  |  Test acc={final_acc:.3f}")
    ax.set_xlabel("Gate value  σ(gate_score)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    plot_path = os.path.join(results_dir, f"gates_{tag}.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"  → Gate distribution plot saved: {plot_path}")

    # ── save training curves ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["ce_loss"], label="CE loss")
    ax1.set_title("Cross-entropy loss"); ax1.set_xlabel("Epoch"); ax1.legend()
    ax2.plot(history["train_acc"], label="Train acc")
    ax2.plot(history["test_acc"],  label="Test acc")
    ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.legend()
    fig.tight_layout()
    curve_path = os.path.join(results_dir, f"curves_{tag}.png")
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)

    result = {
        "lambda": lam,
        "test_accuracy": round(final_acc, 4),
        "sparsity_pct":  round(final_sparsity * 100, 2),
    }
    print(f"\n  ✓ λ={lam:.0e}  Test acc={final_acc:.4f}  "
          f"Sparsity={final_sparsity:.1%}")
    return result, model, all_gates


def make_comparison_plot(results, results_dir):
    """Bar charts comparing accuracy and sparsity across lambdas."""
    labels   = [f"λ={r['lambda']:.0e}" for r in results]
    accs     = [r["test_accuracy"]  for r in results]
    spars    = [r["sparsity_pct"]   for r in results]

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.bar(x, accs,  color=["#4C72B0", "#DD8452", "#55A868"])
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.set_ylabel("Test Accuracy"); ax1.set_title("Test Accuracy vs λ")
    ax1.set_ylim(0, 1)

    ax2.bar(x, spars, color=["#4C72B0", "#DD8452", "#55A868"])
    ax2.set_xticks(x); ax2.set_xticklabels(labels)
    ax2.set_ylabel("Sparsity (%)"); ax2.set_title("Sparsity Level vs λ")
    ax2.set_ylim(0, 100)

    fig.tight_layout()
    path = os.path.join(results_dir, "comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n  → Comparison plot saved: {path}")


def print_results_table(results):
    print("\n" + "="*55)
    print(f"  {'Lambda':>10}  {'Test Accuracy':>14}  {'Sparsity (%)':>13}")
    print("  " + "-"*51)
    for r in results:
        print(f"  {r['lambda']:>10.0e}  {r['test_accuracy']:>14.4f}  "
              f"{r['sparsity_pct']:>12.2f}%")
    print("="*55)


# Entry point

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam",    type=float, default=None,
                        help="Single lambda to run (default: run all three)")
    parser.add_argument("--epochs", type=int,   default=30,
                        help="Training epochs per experiment (default: 30)")
    parser.add_argument("--batch",  type=int,   default=128)
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, test_loader = get_dataloaders(args.batch)

    lambdas = [args.lam] if args.lam is not None else [1e-5, 1e-4, 1e-3]

    all_results = []
    for lam in lambdas:
        result, model, gates = run_experiment(
            lam, args.epochs, device, train_loader, test_loader, args.results_dir
        )
        all_results.append(result)

    print_results_table(all_results)

    if len(all_results) > 1:
        make_comparison_plot(all_results, args.results_dir)

    # Save JSON summary
    summary_path = os.path.join(args.results_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  → Summary saved: {summary_path}")


if __name__ == "__main__":
    main()