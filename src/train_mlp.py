from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

try:
    from .datasets import get_dataloaders
    from .evaluate import compute_metrics, plot_parity, save_predictions
    from .models import MLPRegressor
    from .utils import append_experiment_row, save_history_csv, save_json, set_seed
except ImportError:
    from datasets import get_dataloaders
    from evaluate import compute_metrics, plot_parity, save_predictions
    from models import MLPRegressor
    from utils import append_experiment_row, save_history_csv, save_json, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
HISTORIES_DIR = OUTPUTS_DIR / "histories"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
EXPERIMENTS_PATH = OUTPUTS_DIR / "experiments.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"
PARITY_DIR = FIGURES_DIR / "parity"
PATIENCE = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an MLP regressor for pKa prediction.")
    parser.add_argument("--split", type=str, choices=["random", "scaffold"], required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden_dims", type=str, default="512,128")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--note", type=str, default="")
    return parser.parse_args()


def parse_hidden_dims(hidden_dims_text: str) -> list[int]:
    hidden_dims = [int(part.strip()) for part in hidden_dims_text.split(",") if part.strip()]
    if not hidden_dims:
        raise ValueError("hidden_dims must contain at least one integer, for example '512,128'")
    return hidden_dims


def format_float_for_name(value: float) -> str:
    if value == 0:
        text = "0"
    elif abs(value) <= 1e-3 or abs(value) >= 1e3:
        text = f"{value:.0e}"
    else:
        text = f"{value:g}"

    if "e" in text:
        base, exponent = text.split("e")
        sign = exponent[0]
        digits = exponent[1:].lstrip("0") or "0"
        text = f"{base}e{sign}{digits}"

    return text.replace(".", "p")


def build_run_name(args: argparse.Namespace, hidden_dims: list[int]) -> str:
    hidden_dims_name = "-".join(str(dim) for dim in hidden_dims)
    base_run_name = (
        f"mlp_{args.split}"
        f"_h{hidden_dims_name}"
        f"_do{format_float_for_name(args.dropout)}"
        f"_wd{format_float_for_name(args.weight_decay)}"
        f"_lr{format_float_for_name(args.lr)}"
        f"_bs{args.batch_size}"
        f"_seed{args.seed}"
    )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{base_run_name}_{timestamp}"

    candidate = run_name
    suffix = 1
    while (MODELS_DIR / f"{candidate}.pt").exists():
        suffix += 1
        candidate = f"{run_name}_{suffix}"

    return candidate


def train_one_epoch(
    model: MLPRegressor,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Adam,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for features, targets in dataloader:
        features = features.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(features)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)

    return total_loss / len(dataloader.dataset)


def evaluate_model(
    model: MLPRegressor,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    targets_list: list[np.ndarray] = []
    predictions_list: list[np.ndarray] = []

    with torch.inference_mode():
        for features, targets in dataloader:
            features = features.to(device)
            targets = targets.to(device)

            predictions = model(features)
            loss = criterion(predictions, targets)

            total_loss += loss.item() * features.size(0)
            targets_list.append(targets.cpu().numpy())
            predictions_list.append(predictions.cpu().numpy())

    y_true = np.concatenate(targets_list, axis=0).reshape(-1)
    y_pred = np.concatenate(predictions_list, axis=0).reshape(-1)
    average_loss = total_loss / len(dataloader.dataset)
    return average_loss, y_true, y_pred


def save_split_artifacts(
    split_name: str,
    run_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    save_predictions(
        y_true,
        y_pred,
        PREDICTIONS_DIR / f"{run_name}_{split_name}_predictions.csv",
    )
    plot_parity(
        y_true,
        y_pred,
        PARITY_DIR / f"{run_name}_{split_name}_parity.png",
    )


def main() -> None:
    args = parse_args()
    hidden_dims = parse_hidden_dims(args.hidden_dims)
    hidden_dims_text = ",".join(str(dim) for dim in hidden_dims)
    run_name = build_run_name(args, hidden_dims)

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORIES_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PARITY_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(
        split_type=args.split,
        batch_size=args.batch_size,
    )

    model = MLPRegressor(hidden_dims=hidden_dims, dropout=args.dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model_path = MODELS_DIR / f"{run_name}.pt"
    history_path = HISTORIES_DIR / f"{run_name}_history.csv"
    metrics_path = METRICS_DIR / f"{run_name}_metrics.json"
    history: list[dict[str, float | int]] = []
    best_val_mae = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_y_true, val_y_pred = evaluate_model(model, val_loader, criterion, device)
        val_metrics = compute_metrics(val_y_true, val_y_pred)
        val_mae = val_metrics["mae"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_mae": float(val_mae),
            }
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_mae={val_mae:.4f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_mae": best_val_mae,
                    "config": {
                        "run_name": run_name,
                        "split": args.split,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                        "epochs": args.epochs,
                        "seed": args.seed,
                        "hidden_dims": hidden_dims,
                        "dropout": args.dropout,
                        "weight_decay": args.weight_decay,
                        "note": args.note,
                    },
                },
                model_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch} after {PATIENCE} epochs without improvement.")
            break

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    split_loaders: dict[str, DataLoader] = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
    results: dict[str, dict[str, float]] = {}

    for split_name, dataloader in split_loaders.items():
        split_loss, y_true, y_pred = evaluate_model(model, dataloader, criterion, device)
        split_metrics = compute_metrics(y_true, y_pred)
        split_metrics["loss"] = float(split_loss)
        results[split_name] = split_metrics
        save_split_artifacts(split_name, run_name, y_true, y_pred)

    summary: dict[str, Any] = {
        "run_name": run_name,
        "note": args.note,
        "config": {
            "split": args.split,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "epochs": args.epochs,
            "seed": args.seed,
            "hidden_dims": hidden_dims,
            "dropout": args.dropout,
            "weight_decay": args.weight_decay,
            "patience": PATIENCE,
            "device": str(device),
        },
        "best_epoch": best_epoch,
        "best_val_mae": float(best_val_mae),
        "metrics": results,
        "history": history,
        "model_path": str(model_path),
    }
    save_json(summary, metrics_path)
    save_history_csv(history, history_path)

    experiment_row = {
        "run_name": run_name,
        "split": args.split,
        "seed": args.seed,
        "hidden_dims": hidden_dims_text,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_mae": float(best_val_mae),
        "train_loss": results["train"]["loss"],
        "val_loss": results["val"]["loss"],
        "test_loss": results["test"]["loss"],
        "train_mae": results["train"]["mae"],
        "val_mae": results["val"]["mae"],
        "test_mae": results["test"]["mae"],
        "train_rmse": results["train"]["rmse"],
        "val_rmse": results["val"]["rmse"],
        "test_rmse": results["test"]["rmse"],
        "train_r2": results["train"]["r2"],
        "val_r2": results["val"]["r2"],
        "test_r2": results["test"]["r2"],
        "note": args.note,
        "model_path": str(model_path),
    }
    append_experiment_row(experiment_row, EXPERIMENTS_PATH)

    for split_name, metrics in results.items():
        print(
            f"{split_name}: "
            f"loss={metrics['loss']:.4f} | "
            f"mae={metrics['mae']:.4f} | "
            f"rmse={metrics['rmse']:.4f} | "
            f"r2={metrics['r2']:.4f}"
        )


if __name__ == "__main__":
    main()
