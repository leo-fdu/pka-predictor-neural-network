from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float32).reshape(-1)


def compute_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    y_true_array = _to_numpy(y_true)
    y_pred_array = _to_numpy(y_pred)

    if y_true_array.shape != y_pred_array.shape:
        raise ValueError(
            f"Shape mismatch between y_true and y_pred: "
            f"{y_true_array.shape} != {y_pred_array.shape}"
        )

    errors = y_true_array - y_pred_array
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))

    ss_res = float(np.sum(np.square(errors)))
    ss_tot = float(np.sum(np.square(y_true_array - np.mean(y_true_array))))
    r2 = 0.0 if ss_tot == 0.0 else float(1.0 - (ss_res / ss_tot))

    return {"mae": mae, "rmse": rmse, "r2": r2}


def save_predictions(y_true: Any, y_pred: Any, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame(
        {
            "y_true": _to_numpy(y_true),
            "y_pred": _to_numpy(y_pred),
        }
    )
    predictions.to_csv(output_path, index=False)


def plot_parity(y_true: Any, y_pred: Any, save_path: str | Path) -> None:
    y_true_array = _to_numpy(y_true)
    y_pred_array = _to_numpy(y_pred)
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    min_value = float(min(y_true_array.min(), y_pred_array.min()))
    max_value = float(max(y_true_array.max(), y_pred_array.max()))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true_array, y_pred_array, alpha=0.7, s=18)
    ax.plot([min_value, max_value], [min_value, max_value], linestyle="--", color="black")
    ax.set_xlabel("True pKa")
    ax.set_ylabel("Predicted pKa")
    ax.set_title("Parity Plot")
    ax.set_xlim(min_value, max_value)
    ax.set_ylim(min_value, max_value)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
