from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
VALID_SPLITS = {"random", "scaffold"}


class MorganFingerprintDataset(Dataset):
    def __init__(self, feature_path: str | Path, label_path: str | Path) -> None:
        self.feature_path = Path(feature_path)
        self.label_path = Path(label_path)

        with np.load(self.feature_path) as data:
            if "X" not in data:
                raise KeyError(f"Missing 'X' array in {self.feature_path}")
            features = np.asarray(data["X"], dtype=np.float32)

        labels_df = pd.read_csv(self.label_path)
        label_column = self._find_label_column(labels_df)
        labels = labels_df[label_column].to_numpy(dtype=np.float32).reshape(-1, 1)

        if len(features) != len(labels):
            raise ValueError(
                f"Feature and label lengths do not match for {self.feature_path} "
                f"and {self.label_path}: {len(features)} != {len(labels)}"
            )

        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)

    @staticmethod
    def _find_label_column(labels_df: pd.DataFrame) -> str:
        for column in labels_df.columns:
            if column.lower() == "pka":
                return column
        raise KeyError(f"Could not find a pKa label column in {list(labels_df.columns)}")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


def get_dataloaders(split_type: str, batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    if split_type not in VALID_SPLITS:
        raise ValueError(f"split_type must be one of {sorted(VALID_SPLITS)}")

    feature_dir = FEATURES_DIR / split_type
    split_dir = SPLITS_DIR / split_type
    pin_memory = torch.cuda.is_available()

    train_dataset = MorganFingerprintDataset(
        feature_dir / f"{split_type}_train_morgan.npz",
        split_dir / f"{split_type}_train.csv",
    )
    val_dataset = MorganFingerprintDataset(
        feature_dir / f"{split_type}_val_morgan.npz",
        split_dir / f"{split_type}_val.csv",
    )
    test_dataset = MorganFingerprintDataset(
        feature_dir / f"{split_type}_test_morgan.npz",
        split_dir / f"{split_type}_test.csv",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader
