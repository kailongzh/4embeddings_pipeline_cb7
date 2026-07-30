from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split


# -----------------------------------------------------------------------------
# Legacy single train/test split helpers (kept for backward compatibility)
# -----------------------------------------------------------------------------

def split_random_row(df: pd.DataFrame, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=seed, shuffle=True)
    return train_idx, test_idx


def split_strict_pair(df: pd.DataFrame, pair_key: str, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    # Group by pair_key; split groups, then take all rows in each group.
    keys = df[pair_key].values
    unique_keys = np.unique(keys)
    train_keys, test_keys = train_test_split(unique_keys, test_size=test_size, random_state=seed, shuffle=True)
    train_mask = np.isin(keys, train_keys)
    test_mask = np.isin(keys, test_keys)
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    # Safety: no overlap
    assert set(df.loc[train_idx, pair_key]).isdisjoint(set(df.loc[test_idx, pair_key]))
    return train_idx, test_idx


# -----------------------------------------------------------------------------
# New: 5-fold CV helpers
# -----------------------------------------------------------------------------

def kfold_random_row(df: pd.DataFrame, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Row-wise KFold (shuffled). Returns list of (train_idx, test_idx)."""
    idx = np.arange(len(df))
    kf = KFold(n_splits=int(k), shuffle=True, random_state=int(seed))
    return [(train_idx, test_idx) for train_idx, test_idx in kf.split(idx)]


def kfold_strict_pair(df: pd.DataFrame, pair_key: str, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Group KFold by unordered pair key (shuffled at group-level).

    scikit-learn's GroupKFold does not support shuffling, so we shuffle unique groups
    ourselves and then split them into k folds.
    """
    keys = df[pair_key].values
    unique_keys = np.unique(keys)

    rng = np.random.default_rng(int(seed))
    rng.shuffle(unique_keys)

    folds = np.array_split(unique_keys, int(k))
    out: List[Tuple[np.ndarray, np.ndarray]] = []

    for i in range(int(k)):
        test_keys = folds[i]
        train_keys = np.concatenate([folds[j] for j in range(int(k)) if j != i])

        train_mask = np.isin(keys, train_keys)
        test_mask = np.isin(keys, test_keys)

        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]

        # Safety: no overlap
        assert set(df.loc[train_idx, pair_key]).isdisjoint(set(df.loc[test_idx, pair_key]))
        out.append((train_idx, test_idx))

    return out
