"""
Train/test split, encoding and scaling. Moved from Daniel's notebook, section 6.

Temporal split (default): train on trials that started before `test_start_year`, test on
later ones. Random split: train_test_split(test_size=0.2). Medians, one-hot columns, the
MeSH vocabulary and the StandardScaler are all fit on TRAIN only.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .features import build_features, encode


def make_split(df, split="temporal", test_start_year=2015, use_enrollment=False):
    if split == "temporal":
        is_test = (df.start_date.dt.year >= test_start_year).values
        tr_idx, te_idx = np.where(~is_test)[0], np.where(is_test)[0]
    elif split == "random":
        tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0)
    else:
        raise ValueError(f"unknown split {split!r}")
    _, _, _, top_mesh = build_features(df.iloc[tr_idx], use_enrollment=use_enrollment)   # MeSH vocab from TRAIN
    X, num, cat, _ = build_features(df, top_mesh=top_mesh, use_enrollment=use_enrollment)
    num = [c for c in num if X.iloc[tr_idx][c].nunique() > 1]                             # drop constant columns
    Xtr, Xte = encode(X.iloc[tr_idx], X.iloc[te_idx], num, cat)
    ytr, yte = df.label.values[tr_idx], df.label.values[te_idx]
    scaler = StandardScaler()
    Xtr_s, Xte_s = scaler.fit_transform(Xtr), scaler.transform(Xte)
    return dict(tr_idx=tr_idx, te_idx=te_idx, Xtr=Xtr, Xte=Xte, Xtr_s=Xtr_s, Xte_s=Xte_s, ytr=ytr, yte=yte)
