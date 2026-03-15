import argparse
import json
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


def find_feature_columns(df: pd.DataFrame) -> List[str]:
    cols = sorted(col for col in df.columns if col.startswith("A"))
    if len(cols) != 64:
        raise ValueError(f"Expected 64 feature columns like A00-A63, got {len(cols)}")
    return cols


def train(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column")

    feat_cols = find_feature_columns(df)
    x = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int32)

    class_counts = np.bincount(y)
    can_stratify = bool(len(class_counts) > 0 and class_counts[class_counts > 0].min() >= 2)
    stratify_y = y if can_stratify else None
    if not can_stratify:
        print("[WARN] Some classes have fewer than 2 samples; using non-stratified split.")

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=args.val_ratio,
        random_state=args.seed,
        stratify=stratify_y,
    )

    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        max_features=args.max_features,
        bootstrap=True,
        class_weight=args.class_weight,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )
    clf.fit(x_train, y_train)

    pred = clf.predict(x_val)
    acc = float(accuracy_score(y_val, pred))
    macro_f1 = float(f1_score(y_val, pred, average="macro"))
    report = classification_report(y_val, pred, digits=4, zero_division=0)

    print(f"Train samples: {len(x_train)}, val samples: {len(x_val)}, classes: {len(np.unique(y))}")
    print(f"Val accuracy: {acc:.4f}")
    print(f"Val macro-F1: {macro_f1:.4f}")
    print(report)

    model_path = out_dir / "ae64_rf_model.joblib"
    meta_path = out_dir / "ae64_rf_meta.json"
    report_path = out_dir / "ae64_rf_classification_report.txt"

    joblib.dump(
        {
            "model": clf,
            "feature_cols": feat_cols,
            "classes": [int(c) for c in clf.classes_.tolist()],
            "label_col": "label",
            "train_size": int(len(x_train)),
            "val_size": int(len(x_val)),
        },
        model_path,
    )
    report_path.write_text(report, encoding="utf-8")

    meta = {
        "csv": str(Path(args.csv).resolve()),
        "model_path": str(model_path.resolve()),
        "report_path": str(report_path.resolve()),
        "n_estimators": int(args.n_estimators),
        "max_depth": None if args.max_depth is None else int(args.max_depth),
        "min_samples_split": int(args.min_samples_split),
        "min_samples_leaf": int(args.min_samples_leaf),
        "max_features": args.max_features,
        "class_weight": args.class_weight,
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
        "n_jobs": int(args.n_jobs),
        "val_accuracy": acc,
        "val_macro_f1": macro_f1,
        "num_classes": int(len(np.unique(y))),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved model to: {model_path}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RandomForest on AlphaEarth 64D embeddings")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out_dir", default="outputs/ae64_rf")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--min_samples_split", type=int, default=2)
    parser.add_argument("--min_samples_leaf", type=int, default=1)
    parser.add_argument("--max_features", type=str, default="sqrt")
    parser.add_argument("--class_weight", type=str, default="balanced_subsample")
    parser.add_argument("--n_jobs", type=int, default=-1)
    return parser


if __name__ == "__main__":
    train(build_argparser().parse_args())
