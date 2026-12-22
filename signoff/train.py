"""Train a candidate model and register it. Training never promotes anything."""

from __future__ import annotations

import warnings

import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import registry
from .config import ModelConfig
from .datasets import dataset_hashes, load_splits
from .metrics import auc, best_f1_threshold

ALGOS = ("logreg", "xgboost")
TRUSTED_TYPES = {"xgboost": ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]}


def build(algo: str, seed: int):
    if algo == "logreg":
        return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
    if algo == "xgboost":
        return XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=4,
        )
    raise ValueError(f"unknown algo '{algo}', expected one of {ALGOS}")


def train(cfg: ModelConfig, algo: str, feature_set: str = "base", train_filter: str | None = None,
          seed: int = 42) -> int:
    """Train, log to MLflow and register a new version. Returns the version number.

    train_filter is an optional pandas query on the training rows, for
    reproducing a bad data extract that silently leaves out customers.
    """
    if feature_set not in cfg.feature_sets:
        raise ValueError(f"unknown feature set '{feature_set}', expected one of {list(cfg.feature_sets)}")
    features = cfg.feature_sets[feature_set]
    parts = load_splits(cfg)
    hashes = dataset_hashes(cfg)
    tr = parts["train"]
    if train_filter:
        tr = tr.query(train_filter)
    X, y = tr[features], tr[cfg.target].to_numpy()
    Xv, yv = parts["validation"][features], parts["validation"][cfg.target].to_numpy()

    model = build(algo, seed)
    model.fit(X, y)
    val_score = model.predict_proba(Xv)[:, 1]
    threshold = best_f1_threshold(yv, val_score)
    val_auc = auc(yv, val_score)

    registry.connect()
    mlflow.set_experiment(experiment_id=registry.experiment(f"{cfg.name}/training"))
    with mlflow.start_run(run_name=f"{algo}-{feature_set}{'-filtered' if train_filter else ''}") as run:
        mlflow.log_params({
            "algo": algo, "seed": seed, "feature_set": feature_set, "features": len(features),
            "train_rows": len(tr), "train_filter": train_filter or "none",
        })
        mlflow.log_metrics({"validation_auc": val_auc, "decision_threshold": threshold})
        mlflow.set_tags({f"data.{k}_sha256": v for k, v in hashes.items()})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = mlflow.sklearn.log_model(
                sk_model=model, name="model", registered_model_name=cfg.name,
                input_example=X.head(3),
                # MLflow 3 saves sklearn models with skops, which only loads
                # types it is told to trust. Name them instead of falling back to pickle.
                skops_trusted_types=TRUSTED_TYPES.get(algo),
            )
    version = int(info.registered_model_version)
    registry.tag(cfg.name, version, {
        "algo": algo,
        "feature_set": feature_set,
        "features": ",".join(features),
        "decision_threshold": f"{threshold:.2f}",
        "train_filter": train_filter or "none",
        "train_rows": len(tr),
        "validation_auc": f"{val_auc:.4f}",
        "data.train_sha256": hashes["train"],
        "data.holdout_sha256": hashes["holdout"],
        "owner": cfg.owner,
        "run_id": run.info.run_id,
    })
    print(f"registered {cfg.name} v{version}  algo={algo}  features={feature_set} ({len(features)})  validation AUC={val_auc:.4f}  threshold={threshold:.2f}"
          + (f"  train_filter='{train_filter}' ({len(tr)} rows)" if train_filter else ""))
    return version
