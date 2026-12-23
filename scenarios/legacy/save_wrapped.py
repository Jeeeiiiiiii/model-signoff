"""Runs in the old environment: train two models and save them the old way, a pickled Python wrapper.

cloudpickle stores a class defined in the running script by value, bytecode included. MLflow does the
same with a PythonModel wrapper defined in a notebook.
"""
import sys
from pathlib import Path

import cloudpickle
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from signoff import config, datasets  # noqa: E402


class ModelWrapper:
    def __init__(self, model, features):
        self.model, self.features = model, features

    def predict(self, df):
        return self.model.predict_proba(df[self.features])[:, 1]


out = Path(sys.argv[1])
cfg = config.load("credit-default")
parts, features = datasets.load_splits(cfg), cfg.feature_sets["base"]
X, y = parts["train"][features], parts["train"][cfg.target]
models = {
    "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=4),
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
}
for name, model in models.items():
    (out / f"{name}.pkl").write_bytes(cloudpickle.dumps(ModelWrapper(model.fit(X, y), features)))
parts["holdout"][features].to_csv(out / "rows.csv", index=False)
print(f"saved {len(models)} wrapped models with Python {sys.version.split()[0]}")
