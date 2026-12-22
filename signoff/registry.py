"""Thin wrapper around the MLflow model registry.

Aliases, not stages: MLflow's Staging/Production stages are deprecated. Here
@champion is the model in use and @challenger is a candidate that passed the
gate. Everything about a version that the gate or promotion needs is stored as
a version tag, so the registry is the single source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .config import REPO

LOCAL = REPO / ".local"
CHAMPION, CHALLENGER = "champion", "challenger"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(LOCAL / 'mlflow.db').as_posix()}"


def connect() -> MlflowClient:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    LOCAL.mkdir(exist_ok=True)
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient()


def experiment(name: str) -> str:
    """Get or create an experiment whose artifacts live under .local/ (not the cwd)."""
    client = connect()
    exp = client.get_experiment_by_name(name)
    if exp:
        return exp.experiment_id
    location = None
    if tracking_uri().startswith("sqlite:"):
        location = (LOCAL / "mlartifacts" / name.replace("/", "_")).resolve().as_uri()
    return client.create_experiment(name, artifact_location=location)


@dataclass
class Version:
    name: str
    version: int
    run_id: str
    tags: dict[str, str]

    @property
    def uri(self) -> str:
        return f"models:/{self.name}/{self.version}"


def get(name: str, version: int) -> Version:
    mv = connect().get_model_version(name, str(version))
    return Version(name, int(mv.version), mv.run_id, dict(mv.tags))


def by_alias(name: str, alias: str) -> Version | None:
    try:
        mv = connect().get_model_version_by_alias(name, alias)
    except MlflowException:
        return None
    return Version(name, int(mv.version), mv.run_id, dict(mv.tags))


def set_alias(name: str, alias: str, version: int) -> None:
    connect().set_registered_model_alias(name, alias, str(version))


def clear_alias(name: str, alias: str) -> None:
    try:
        connect().delete_registered_model_alias(name, alias)
    except MlflowException:
        pass


def tag(name: str, version: int, tags: dict[str, str]) -> None:
    client = connect()
    for k, v in tags.items():
        client.set_model_version_tag(name, str(version), k, str(v))


def versions(name: str) -> list[Version]:
    try:
        found = connect().search_model_versions(f"name = '{name}'")
    except MlflowException:
        return []
    return sorted((Version(name, int(m.version), m.run_id, dict(m.tags)) for m in found), key=lambda v: v.version)


def aliases(name: str) -> dict[str, int]:
    try:
        rm = connect().get_registered_model(name)
    except MlflowException:
        return {}
    return {a: int(v) for a, v in rm.aliases.items()}


def log_files(experiment_name: str, run_name: str, files: list, tags: dict[str, str]) -> str:
    """Store files as artifacts of a new run; returns the run id."""
    connect()
    with mlflow.start_run(experiment_id=experiment(experiment_name), run_name=run_name, tags=tags) as run:
        for f in files:
            mlflow.log_artifact(str(f))
    return run.info.run_id


def download_files(run_id: str, dest) -> None:
    connect()
    mlflow.artifacts.download_artifacts(run_id=run_id, dst_path=str(dest))


def load_model(v: Version):
    connect()
    return mlflow.sklearn.load_model(v.uri)
