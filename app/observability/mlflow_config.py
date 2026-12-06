import os

import mlflow

# MLFLOW_TRACKING_URI / MLFLOW_EXPERIMENT_NAME override the defaults
# (e.g. a sqlite:/// URI for tests or a shared server in CI).
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "enterprise-rag-evaluation")


def configure_mlflow(tracking_uri: str | None = None, experiment_name: str | None = None):
    mlflow.set_tracking_uri(tracking_uri or TRACKING_URI)
    mlflow.set_experiment(experiment_name or EXPERIMENT_NAME)
