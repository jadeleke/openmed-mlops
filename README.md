# OpenMed MLOps

An educational, end-to-end healthcare MLOps starter using Kubeflow Pipelines,
MLflow, and Kubernetes. It trains a logistic-regression model on **synthetic**
patient data and records parameters, metrics, and the model in MLflow.

> This is a portfolio demonstration, not a medical device. It uses no real
> patient data and must not be used for clinical decisions.

## Architecture

1. A Kubeflow Pipeline generates a synthetic readmission dataset.
2. A training component fits and evaluates a scikit-learn classifier.
3. The component logs its run, metrics, and model artifact to MLflow.
4. MLflow stores metadata and artifacts on a Kubernetes persistent volume.

## Prerequisites

- Docker Desktop with its Linux engine running
- Minikube 1.36+
- kubectl 1.30+
- Helm 3.8+
- Python 3.10+

The full Kubeflow Platform recommends 16+ GB RAM. This project installs the
lighter Kubeflow Pipelines standalone distribution. The bootstrap script uses
the current healthy Kubernetes context when one exists (including Docker
Desktop Kubernetes), otherwise it creates a Minikube cluster. On small local
clusters it disables the optional cache and visualization deployments while
retaining the core pipeline, metadata, UI, database, and artifact services.

## Quick start

```powershell
./scripts/bootstrap.ps1
py -3.10 -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt
.venv/Scripts/python pipelines/readmission_pipeline.py
./scripts/port-forward.ps1
```

The script compiles `dist/readmission_pipeline.yaml`. After port forwarding:

- Kubeflow Pipelines: http://localhost:8080
- MLflow: http://localhost:5000

Upload the compiled YAML in the Kubeflow UI and start a run. The pipeline uses
the in-cluster endpoint `http://mlflow.mlflow.svc.cluster.local:5000`.

## Local test

```powershell
.venv/Scripts/pytest
```

## Project layout

- `pipelines/readmission_pipeline.py` — KFP v2 pipeline definition
- `src/openmed_ml/train.py` — deterministic training and evaluation logic
- `k8s/mlflow.yaml` — lightweight MLflow deployment and persistent storage
- `scripts/bootstrap.ps1` — Minikube, KFP, and MLflow installation
- `scripts/port-forward.ps1` — local access to both UIs

## Production considerations

Replace SQLite and local artifacts with PostgreSQL and object storage, add
authentication/TLS, use validated and governed datasets, monitor drift and
fairness, and complete clinical, privacy, and regulatory review.
