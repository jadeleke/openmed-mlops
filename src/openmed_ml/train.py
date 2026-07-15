from __future__ import annotations

from dataclasses import asdict, dataclass

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class TrainingResult:
    accuracy: float
    roc_auc: float
    sample_count: int
    positive_rate: float


def make_synthetic_patient_data(sample_count: int = 1000, seed: int = 42):
    """Create non-identifying, synthetic features and a readmission label."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 91, sample_count)
    previous_admissions = rng.poisson(1.2, sample_count)
    length_of_stay = rng.gamma(2.2, 2.0, sample_count)
    chronic_conditions = rng.poisson(1.5, sample_count)
    follow_up_days = rng.integers(1, 31, sample_count)

    x = np.column_stack(
        [age, previous_admissions, length_of_stay, chronic_conditions, follow_up_days]
    )
    logits = (
        -4.5
        + 0.025 * age
        + 0.65 * previous_admissions
        + 0.12 * length_of_stay
        + 0.35 * chronic_conditions
        - 0.055 * follow_up_days
    )
    probability = 1 / (1 + np.exp(-logits))
    y = rng.binomial(1, probability)
    return x, y


def train_and_log(
    sample_count: int = 1000,
    seed: int = 42,
    tracking_uri: str = "file:./mlruns",
) -> TrainingResult:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("openmed-readmission")
    x, y = make_synthetic_patient_data(sample_count, seed)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=seed, stratify=y
    )
    model = LogisticRegression(max_iter=500)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    result = TrainingResult(
        accuracy=float(accuracy_score(y_test, predictions)),
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        sample_count=sample_count,
        positive_rate=float(y.mean()),
    )

    with mlflow.start_run(run_name="synthetic-readmission-model"):
        mlflow.log_params({"sample_count": sample_count, "seed": seed})
        mlflow.log_metrics(asdict(result))
        mlflow.sklearn.log_model(model, name="readmission-model")
    return result
