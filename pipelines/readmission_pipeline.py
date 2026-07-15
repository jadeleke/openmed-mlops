from pathlib import Path

from kfp import compiler, dsl


@dsl.component(
    base_image="python:3.10-slim",
    packages_to_install=["mlflow==3.9.0", "numpy==2.2.6", "scikit-learn==1.6.1"],
)
def train_readmission_model(
    sample_count: int,
    seed: int,
    tracking_uri: str,
) -> float:
    import mlflow
    import mlflow.sklearn
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(seed)
    age = rng.integers(18, 91, sample_count)
    admissions = rng.poisson(1.2, sample_count)
    stay = rng.gamma(2.2, 2.0, sample_count)
    conditions = rng.poisson(1.5, sample_count)
    follow_up = rng.integers(1, 31, sample_count)
    x = np.column_stack([age, admissions, stay, conditions, follow_up])
    logits = -4.5 + 0.025 * age + 0.65 * admissions + 0.12 * stay + 0.35 * conditions - 0.055 * follow_up
    y = rng.binomial(1, 1 / (1 + np.exp(-logits)))
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=seed, stratify=y
    )
    model = LogisticRegression(max_iter=500).fit(x_train, y_train)
    auc = float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("openmed-readmission")
    with mlflow.start_run(run_name="kubeflow-readmission-model"):
        mlflow.log_params({"sample_count": sample_count, "seed": seed})
        mlflow.log_metric("roc_auc", auc)
        mlflow.sklearn.log_model(model, name="readmission-model")
    return auc


@dsl.pipeline(name="openmed-readmission", description="Synthetic healthcare MLOps demo")
def readmission_pipeline(
    sample_count: int = 1000,
    seed: int = 42,
    tracking_uri: str = "http://mlflow.mlflow.svc.cluster.local:5000",
):
    train_readmission_model(
        sample_count=sample_count, seed=seed, tracking_uri=tracking_uri
    ).set_cpu_limit("500m").set_memory_limit("512Mi")


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "dist" / "readmission_pipeline.yaml"
    output.parent.mkdir(exist_ok=True)
    compiler.Compiler().compile(readmission_pipeline, package_path=str(output))
    print(f"Compiled {output}")
