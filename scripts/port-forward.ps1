$ErrorActionPreference = "Stop"
Start-Process kubectl -ArgumentList "port-forward", "-n", "kubeflow", "svc/ml-pipeline-ui", "8080:80" -WindowStyle Hidden
Start-Process kubectl -ArgumentList "port-forward", "-n", "mlflow", "svc/mlflow", "5000:5000" -WindowStyle Hidden
Write-Host "Kubeflow: http://localhost:8080"
Write-Host "MLflow:   http://localhost:5000"
