$ErrorActionPreference = "Stop"
$PipelineVersion = "2.16.1"

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Docker Desktop's Linux engine is not running. Start or repair Docker Desktop first."
}

kubectl cluster-info *> $null
if ($LASTEXITCODE -ne 0) {
    minikube start --driver=docker --cpus=4 --memory=3000 --disk-size=25g
    if ($LASTEXITCODE -ne 0) { throw "Unable to start Minikube." }
}

Write-Host "Installing into Kubernetes context: $(kubectl config current-context)"

kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PipelineVersion"
if ($LASTEXITCODE -ne 0) { throw "Kubeflow cluster-scoped resources failed." }
kubectl wait --for=condition=established --timeout=120s crd/applications.app.k8s.io
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$PipelineVersion"
if ($LASTEXITCODE -ne 0) { throw "Kubeflow Pipelines installation failed." }
kubectl apply -f "$PSScriptRoot/../k8s/mlflow.yaml"
if ($LASTEXITCODE -ne 0) { throw "MLflow installation failed." }

# Keep optional KFP services off on low-memory local clusters. Core pipeline
# execution, metadata, UI, MySQL, SeaweedFS, and workflow services remain on.
$OptionalDeployments = @(
    "cache-deployer-deployment",
    "cache-server",
    "ml-pipeline-visualizationserver"
)
foreach ($Deployment in $OptionalDeployments) {
    kubectl scale "deployment/$Deployment" -n kubeflow --replicas=0
}

kubectl wait --for=condition=available --timeout=25m deployment/ml-pipeline -n kubeflow
if ($LASTEXITCODE -ne 0) { throw "Kubeflow did not become ready before the timeout." }
kubectl wait --for=condition=available --timeout=20m deployment/mlflow -n mlflow
if ($LASTEXITCODE -ne 0) { throw "MLflow did not become ready before the timeout." }
kubectl get pods -n kubeflow
kubectl get pods -n mlflow
