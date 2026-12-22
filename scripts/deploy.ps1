# Put the platform on the kind cluster: Argo Workflows, MLflow, the signoff image and pipeline.
# Run scripts/cluster.ps1 up first. Safe to re-run.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "lib.ps1")
Push-Location $script:RepoRoot
try {
    Write-Output "building signoff:dev"
    $null = Invoke-Native "docker" @("build", "-q", "-t", "signoff:dev", ".")
    $null = Invoke-Kind load docker-image signoff:dev --name mlops

    Write-Output "Argo Workflows $script:ArgoWorkflowsVersion"
    if (-not (kubectl --kubeconfig $script:Kubeconfig get namespace argo --ignore-not-found 2>$null)) { $null = Invoke-Kubectl create namespace argo }
    $null = Invoke-Kubectl apply --server-side --force-conflicts -n argo -f "https://github.com/argoproj/argo-workflows/releases/download/$script:ArgoWorkflowsVersion/install.yaml"
    # Lab only: the UI without a login, reachable on 127.0.0.1:12746.
    # Patches live in files: Windows PowerShell strips quotes from JSON passed as arguments.
    $null = Invoke-Kubectl -n argo patch deployment argo-server --type json --patch-file deploy/platform/argo-server.patch.json
    $null = Invoke-Kubectl -n argo patch service argo-server --type merge --patch-file deploy/platform/argo-server-service.patch.yaml
    $null = Invoke-Kubectl apply --server-side --force-conflicts -f deploy/platform/argo-controller-config.yaml

    Write-Output "MLflow and the pipeline"
    $null = Invoke-Kubectl apply -f deploy/platform/mlflow.yaml
    $null = Invoke-Kubectl apply -f deploy/workflows/train-and-gate.yaml
    $null = Invoke-Kubectl -n argo rollout status deployment/workflow-controller --timeout=180s
    $null = Invoke-Kubectl -n argo rollout status deployment/argo-server --timeout=180s
    $null = Invoke-Kubectl -n mlops rollout status deployment/mlflow --timeout=300s
    Write-Output "ready: MLflow http://127.0.0.1:15000  Argo http://127.0.0.1:12746"
} finally { Pop-Location }
