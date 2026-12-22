# The kind cluster `mlops`: up | stop | down
#   up     create or start it; kubeconfig in .local/kubeconfig.yaml
#   stop   stop the node, keeping everything
#   down   delete the cluster
param([Parameter(Mandatory)][ValidateSet("up", "stop", "down")][string]$Action)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "lib.ps1")
$node = "mlops-control-plane"

switch ($Action) {
    "up" {
        $state = docker ps -a --filter "name=^$node$" --format "{{.State}}"
        if (-not $state) {
            New-Item -ItemType Directory -Force $script:LocalDir | Out-Null
            Invoke-Kind create cluster --config (Join-Path $script:RepoRoot "deploy\kind\cluster.yaml") --kubeconfig $script:Kubeconfig --wait 180s
        } elseif ($state -ne "running") {
            docker start $node | Out-Null
        }
        # Don't come back on its own every time Docker starts.
        docker update --restart=no $node | Out-Null
        Invoke-Kind export kubeconfig --name mlops --kubeconfig $script:Kubeconfig
        foreach ($attempt in 1..36) {
            try { $null = Invoke-Kubectl wait --for=condition=Ready "node/$node" --timeout=10s; break }
            catch { if ($attempt -eq 36) { throw }; Start-Sleep -Seconds 5 }
        }
        Write-Output "cluster up, kubeconfig: .local/kubeconfig.yaml"
    }
    "stop" { docker stop $node | Out-Null; Write-Output "cluster stopped" }
    "down" { Invoke-Kind delete cluster --name mlops; Write-Output "cluster deleted" }
}
