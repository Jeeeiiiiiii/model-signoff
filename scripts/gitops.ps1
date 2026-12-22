# GitOps for promotions: a lab Git server, Argo CD, and the `promotions` application.
#
#   scripts/gitops.ps1                         set everything up and publish promotions/
#   scripts/gitops.ps1 -Publish -Message "…"   only publish promotions/ (what merging an approved PR does)
#
# The lab Git repo lives in .local/gitops/signoff-gitops.git and is served to the cluster by a small
# container on the kind network, standing in for GitHub until this project has a remote.
param([switch]$Publish, [string]$Message = "Publish promotions")
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "lib.ps1")
$gitops = Join-Path $script:LocalDir "gitops"
$bare = Join-Path $gitops "signoff-gitops.git"
$work = Join-Path $gitops "work"
function Invoke-Git { Invoke-Native git (@("-C", $work, "-c", "core.autocrlf=false", "-c", "user.name=Steven Carreon",
        "-c", "user.email=82487395+Jeeeiiiiiii@users.noreply.github.com") + $args) }

# ---- the lab repo, and publishing promotions/ into it -------------------------------------------
New-Item -ItemType Directory -Force $gitops | Out-Null
if (-not (Test-Path $bare)) {
    $null = Invoke-Native git @("-c", "core.autocrlf=false", "init", "-q", "--bare", "-b", "main", $bare)
    $null = Invoke-Native git @("-c", "core.autocrlf=false", "clone", "-q", $bare, $work)
}
$dest = Join-Path $work "promotions"
New-Item -ItemType Directory -Force $dest | Out-Null
Get-ChildItem $dest -Filter *.yaml | Remove-Item
Copy-Item (Join-Path $script:RepoRoot "gitops\promotions\job.yaml") $dest
$files = Get-ChildItem (Join-Path $script:RepoRoot "promotions") -Filter *.yaml
$files | ForEach-Object { Copy-Item $_.FullName $dest }
$kustomization = (Get-Content (Join-Path $script:RepoRoot "gitops\promotions\kustomization.yaml") -Raw) `
    -replace "files: \[\][^\n]*", ("files: [" + (($files | ForEach-Object { $_.Name }) -join ", ") + "]")
[IO.File]::WriteAllText((Join-Path $dest "kustomization.yaml"), $kustomization.Replace("`r`n", "`n"))
$null = Invoke-Git add -A
$changed = git -C $work status --porcelain
if ($changed) {
    $null = Invoke-Git commit -q -m $Message
    $null = Invoke-Git push -q origin main
    Write-Output "published: $(git -C $work log -1 --format='%h %s')"
} else { Write-Output "promotions unchanged" }
if ($Publish) { return }

# ---- the Git server container -------------------------------------------------------------------
$server = docker ps -a --filter "name=^signoff-git$" --format "{{.State}}"
if (-not $server) {
    $null = Invoke-Native docker @("build", "-q", "-t", "signoff-git-server:dev", (Join-Path $script:RepoRoot "deploy\kind\git-server"))
    $null = Invoke-Native docker @("run", "-d", "--name", "signoff-git", "--network", "kind", "--restart=no",
        "-v", "${bare}:/srv/signoff-gitops.git:ro", "signoff-git-server:dev")
} elseif ($server -ne "running") { $null = Invoke-Native docker @("start", "signoff-git") }

# ---- Argo CD ------------------------------------------------------------------------------------
if (-not (kubectl --kubeconfig $script:Kubeconfig get namespace argocd --ignore-not-found 2>$null)) {
    $null = Invoke-Kubectl create namespace argocd
}
$null = Invoke-Kubectl apply --server-side --force-conflicts -n argocd -f "https://raw.githubusercontent.com/argoproj/argo-cd/$script:ArgoCdVersion/manifests/install.yaml"
# Not needed here: SSO and notifications. Saves ~200 MB.
$null = Invoke-Kubectl -n argocd scale deployment argocd-dex-server argocd-notifications-controller --replicas=0
$null = Invoke-Kubectl -n argocd patch configmap argocd-cm --type merge --patch-file deploy/argocd/argocd-cm.patch.yaml
$null = Invoke-Kubectl -n argocd rollout restart deployment/argocd-repo-server statefulset/argocd-application-controller
$null = Invoke-Kubectl -n argocd rollout status deployment/argocd-repo-server --timeout=300s
$null = Invoke-Kubectl -n argocd rollout status statefulset/argocd-application-controller --timeout=300s
$null = Invoke-Kubectl apply -f deploy/argocd/application.yaml
Write-Output "Argo CD is watching promotions/ in the lab repo"
