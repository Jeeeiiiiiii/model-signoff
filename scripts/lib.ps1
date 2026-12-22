# Shared paths and helpers. Dot-source it.
$script:RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$script:LocalDir = Join-Path $script:RepoRoot ".local"
$script:Kubeconfig = Join-Path $script:LocalDir "kubeconfig.yaml"
$script:KindExe = Join-Path $env:LOCALAPPDATA "Programs\kind\kind.exe"

$script:ArgoWorkflowsVersion = "v4.0.15"
$script:ArgoCdVersion = "v3.5.7"

# Native tools print progress on stderr, which Windows PowerShell treats as an error.
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $ErrorActionPreference = "Continue"
    $output = & $Exe @Arguments 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed: $($output -join "`n")" }
    $output
}
function Invoke-Kind { Invoke-Native $script:KindExe $args }
function Invoke-Kubectl { Invoke-Native "kubectl" (@("--kubeconfig", $script:Kubeconfig) + $args) }
