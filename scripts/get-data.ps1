# Downloads the UCI "Default of credit card clients" dataset (CC BY 4.0, no login).
# PowerShell, because Python's TLS is blocked on some corporate machines.
$ErrorActionPreference = "Stop"
$raw = Join-Path $PSScriptRoot "..\data\raw"
New-Item -ItemType Directory -Force $raw | Out-Null
$zip = Join-Path $raw "uci-credit.zip"
$ProgressPreference = "SilentlyContinue"
Invoke-WebRequest -UseBasicParsing -Uri "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip" -OutFile $zip
$expected = "56C885F84457F6680F8438F02BFCDAC9579323D8A94465EE5F26E32BAA727602"
$actual = (Get-FileHash $zip -Algorithm SHA256).Hash
if ($actual -ne $expected) { throw "Unexpected download: SHA-256 $actual, expected $expected" }
Expand-Archive -Force $zip $raw
Write-Host "Dataset ready in $raw"
