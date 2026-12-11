param([Parameter(Mandatory)][string]$SourceProject)

$ErrorActionPreference = 'Stop'
$Project = Split-Path $PSScriptRoot -Parent
$Expected = '70906a241fcaae3dd756e2bbdf7b9121f64067925e255695b6022466f8d91775'
$Source = Join-Path (Resolve-Path -LiteralPath $SourceProject).Path 'artifacts/onco-transition-v1'
$Target = Join-Path $Project 'artifacts/onco-transition-v1'
$Assets = @('transition-ft.pt','evaluation.json','background.json','splits.json')

foreach ($Name in $Assets) {
    if (-not (Test-Path -LiteralPath (Join-Path $Source $Name) -PathType Leaf)) {
        throw "Required private asset missing: $Name"
    }
}
if ((Get-FileHash -LiteralPath (Join-Path $Source 'transition-ft.pt') -Algorithm SHA256).Hash -ne $Expected) {
    throw 'Source checkpoint SHA-256 mismatch.'
}
$Evaluation = Get-Content -LiteralPath (Join-Path $Source 'evaluation.json') -Raw | ConvertFrom-Json
if ($Evaluation.checkpoint_sha256 -ne $Expected -or
    (Get-FileHash -LiteralPath (Join-Path $Source 'splits.json') -Algorithm SHA256).Hash -ne $Evaluation.split_sha256) {
    throw 'Source evaluation and split do not match the frozen model.'
}

foreach ($Name in $Assets) {
    $From = Join-Path $Source $Name
    $To = Join-Path $Target $Name
    if ((Test-Path -LiteralPath $To) -and
        (Get-FileHash -LiteralPath $From -Algorithm SHA256).Hash -ne (Get-FileHash -LiteralPath $To -Algorithm SHA256).Hash) {
        throw "Existing $Name differs. No conflicting asset will be overwritten."
    }
}
New-Item -Path $Target -ItemType Directory -Force | Out-Null
foreach ($Name in $Assets) {
    $To = Join-Path $Target $Name
    if (-not (Test-Path -LiteralPath $To)) {
        Copy-Item -LiteralPath (Join-Path $Source $Name) -Destination $To
    }
}
Write-Host "Verified frozen checkpoint $Expected"
