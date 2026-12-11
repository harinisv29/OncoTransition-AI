param([string]$Python = "py")

$ErrorActionPreference = 'Stop'
$Project = Split-Path $PSScriptRoot -Parent
Push-Location $Project
try {
    if (-not (Test-Path '.\.venv\Scripts\python.exe')) {
        if ($Python -eq 'py') {
            & $Python -3.11 -m venv .venv
        } else {
            & $Python -m venv .venv
        }
        if ($LASTEXITCODE) { throw 'Python environment creation failed.' }
    }

    $VenvPython = '.\.venv\Scripts\python.exe'
    & $VenvPython -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 11))'
    if ($LASTEXITCODE) { throw 'Use a Python 3.11 virtual environment.' }

    & $VenvPython -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
    if ($LASTEXITCODE) { throw 'PyTorch installation failed.' }
    & $VenvPython -m pip install -r .\requirements-release.txt
    if ($LASTEXITCODE) { throw 'Python dependency installation failed.' }

    & npm.cmd ci
    if ($LASTEXITCODE) { throw 'npm dependency installation failed.' }
    & npm.cmd run build
    if ($LASTEXITCODE) { throw 'Frontend build failed.' }
} finally {
    Pop-Location
}
