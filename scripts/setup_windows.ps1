# Run once from PowerShell:  powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# Keeps the venv, pip cache and torch cache inside the project folder.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force "$root\.cache\pip","$root\.cache\torch","$root\.cache\tmp","$root\data","$root\weights" | Out-Null

# These apply to this terminal session only
$env:PIP_CACHE_DIR="$root\.cache\pip"; $env:TORCH_HOME="$root\.cache\torch"
$env:TMP="$root\.cache\tmp"; $env:TEMP="$root\.cache\tmp"

# Venv inside the project
python -m venv "$root\.venv"
& "$root\.venv\Scripts\python.exe" -m pip install --upgrade pip
# CPU-only torch is enough for tracking dev/eval (small download). Training happens on Colab.
& "$root\.venv\Scripts\pip.exe" install torch torchvision --index-url https://download.pytorch.org/whl/cpu
& "$root\.venv\Scripts\pip.exe" install ultralytics opencv-python numpy scipy motmetrics onnx onnxruntime evo
Write-Host "Done. Activate with: $root\.venv\Scripts\Activate.ps1"
