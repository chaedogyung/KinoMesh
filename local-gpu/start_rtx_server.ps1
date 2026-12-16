$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ScriptDir ".venv"
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "=== KinoMesh Local RTX 5060 GPU AI Video & Face-Swap Server ===" -ForegroundColor Cyan

if (-not (Test-Path $PythonExe)) {
  Write-Host "[1/4] Creating Python virtual environment..." -ForegroundColor Yellow
  $SysPy = Get-Command py -ErrorAction SilentlyContinue
  if ($SysPy) {
    & py -3.11 -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { & py -m venv $VenvDir }
  } else {
    & python -m venv $VenvDir
  }
  if (-not (Test-Path $PythonExe)) {
    Write-Host "Python이 설치되어 있지 않습니다. 먼저 아래 명령어로 Python 3.11을 설치한 뒤 PowerShell을 다시 열어 실행해 주세요:" -ForegroundColor Red
    Write-Host "  winget install -e --id Python.Python.3.11" -ForegroundColor White
    exit 1
  }
}

Write-Host "[2/4] Checking PyTorch CUDA (RTX 5060 Blackwell cu128)..." -ForegroundColor Yellow
$CudaCheck = & $PythonExe -c "import torch; print('OK' if torch.cuda.is_available() else 'NO_CUDA')" 2>$null
if ($CudaCheck -ne "OK") {
  Write-Host "Installing PyTorch with CUDA 12.8 support for RTX 5060..." -ForegroundColor Yellow
  & $PythonExe -m pip install --upgrade pip
  & $PythonExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
}

Write-Host "[3/4] Installing GPU dependencies (Diffusers LTX-Video + InsightFace + DirectML/RTX)..." -ForegroundColor Yellow
& $PythonExe -m pip install -r (Join-Path $ScriptDir "requirements.txt")
# Ensure CPU-only onnxruntime does not shadow onnxruntime-directml (RTX GPU)
& $PythonExe -m pip uninstall -y onnxruntime 2>$null
& $PythonExe -m pip install --force-reinstall --no-deps onnxruntime-directml

# Load HF_TOKEN from project root .env if present
$RootEnv = Join-Path (Split-Path -Parent $ScriptDir) ".env"
if (Test-Path $RootEnv) {
  Get-Content $RootEnv | ForEach-Object {
    if ($_ -match '^HF_TOKEN=(.+)$') {
      $env:HF_TOKEN = $Matches[1].Trim()
    }
  }
}

Write-Host "[4/4] Starting Local GPU Server on http://127.0.0.1:8765 ..." -ForegroundColor Green
& $PythonExe (Join-Path $ScriptDir "local_faceswap_server.py")
