# One-time setup of the ZeroSep environment on Windows (NVIDIA GPU).
# Run from anywhere inside the repo:
#     powershell -ExecutionPolicy Bypass -File scripts\setup_zerosep.ps1
# It is safe to run again: finished steps are skipped or repeated harmlessly.
# Creates .venv-zs (Python 3.11) and ZeroSep\ in the repo root; downloads ~5-6 GB in total.

$ErrorActionPreference = "Stop"
$Repo = Split-Path $PSScriptRoot -Parent
Set-Location $Repo
$Venv = Join-Path $Repo ".venv-zs"
$Py = Join-Path $Venv "Scripts\python.exe"
$ZeroSepCommit = "edda4baa37feeeed9f8fdf5ed4b1902d2c30c427"   # the commit of the verified pilot

function Step($n, $text) { Write-Host ""; Write-Host "[$n/7] $text" -ForegroundColor Cyan }
# Simple function on purpose: $args passes "-m", "--quiet" etc. through to the program unchanged.
# (Arguments are passed as an array: with a single argument "$exe, $rest = $args" would make $rest a
#  string, and splatting a string passes only its first character.)
function Run {
    $exe = $args[0]
    $rest = @()
    if ($args.Count -gt 1) { $rest = @($args[1..($args.Count - 1)]) }
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): $($args -join ' ')" }
}

# ---- 0. folder check: long or non-English paths break the PyTorch install on Windows
if ($Repo.Length -gt 60 -or $Repo -match '[^\x00-\x7F]') {
    Write-Host "This repo is in a long or non-English path:" -ForegroundColor Yellow
    Write-Host "    $Repo" -ForegroundColor Yellow
    Write-Host "PyTorch may fail to install here (Windows 260-character path limit). Recommended:" -ForegroundColor Yellow
    Write-Host "    mkdir C:\zs; cd C:\zs; git clone https://github.com/shaytoledo/adaptive-step-audio-denoising.git" -ForegroundColor Yellow
    Write-Host "and run this script from C:\zs\adaptive-step-audio-denoising." -ForegroundColor Yellow
    $a = Read-Host "Continue here anyway? (y/N)"
    if ($a -ne "y") { exit 1 }
}

Step 1 "Python 3.11"
$ErrorActionPreference = "Continue"
& py -3.11 --version 2>&1 | Out-Host
$pyOk = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"
if (-not $pyOk) {
    Write-Host "Python 3.11 is not installed. Install it with:" -ForegroundColor Yellow
    Write-Host "    winget install Python.Python.3.11" -ForegroundColor Yellow
    Write-Host "then close and reopen PowerShell and run this script again." -ForegroundColor Yellow
    exit 1
}

Step 2 "Virtual environment .venv-zs"
if (-not (Test-Path $Py)) { Run py -3.11 -m venv $Venv }
Run $Py -m pip install --upgrade pip --quiet

Step 3 "ZeroSep code (GitHub, pinned commit)"
if (-not (Test-Path (Join-Path $Repo "ZeroSep\code\separate.py"))) {
    Run git clone https://github.com/WikiChao/ZeroSep.git ZeroSep
}
Run git -C ZeroSep checkout --quiet $ZeroSepCommit

Step 4 "PyTorch 2.6 with CUDA 12.4 (~2.5 GB, takes a while)"
Run $Py -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

Step 5 "ZeroSep and metrics packages"
Run $Py -m pip install -r requirements-zerosep.txt
Run $Py -m pip install --no-deps laion_clap==1.1.7

Step 6 "GPU check"
& $Py -c "import torch; ok=torch.cuda.is_available(); print('CUDA available:', ok); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none'); import sys; sys.exit(0 if ok else 3)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "PyTorch does not see the NVIDIA GPU. Update the NVIDIA driver (GeForce Experience / nvidia.com)," -ForegroundColor Yellow
    Write-Host "restart, and run this script again. Without the GPU ZeroSep runs on the CPU and is very slow." -ForegroundColor Yellow
    exit 1
}

Step 7 "Runner self-test (no model needed)"
Run $Py tests\test_run_sep.py
Run $Py scripts\run_sep.py --dry-run --ids mix_001

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Pilot (same as Daniel's; first run downloads AudioLDM-S ~1-2 GB and the CLAP checkpoint ~2 GB):"
Write-Host "    .venv-zs\Scripts\python.exe scripts\run_sep.py --outputs outputs\pilot --ids mix_001 --steps 10 20 30 40 50 --seeds 0"
Write-Host "    .venv-zs\Scripts\python.exe evaluation\evaluate.py --outputs outputs\pilot --baseline steps50_seed0"
