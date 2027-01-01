param(
    [switch]$Silent,
    [switch]$CpuOnly,
    [switch]$SkipMeshDump,
    [string]$RlPath = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  RL Freestyle Bot Training Kit - Windows Automated Setup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Ensure Python 3.12 (prefer uv for fast, reliable venv creation)
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$pyCmd = $null

if (-not $uvCmd) {
    $py312 = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
    if ($LASTEXITCODE -eq 0 -and $py312) {
        $pyCmd = $py312.Trim()
    } else {
        Write-Host "[1/5] Installing uv (fast Python environment manager)..." -ForegroundColor Yellow
        try {
            irm https://astral.sh/uv/install.ps1 | iex
            $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
            $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
        } catch {
            Write-Host "uv install failed; trying winget for Python 3.12..." -ForegroundColor Yellow
            winget install --id Python.Python.3.12 -e --silent --accept-package-agreements --accept-source-agreements
            $pyCmd = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null).Trim()
        }
    }
}

# 2. Create .venv
$venvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "[2/5] Creating Python 3.12 virtual environment (.venv)..." -ForegroundColor Yellow
    if ($uvCmd) {
        & uv venv --python 3.12 .venv
    } elseif ($pyCmd) {
        & $pyCmd -m venv .venv
    } else {
        throw "Could not find or install Python 3.12. Install Python 3.12 from python.org and re-run setup."
    }
} else {
    Write-Host "[2/5] Using existing .venv" -ForegroundColor Green
}

function Install-Pkgs {
    param([string[]]$PipArgs)
    if ($uvCmd) {
        & uv pip install --python $venvPy @PipArgs
    } else {
        & $venvPy -m pip install @PipArgs
    }
}

# 3. Install PyTorch (CUDA 12.4 for RTX 4070 / NVIDIA GPUs by default)
Write-Host "[3/5] Installing PyTorch..." -ForegroundColor Yellow
if ($CpuOnly) {
    Install-Pkgs @("torch", "--index-url", "https://download.pytorch.org/whl/cpu")
} else {
    Install-Pkgs @("torch", "--index-url", "https://download.pytorch.org/whl/cu124")
}

# 4. Install RLGym v2, RocketSim, rlgym-ppo, RLBot v5, PyYAML, pytest
Write-Host "[4/5] Installing RLGym v2, RocketSim, rlgym-ppo, and RLBot v5..." -ForegroundColor Yellow
Install-Pkgs @("-r", "requirements.txt")

# Verify CUDA
& $venvPy -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# 5. Dump RocketSim collision meshes from user's Rocket League install
if (-not $SkipMeshDump) {
    Write-Host "[5/5] Checking/dumping RocketSim collision meshes from Rocket League..." -ForegroundColor Yellow
    $dumpArgs = @("scripts\dump_meshes.py")
    if ($Silent) { $dumpArgs += "--silent" }
    if ($RlPath -ne "") { $dumpArgs += @("--rl-path", $RlPath) }
    & $venvPy @dumpArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "WARNING: Mesh dump did not complete (Rocket League may be running or in a custom folder)." -ForegroundColor Yellow
        Write-Host "Close Rocket League and run: .venv\Scripts\python.exe scripts\dump_meshes.py --rl-path <Your RL Folder>" -ForegroundColor Yellow
    }
} else {
    Write-Host "[5/5] Skipping mesh dump (-SkipMeshDump set)." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  Setup complete! Double-click Start.bat to launch the kit." -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
if (-not $Silent) {
    Read-Host "Press Enter to exit"
}
