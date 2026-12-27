$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
Set-Location $root

$env:TEMP = "D:\CyberShield_Temp"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:JOBLIB_TEMP_FOLDER = $env:TEMP
$env:PIP_CACHE_DIR = "D:\CyberShield_Cache\pip"
$env:TORCH_HOME = "D:\CyberShield_Cache\torch"
$env:HF_HOME = "D:\CyberShield_Cache\huggingface"
$env:npm_config_cache = "D:\CyberShield_Cache\npm"
$env:PYTHONDONTWRITEBYTECODE = "1"

New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null

function Test-Endpoint {
    param([string]$Url)

    try {
        $r = Invoke-WebRequest -Uri $Url `
            -UseBasicParsing -TimeoutSec 3

        return ($r.StatusCode -eq 200)
    }
    catch {
        return $false
    }
}

function Wait-Endpoint {
    param(
        [string]$Url,
        [int]$Timeout = 120
    )

    $timer = [Diagnostics.Stopwatch]::StartNew()

    while ($timer.Elapsed.TotalSeconds -lt $Timeout) {
        if (Test-Endpoint $Url) {
            return
        }

        Start-Sleep -Seconds 1
    }

    throw "Server readiness timeout: $Url"
}

$python = Join-Path $root "backend\.venv\Scripts\python.exe"
$frontend = Join-Path $root "frontend"

if (!(Test-Path $python)) {
    throw "Python environment missing"
}

if (!(Test-Path "$frontend\node_modules\.bin\vite.cmd")) {
    throw "Frontend dependencies missing"
}

$npm = (Get-Command npm.cmd -ErrorAction Stop).Source

$ports = @(Get-NetTCPConnection `
    -LocalPort 8000,5174 `
    -State Listen `
    -ErrorAction SilentlyContinue)

if ($ports.Count -gt 0) {
    $ports | Format-Table LocalPort, OwningProcess
    throw "Stop existing servers before starting."
}

Write-Host "Starting backend..." -ForegroundColor Cyan

Start-Process -FilePath $python `
    -WorkingDirectory "$root\backend" `
    -ArgumentList @(
        "-B", "-m", "uvicorn",
        "app.main:app",
        "--host", "127.0.0.1",
        "--port", "8000"
    )

Wait-Endpoint "http://127.0.0.1:8000/api/v1/health/ready"

Write-Host "BACKEND READY: PASS" -ForegroundColor Green

Write-Host "Starting frontend..." -ForegroundColor Cyan

Start-Process -FilePath $npm `
    -WorkingDirectory $frontend `
    -ArgumentList @(
        "run", "dev", "--",
        "--host", "127.0.0.1",
        "--port", "5174",
        "--strictPort"
    )

Wait-Endpoint "http://127.0.0.1:5174"

Write-Host "FRONTEND READY: PASS" -ForegroundColor Green

Start-Process "http://127.0.0.1:5174"

Write-Host ""
Write-Host "CYBER SHIELD AI STARTED" -ForegroundColor Green
Write-Host "Backend:  http://127.0.0.1:8000"
Write-Host "Frontend: http://127.0.0.1:5174"
