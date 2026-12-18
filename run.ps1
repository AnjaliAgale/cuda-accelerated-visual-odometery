# One command: set up, build, test and run cuda-vo, then open the dashboard.
#
#   .\run.ps1                    # everything (first run downloads OpenCV/Eigen and pip packages)
#   .\run.ps1 -Quick             # build if needed, then straight to the dashboard (no tests, no demo run)
#   .\run.ps1 -SkipTests         # skip unit + regression tests
#   .\run.ps1 -SkipDemo          # skip the CPU-vs-CUDA demo run
#   .\run.ps1 -NoDashboard       # stop after the demo run
#   .\run.ps1 -Clean             # wipe the build folder first
#   .\run.ps1 -Dataset kitti -Seq 7 -Frames 0
#
# Live camera (path built in real time from a camera, no GPS; saved to results\live\...):
#   .\run.ps1 -Live              # build, then open the web app on its "Live camera" tab:
#                                #   choose  Laptop camera  or  Phone camera (Phone Link), press Start
# Desktop-window version of the same (no browser):
#   .\run.ps1 -LiveWindow                        # laptop camera
#   .\run.ps1 -LiveWindow -Phone                 # phone shared through Phone Link ("connected camera")
#   .\run.ps1 -LiveWindow -Url http://192.168.1.5:8080/video   # phone streaming over Wi-Fi
#   .\run.ps1 -LiveWindow -Video D:\videos\walk.mp4            # recorded clip at its real speed
#   .\run.ps1 -LiveWindow -Backend cpu1 -Fov 65                # other backend / lens field of view
#
# If scripts are blocked:  powershell -ExecutionPolicy Bypass -File .\run.ps1
#
# Steps:
#   1. .env (created from .env.example on first run) -> all paths and defaults
#   2. checks: Visual Studio 2022 C++ tools, NVIDIA driver, CUDA toolkit
#   3. Python venv + requirements.txt
#   4. C++ dependencies (OpenCV 4.10 prebuilt, Eigen 3.4) into VO_DEPS_DIR
#   5. configure + build (CMake preset, Ninja)
#   6. datasets: synthetic sequence (generated if missing), KITTI / EuRoC availability
#   7. unit tests (CUDA == CPU) and regression tests (accuracy gates)
#   8. demo run: CPU 1 thread vs CUDA, accuracy evaluation, plots, tables
#   9. dashboard (Overview, Live run, Live camera, Runs & compare, Feature viewer)
#   -Live skips 7-8 and opens the dashboard on the Live camera tab; -LiveWindow replaces 7-9
#   with the desktop window.
param(
  [string]$Dataset = "",
  [int]$Seq = -1,
  [int]$Frames = -1,
  [string]$Preset = "",
  [switch]$SkipTests,
  [switch]$SkipDemo,
  [switch]$NoDashboard,
  [switch]$Quick,
  [switch]$Clean,
  # live camera
  [switch]$Live,          # web app, Live camera tab
  [switch]$LiveWindow,    # desktop window
  [switch]$Phone,         # -LiveWindow: use the Phone Link camera
  [int]$Camera = -1,      # -LiveWindow: explicit camera index instead of laptop/phone by name
  [string]$Url = "",
  [string]$Video = "",
  [ValidateSet("cuda", "cpu", "cpu1")][string]$Backend = "cuda",
  [double]$Fov = 70
)
$ErrorActionPreference = "Stop"
$t0 = Get-Date
. "$PSScriptRoot\scripts\env.ps1"
Set-Location $VoRoot
if ($Preset) { $env:VO_PRESET = $Preset }
if (-not $env:VO_PRESET) { $env:VO_PRESET = "win-release" }
if ($Quick -or $Live) { $SkipTests = $true; $SkipDemo = $true }
if ($Live) { $NoDashboard = $false }

function Step([string]$m) { Write-Host "`n==> $m" -ForegroundColor Cyan }

# Number of KITTI-format sequences under $root that have calibration and left/right images.
function Get-SequenceCount([string]$root) {
  if (-not $root -or -not (Test-Path "$root\sequences")) { return 0 }
  @(Get-ChildItem "$root\sequences" -Directory | Where-Object {
      (Test-Path "$($_.FullName)\calib.txt") -and (Test-Path "$($_.FullName)\image_0\000000.png") -and
      (Test-Path "$($_.FullName)\image_1\000000.png") }).Count
}

# ---------------------------------------------------------------- 2. prerequisites
Step "Checking prerequisites"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
  throw "Visual Studio 2022 (or Build Tools) with 'Desktop development with C++' is required.`n  winget install Microsoft.VisualStudio.2022.BuildTools --override `"--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive`""
}
$hasGpu = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  $gpu = (nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>$null) | Select-Object -First 1
  if ($gpu) { $hasGpu = $true; Write-Host "GPU: $gpu" }
}
if (-not $hasGpu) { Write-Warning "No NVIDIA GPU/driver found: CUDA tests and runs will be skipped." }
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py -and -not (Test-Path ".venv\Scripts\python.exe")) { throw "Python 3.12+ is required (winget install Python.Python.3.13)" }

# ---------------------------------------------------------------- 3. python
Step "Python environment (.venv)"
if (-not (Test-Path ".venv\Scripts\python.exe")) { python -m venv .venv; if ($LASTEXITCODE) { throw "venv creation failed" } }
$stamp = ".venv\.requirements.stamp"
$reqHash = (Get-FileHash requirements.txt).Hash
if (-not (Test-Path $stamp) -or (Get-Content $stamp) -ne $reqHash) {
  & .venv\Scripts\python.exe -m pip install --upgrade pip -q
  & .venv\Scripts\python.exe -m pip install -r requirements.txt -q
  if ($LASTEXITCODE) { throw "pip install failed" }
  Set-Content $stamp $reqHash
} else { Write-Host "requirements already installed" }
$vpy = Join-Path $VoRoot ".venv\Scripts\python.exe"

# ---------------------------------------------------------------- 4. C++ dependencies
Step "C++ dependencies in $env:VO_DEPS_DIR"
if (-not (Test-Path "$env:VO_DEPS_DIR\opencv\build\x64\vc16\lib\OpenCVConfig.cmake") -or -not (Test-Path "$env:VO_DEPS_DIR\eigen\Eigen\Core")) {
  & "$VoRoot\scripts\setup_deps.ps1" -Deps $env:VO_DEPS_DIR
} else { Write-Host "OpenCV and Eigen present" }
Import-VoToolchain
if ($hasGpu -and -not (Get-Command nvcc.exe -ErrorAction SilentlyContinue)) {
  Write-Warning "No CUDA toolkit found (official CUDA 12.9, VO_CUDA_ROOT, or $env:VO_DEPS_DIR\cuda-conda): building the CPU-only preset."
  $env:VO_PRESET = "win-cpu-only"
}

# ---------------------------------------------------------------- 5. build
Step "Build ($env:VO_PRESET)"
$bin = "build\$env:VO_PRESET"
# A running live_demo.exe locks the file and the build cannot replace it.
$running = @(Get-CimInstance Win32_Process -Filter "Name='live_demo.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.ExecutablePath -like "$VoRoot\$bin\*" })
foreach ($p in $running) {
  $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($p.ParentProcessId)" -ErrorAction SilentlyContinue
  $parentAlive = [bool]($parent -and $parent.CommandLine -match 'server\.py')  # still a dashboard (ids get reused)
  if ($p.CommandLine -match '--stop-file\s+(\S+)' -and -not $parentAlive) {
    # Left over from a dashboard that was closed: headless, no window to close. Stop it the
    # way the dashboard would (its stop file), so it saves its path and frees the camera.
    $stopFile = $matches[1]
    Write-Host "Stopping a leftover live camera session (pid $($p.ProcessId), dashboard already closed); its path is saved."
    Set-Content -Path $stopFile -Value "stop" -ErrorAction SilentlyContinue
    Wait-Process -Id $p.ProcessId -Timeout 10 -ErrorAction SilentlyContinue
    if (Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue) {  # camera read stuck: force it
      Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }
  } else {
    throw "live_demo.exe is running (pid $($p.ProcessId)): close its window (press q) or stop it in the dashboard, then run this again."
  }
}
$buildArgs = @{ Preset = $env:VO_PRESET }
if ($Clean) { $buildArgs.Clean = $true }
& "$VoRoot\scripts\build.ps1" @buildArgs
foreach ($exe in @("vo_run", "live_demo", "viz_features")) {
  if (-not (Test-Path "$bin\$exe.exe")) { throw "$bin\$exe.exe was not built" }
}

# ---------------------------------------------------------------- 6. datasets (before tests: regression needs them)
Step "Datasets"
if (-not (Test-Path "$env:VO_SYNTH_ROOT\sequences\90\calib.txt")) {
  Write-Host "Generating the synthetic KITTI-format sequence 90 (300 frames) in $env:VO_SYNTH_ROOT ..."
  & $vpy scripts\make_synthetic.py --out $env:VO_SYNTH_ROOT --seq 90 --frames 300
  if ($LASTEXITCODE) { throw "synthetic data generation failed" }
} else { Write-Host "synthetic : $env:VO_SYNTH_ROOT (seq 90)" }
$kittiSeqs = Get-SequenceCount $env:VO_KITTI_ROOT
if ($kittiSeqs -gt 0) {
  $gt = @(Get-ChildItem "$env:VO_KITTI_ROOT\poses\*.txt" -ErrorAction SilentlyContinue).Count
  Write-Host "KITTI     : $env:VO_KITTI_ROOT ($kittiSeqs sequences with images, ground truth for $gt)"
} else {
  Write-Host "KITTI     : $env:VO_KITTI_ROOT (no images found - see docs/DATASETS.md)"
}
Write-Host ("EuRoC     : {0} {1}" -f $env:VO_EUROC_ROOT, $(if (Test-Path "$env:VO_EUROC_ROOT\mav0") { "(found)" } else { "(not downloaded)" }))
if (-not $Dataset) { $Dataset = $env:VO_DEFAULT_DATASET }
if ($Dataset -eq "kitti" -and $kittiSeqs -eq 0) {
  Write-Warning "Default dataset is KITTI but no KITTI images were found: the demo uses the synthetic sequence."
  $Dataset = "synthetic"
  if ($Seq -lt 0) { $Seq = 90 }
}

# ---------------------------------------------------------------- live camera mode
if ($LiveWindow) {
  Step "Live camera (desktop window): path built in real time (no GPS)"
  $out = Join-Path $VoRoot ("results\live\{0}_{1}" -f (Get-Date -Format "yyyyMMdd_HHmmss"), $Backend)
  $a = @("--backend", $Backend, "--fov", "$Fov", "--out", $out)
  if ($Video) {
    if (-not (Test-Path $Video)) { throw "video not found: $Video" }
    $a += @("--video", $Video, "--realtime"); $src = "video $Video"
  } elseif ($Url) {
    $a += @("--video", $Url); $src = "stream $Url"
  } elseif ($Camera -ge 0) {
    $a += @("--camera", "$Camera"); $src = "camera $Camera"
  } elseif ($Phone) {
    $a += "--phone"; $src = "phone camera (Phone Link)"
  } else {
    $a += "--laptop"; $src = "laptop camera"
  }
  & "$bin\live_demo.exe" --list-cameras | ForEach-Object { if ($_ -match '^@camera (\d+) (\S+) (.*)$') { Write-Host "  camera $($matches[1]) [$($matches[2])] $($matches[3])" } }
  Write-Host "Source: $src   backend: $Backend   FOV: $Fov deg"
  Write-Host "Move slowly forward or sideways, facing a detailed scene."
  Write-Host "Keys: g = switch GPU/CPU, r = reset, space = pause, s = screenshot, q = quit and save"
  & "$bin\live_demo.exe" @a
  if ($LASTEXITCODE) { throw "live_demo failed (exit $LASTEXITCODE): camera missing or in use by another app (see the message above)" }
  Write-Host "`nPath saved to $out (traj_est.txt, path.csv, path.png)" -ForegroundColor Green
  return
}

# ---------------------------------------------------------------- 7. tests
if (-not $SkipTests) {
  Step "Unit tests (CUDA == CPU, loaders, geometry)"
  ctest --test-dir $bin -L unit --output-on-failure
  if ($LASTEXITCODE) { throw "unit tests failed" }
  Step "Regression tests (accuracy gates, tests/regression/golden_metrics.json)"
  ctest --test-dir $bin -L regression --output-on-failure
  if ($LASTEXITCODE) { throw "regression tests failed" }
}

# ---------------------------------------------------------------- 8. demo run
if (-not $SkipDemo) {
  Step "Demo run: CPU vs CUDA ($Dataset)"
  $demo = @{ NoDashboard = $true; Dataset = $Dataset }
  if ($Seq -ge 0) { $demo.Seq = $Seq }
  if ($Frames -ge 0) { $demo.Frames = $Frames }
  & "$VoRoot\scripts\demo.ps1" @demo
}

Write-Host ("`nAll done in {0:N0} s." -f ((Get-Date) - $t0).TotalSeconds) -ForegroundColor Green
Write-Host @"

Next:
  Live camera in the web app        : .\run.ps1 -Live            (Laptop camera or Phone camera via Phone Link)
  Live camera, desktop window       : .\run.ps1 -LiveWindow      (add -Phone for the Phone Link camera)
  Stereo replay demo                : $bin\live_demo.exe --root $env:VO_KITTI_ROOT --seq 7
  Dashboard only                    : .\run.ps1 -Quick
"@

# ---------------------------------------------------------------- 9. dashboard
if (-not $NoDashboard) {
  $port = if ($env:VO_DASHBOARD_PORT) { [int]$env:VO_DASHBOARD_PORT } else { 8765 }
  $hostName = if ($env:VO_DASHBOARD_HOST) { $env:VO_DASHBOARD_HOST } else { "127.0.0.1" }
  $tab = if ($Live) { "camera" } else { "" }
  if ($Live) {
    Write-Host "`nCameras Windows reports:"
    & "$bin\live_demo.exe" --list-cameras | ForEach-Object {
      if ($_ -match '^@camera (\d+) (\S+) (.*)$') { Write-Host "  [$($matches[2])] $($matches[3])" } else { Write-Host "  $_" }
    }
  }
  if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
    Write-Warning "A dashboard is already running on port ${port}: opening it. If it was started before this update, stop it (Ctrl+C in its window) and run this again so the new server code is loaded."
    Start-Process ("http://${hostName}:$port/" + $(if ($tab) { "#$tab" } else { "" }))
  } else {
    Step ("Dashboard" + $(if ($Live) { ": Live camera tab" } else { "" }) + " (Ctrl+C to stop)")
    $d = @{}
    if ($tab) { $d.Tab = $tab }
    & "$VoRoot\scripts\dashboard.ps1" @d
  }
}
