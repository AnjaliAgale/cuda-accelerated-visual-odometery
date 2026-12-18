# Benchmark protocol runner (docs/BENCHMARK_PROTOCOL.md).
#   .\scripts\bench.ps1 -Root D:\data\kitti\dataset -Seqs 0,5,7 -Reps 5
#   .\scripts\bench.ps1 -Seqs 90 -Reps 3 -Frames 300        # Root defaults to VO_SYNTH_ROOT (.env)
# For every sequence and configuration it runs vo_run (warm-up + N reps), evaluates accuracy,
# logs GPU clocks/temperature/power/throttle reasons with nvidia-smi, then builds a report.
param(
  [string]$Root = "",
  [string[]]$Seqs = @("0"),
  [int]$Reps = 5,
  [int]$Frames = 0,
  [int]$Warmup = 50,
  [string]$Build = "build\win-release",
  [string[]]$Configs = @("opencv", "cpu1", "cpuN", "cuda", "cuda_mt", "cuda_features_only"),
  [switch]$AllowBattery
)
$ErrorActionPreference = "Stop"
# "-File bench.ps1 -Seqs 0,5" passes one string: split comma lists ourselves.
$Seqs = @($Seqs -split "," | Where-Object { $_ } | ForEach-Object { [int]$_ })
$Configs = @($Configs -split "," | Where-Object { $_ })
. "$PSScriptRoot\env.ps1"
if (-not $Root) { $Root = $env:VO_SYNTH_ROOT }
$repo = $VoRoot
Set-Location $repo
$exe = Join-Path $Build "vo_run.exe"
if (-not (Test-Path $exe)) { throw "$exe not found: build first (scripts\build.ps1)" }
$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

# --- conditions -------------------------------------------------------------------------------
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -ne 2 -and -not $AllowBattery) {
  throw "Laptop is on battery (BatteryStatus=$($battery.BatteryStatus)). Plug in AC power, or pass -AllowBattery."
}
$scheme = (powercfg /getactivescheme) -join " "
$threadsN = [Environment]::ProcessorCount
$sha = (git rev-parse --short HEAD 2>$null)
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outRoot = Join-Path $repo "results\bench_${stamp}_$sha"
New-Item -ItemType Directory -Force $outRoot | Out-Null

$env_ = [ordered]@{
  date = (Get-Date).ToString("s"); git_sha = $sha; power_scheme = $scheme
  ac_power = if ($battery) { $battery.BatteryStatus -eq 2 } else { $true }
  cpu_threads_logical = $threadsN
  nvidia_smi = (nvidia-smi --query-gpu=name,driver_version,vbios_version,power.limit,clocks.max.sm --format=csv,noheader 2>$null)
  os = (Get-CimInstance Win32_OperatingSystem).Caption + " " + (Get-CimInstance Win32_OperatingSystem).BuildNumber
}
$env_ | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $outRoot "env.json")

# --- GPU telemetry -----------------------------------------------------------------------------
$telemetry = Join-Path $outRoot "gpu_telemetry.csv"
$smi = Start-Process nvidia-smi -ArgumentList @(
  "--query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,utilization.gpu,clocks_event_reasons.active",
  "--format=csv", "-lms", "500", "-f", $telemetry) -PassThru -WindowStyle Hidden

$cfgArgs = @{
  "opencv"             = @("--backend", "opencv")
  "cpu1"               = @("--backend", "cpu", "--threads", "1")
  "cpuN"               = @("--backend", "cpu", "--threads", "$threadsN")
  "cuda"               = @("--backend", "cuda")
  "cuda_mt"            = @("--backend", "cuda", "--threads", "$threadsN")
  "cuda_features_only" = @("--backend", "cpu", "--features", "cuda")
}

try {
  foreach ($s in $Seqs) {
    foreach ($c in $Configs) {
      $name = "seq{0:D2}_{1}" -f $s, $c
      $out = Join-Path $outRoot $name
      $args_ = @("--root", $Root, "--seq", "$s", "--reps", "$Reps", "--warmup", "$Warmup", "--quiet", "--out", $out) + $cfgArgs[$c]
      if ($Frames -gt 0) { $args_ += @("--frames", "$Frames") }
      Write-Host ">> $name"
      $t0 = Get-Date
      & $exe @args_
      if ($LASTEXITCODE -ne 0) { Write-Warning "$name failed ($LASTEXITCODE)"; continue }
      "{0},{1}" -f $t0.ToString("o"), (Get-Date).ToString("o") | Set-Content (Join-Path $out "wallclock.txt")
      if (Test-Path (Join-Path $out "traj_gt.txt")) {
        & $py -I scripts\eval_kitti.py --gt (Join-Path $out "traj_gt.txt") --est (Join-Path $out "traj_est.txt") --out $out --title $name | Out-Null
      }
    }
  }
}
finally {
  Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
}

& $py -I scripts\make_report.py $outRoot
Write-Host "Results: $outRoot"
