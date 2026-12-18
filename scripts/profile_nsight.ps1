# Nsight Systems timeline and Nsight Compute per-kernel reports for the CUDA pipeline (Tier 2).
# Needs the official CUDA Toolkit 12.9 (it ships nsys and ncu) and, for ncu, "Allow access to GPU
# performance counters to all users" in the NVIDIA Control Panel (else ERR_NVGPUCTRPERM).
#   .\scripts\profile_nsight.ps1                 # both tools, synthetic seq 90, 100 frames
#   .\scripts\profile_nsight.ps1 -Tool nsys -Frames 300
param(
  [ValidateSet("both", "nsys", "ncu")][string]$Tool = "both",
  [string]$Dataset = "synthetic",
  [int]$Seq = 90,
  [int]$Frames = 100
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"
Set-Location $VoRoot
$exe = Resolve-Path "build\$($env:VO_PRESET)\vo_run.exe"
$root = if ($Dataset -eq "kitti") { $env:VO_KITTI_ROOT } else { $env:VO_SYNTH_ROOT }
$outDir = Join-Path $VoRoot "docs\report\profiles"
New-Item -ItemType Directory -Force $outDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runArgs = @("--dataset", $Dataset, "--root", $root, "--seq", "$Seq", "--frames", "$Frames", "--warmup", "10",
             "--backend", "cuda", "--quiet", "--out", (Join-Path $env:TEMP "vo_profile_run"))

function Find-Tool([string]$name, [string]$pattern) {
  $c = Get-Command $name -ErrorAction SilentlyContinue
  if ($c) { return $c.Source }
  $hit = Get-ChildItem "C:\Program Files\NVIDIA Corporation" -Recurse -Filter $name -ErrorAction SilentlyContinue |
         Where-Object { $_.FullName -like $pattern } | Sort-Object FullName -Descending | Select-Object -First 1
  if ($hit) { return $hit.FullName }
  return $null
}

if ($Tool -in "both", "nsys") {
  $nsys = Find-Tool "nsys.exe" "*Nsight Systems*"
  if (-not $nsys) { Write-Warning "nsys.exe not found: install the official CUDA Toolkit 12.9 (includes Nsight Systems)." }
  else {
    $rep = Join-Path $outDir "nsys_${Dataset}${Seq}_$stamp"
    & $nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true --force-overwrite=true -o $rep $exe @runArgs
    & $nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv -o $rep "$rep.nsys-rep"
    Write-Host "Nsight Systems report: $rep.nsys-rep (open in nsys-ui)"
  }
}
if ($Tool -in "both", "ncu") {
  $ncu = Find-Tool "ncu.bat" "*Nsight Compute*"
  if (-not $ncu) { $ncu = Find-Tool "ncu.exe" "*Nsight Compute*" }
  if (-not $ncu) { Write-Warning "ncu not found: install the official CUDA Toolkit 12.9 (includes Nsight Compute)." }
  else {
    $rep = Join-Path $outDir "ncu_${Dataset}${Seq}_$stamp"
    # Profile each kernel a few times (skip warm-up launches), full section set incl. roofline.
    $ncuArgs = @("--set", "full", "--launch-skip", "200", "--launch-count", "40", "--force-overwrite", "-o", $rep)
    & $ncu @ncuArgs $exe @runArgs
    if ($LASTEXITCODE -ne 0) { Write-Warning "ncu failed: check the GPU performance-counter permission (ERR_NVGPUCTRPERM)." }
    else { Write-Host "Nsight Compute report: $rep.ncu-rep (open in ncu-ui)" }
  }
}
