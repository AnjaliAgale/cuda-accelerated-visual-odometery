# Live demo: run one sequence on the CPU and the GPU, print the comparison, save the trajectory
# and timing plots, and (unless -NoDashboard) open the web dashboard on the results.
#   .\scripts\demo.ps1                                   # synthetic seq 90 (no download needed)
#   .\scripts\demo.ps1 -Dataset kitti -Seq 7
param(
  [ValidateSet("kitti", "synthetic", "euroc")][string]$Dataset = "",
  [int]$Seq = -1,
  [int]$Frames = -1,
  [switch]$NoDashboard
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"
Set-Location $VoRoot
if (-not $Dataset) { $Dataset = $env:VO_DEFAULT_DATASET }
if ($Seq -lt 0) { $Seq = [int]$env:VO_DEFAULT_SEQ; if ($Dataset -eq "kitti" -and $Seq -eq 90) { $Seq = 7 } }
if ($Frames -lt 0) { $Frames = [int]$env:VO_DEFAULT_FRAMES }
$root = switch ($Dataset) { "kitti" { $env:VO_KITTI_ROOT } "euroc" { $env:VO_EUROC_ROOT } default { $env:VO_SYNTH_ROOT } }
$exe = "build\$($env:VO_PRESET)\vo_run.exe"
if (-not (Test-Path $exe)) { throw "$exe not found: run .\run.ps1 (or scripts\build.ps1) first" }
$py = Get-VoPython

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outRoot = Join-Path $VoRoot "results\demo_$stamp"
$runs = @()
$backends = @("cpu1")
if (Test-Path "build\$($env:VO_PRESET)\hello_cuda.exe") { $backends += "cuda" } else { Write-Warning "CPU-only build: skipping the CUDA run" }
foreach ($b in $backends) {
  $out = Join-Path $outRoot ("seq{0:D2}_{1}" -f $Seq, $b)
  $backend = if ($b -eq "cpu1") { "cpu" } else { "cuda" }
  $a = @("--dataset", $Dataset, "--root", $root, "--seq", "$Seq", "--backend", $backend, "--threads", "1", "--quiet", "--out", $out)
  if ($Frames -gt 0) { $a += @("--frames", "$Frames") }
  Write-Host "`n=== $b ===" -ForegroundColor Cyan
  & $exe @a
  if ($LASTEXITCODE -ne 0) { throw "vo_run $b failed" }
  if (Test-Path "$out\traj_gt.txt") { & $py scripts\eval_kitti.py --gt "$out\traj_gt.txt" --est "$out\traj_est.txt" --out $out --title $b | Out-Null }
  $runs += $out
}
& $py scripts\plot_traj.py @runs --out "$outRoot\trajectory.png" --title "$Dataset seq ${Seq}: CPU vs CUDA"
& $py scripts\plot_timings.py @runs --out "$outRoot\timings.png" --title "$Dataset seq ${Seq}: CPU vs CUDA"
& $py scripts\make_report_tables.py $outRoot | Out-Null
Get-Content "$outRoot\tables.md" | Write-Host
Write-Host "`nDemo results: $outRoot"
if (-not $NoDashboard) { & "$PSScriptRoot\dashboard.ps1" }
