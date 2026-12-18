# Run several sequences x backends once each (no telemetry/reps: use bench.ps1 for the protocol),
# evaluate accuracy, and build tables + plots.
#   .\scripts\run_all_seqs.ps1                                   # synthetic seq 90, cpu + cuda
#   .\scripts\run_all_seqs.ps1 -Dataset kitti -Seqs 0,1,2,3,4,5,6,7,8,9,10 -Backends opencv,cpu1,cpuN,cuda
param(
  [ValidateSet("kitti", "synthetic", "euroc")][string]$Dataset = "synthetic",
  [string]$Root = "",
  [string[]]$Seqs = @(),
  [string[]]$Backends = @("cpu1", "cuda"),
  [int]$Frames = 0,
  [string]$Build = ""
)
$ErrorActionPreference = "Stop"
# "-File script.ps1 -Seqs 0,5" passes one string: split comma lists ourselves.
$Seqs = @($Seqs -split "," | Where-Object { $_ } | ForEach-Object { [int]$_ })
$Backends = @($Backends -split "," | Where-Object { $_ })
. "$PSScriptRoot\env.ps1"
Set-Location $VoRoot
if (-not $Build) { $Build = "build\$($env:VO_PRESET)" }
$exe = Join-Path $Build "vo_run.exe"
if (-not (Test-Path $exe)) { throw "$exe not found: run scripts\build.ps1 first" }
if (-not $Root) {
  $Root = switch ($Dataset) { "kitti" { $env:VO_KITTI_ROOT } "euroc" { $env:VO_EUROC_ROOT } default { $env:VO_SYNTH_ROOT } }
}
if ($Seqs.Count -eq 0) { $Seqs = if ($Dataset -eq "synthetic") { @(90) } else { @(0) } }
$py = Get-VoPython
$n = [Environment]::ProcessorCount
$map = @{
  "opencv" = @("--backend", "opencv"); "cpu1" = @("--backend", "cpu", "--threads", "1")
  "cpuN" = @("--backend", "cpu", "--threads", "$n"); "cuda" = @("--backend", "cuda")
  "cuda_mt" = @("--backend", "cuda", "--threads", "$n")
}
$outRoot = Join-Path $VoRoot ("results\run_all_{0}_{1}" -f $Dataset, (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Force $outRoot | Out-Null

foreach ($s in $Seqs) {
  foreach ($b in $Backends) {
    if (-not $map.ContainsKey($b)) { Write-Warning "unknown backend $b"; continue }
    $out = Join-Path $outRoot ("seq{0:D2}_{1}" -f $s, $b)
    $a = @("--dataset", $Dataset, "--root", $Root, "--seq", "$s", "--quiet", "--out", $out) + $map[$b]
    if ($Dataset -eq "euroc" -and $b -like "cuda*") { $a += @("--rectify", "cuda") }
    if ($Frames -gt 0) { $a += @("--frames", "$Frames") }
    Write-Host ">> seq $s $b"
    & $exe @a
    if ($LASTEXITCODE -ne 0) { Write-Warning "seq $s $b failed"; continue }
    if (Test-Path (Join-Path $out "traj_gt.txt")) {
      & $py scripts\eval_kitti.py --gt "$out\traj_gt.txt" --est "$out\traj_est.txt" --out $out --title "seq $s $b" | Out-Null
    }
  }
  $runs = Get-ChildItem $outRoot -Directory -Filter ("seq{0:D2}_*" -f $s) | ForEach-Object { $_.FullName }
  if ($runs) {
    & $py scripts\plot_traj.py @runs --out (Join-Path $outRoot ("traj_seq{0:D2}.png" -f $s)) --title "$Dataset seq $s"
    & $py scripts\plot_timings.py @runs --out (Join-Path $outRoot ("timings_seq{0:D2}.png" -f $s)) --title "$Dataset seq $s"
  }
}
& $py scripts\make_report_tables.py $outRoot
Write-Host "Results: $outRoot"
