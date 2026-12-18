# Run the CUDA unit tests under compute-sanitizer (memcheck, racecheck, initcheck, synccheck).
# compute-sanitizer ships with the official CUDA Toolkit (not with the conda fallback toolkit).
#   .\scripts\sanitize.ps1
#   .\scripts\sanitize.ps1 -Tools memcheck -Filter "CudaTest.*"
param(
  [string[]]$Tools = @("memcheck", "racecheck", "initcheck", "synccheck"),
  [string]$Filter = "Cuda*:Rectify.Cuda*"
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"
Set-Location $VoRoot
Import-VoToolchain
$cs = Get-Command compute-sanitizer.exe -ErrorAction SilentlyContinue
if (-not $cs) {
  $hit = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Recurse -Filter compute-sanitizer.exe -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($hit) { $cs = $hit.FullName } else { throw "compute-sanitizer not found: install the official CUDA Toolkit 12.9" }
} else { $cs = $cs.Source }
$tests = "build\$($env:VO_PRESET)\vo_unit_tests.exe"
$fail = 0
foreach ($t in $Tools) {
  Write-Host "=== compute-sanitizer --tool $t ===" -ForegroundColor Cyan
  & $cs --tool $t --error-exitcode 1 $tests "--gtest_filter=$Filter"
  if ($LASTEXITCODE -ne 0) { Write-Warning "$t reported errors"; $fail++ }
}
if ($fail) { throw "$fail sanitizer tool(s) reported errors" }
Write-Host "All sanitizer checks clean."
