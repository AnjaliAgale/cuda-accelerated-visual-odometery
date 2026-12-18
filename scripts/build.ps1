# Configure + build + (optionally) test from any PowerShell: loads .env and the MSVC x64
# environment from Visual Studio 2022 itself, so no "Developer PowerShell" is needed.
#   .\scripts\build.ps1                       # preset from .env (default win-release)
#   .\scripts\build.ps1 -Preset win-debug -Test
param(
  [string]$Preset = "",
  [switch]$Test,
  [switch]$Clean
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"
Set-Location $VoRoot
if (-not $Preset) { $Preset = if ($env:VO_PRESET) { $env:VO_PRESET } else { "win-release" } }

Import-VoToolchain

if ($Clean -and (Test-Path "build\$Preset")) { Remove-Item -Recurse -Force "build\$Preset" }
cmake --preset $Preset "-DVO_DEPS_DIR=$($env:VO_DEPS_DIR -replace '\\','/')"
if ($LASTEXITCODE -ne 0) { throw "configure failed" }
cmake --build --preset $Preset
if ($LASTEXITCODE -ne 0) { throw "build failed" }
if ($Test) {
  ctest --test-dir "build\$Preset" -L unit --output-on-failure
  if ($LASTEXITCODE -ne 0) { throw "unit tests failed" }
}
