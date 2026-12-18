# Downloads the prebuilt C++ dependencies into VO_DEPS_DIR from .env (no admin rights needed):
#   - OpenCV 4.10.0 official Windows build (x64, vc16 = compatible with VS 2022), CPU-only
#   - Eigen 3.4.0 headers
# GoogleTest is fetched by CMake (FetchContent) at configure time.
# Alternative: vcpkg manifest mode (vcpkg.json) with the "vcpkg-release" preset.
param([string]$Deps = "")
. "$PSScriptRoot\env.ps1"
if (-not $Deps) { $Deps = $env:VO_DEPS_DIR }
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
New-Item -ItemType Directory -Force $Deps | Out-Null

$opencvVer = "4.10.0"
if (-not (Test-Path "$Deps\opencv\build\OpenCVConfig.cmake")) {
  $sfx = "$Deps\opencv-$opencvVer-windows.exe"
  if (-not (Test-Path $sfx)) {
    Write-Host "Downloading OpenCV $opencvVer ..."
    Invoke-WebRequest "https://github.com/opencv/opencv/releases/download/$opencvVer/opencv-$opencvVer-windows.exe" -OutFile $sfx
  }
  Write-Host "Extracting OpenCV (self-extracting 7z archive) ..."
  $p = Start-Process -FilePath $sfx -ArgumentList "-o`"$Deps`"", "-y" -Wait -PassThru -NoNewWindow
  if ($p.ExitCode -ne 0) { throw "OpenCV extraction failed ($($p.ExitCode))" }
  Remove-Item $sfx
}
Write-Host "OpenCV: $Deps\opencv\build"

if (-not (Test-Path "$Deps\eigen\Eigen\Core")) {
  $zip = "$Deps\eigen-3.4.0.zip"
  Write-Host "Downloading Eigen 3.4.0 ..."
  Invoke-WebRequest "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip" -OutFile $zip
  Expand-Archive $zip -DestinationPath $Deps -Force
  if (Test-Path "$Deps\eigen") { Remove-Item -Recurse -Force "$Deps\eigen" }
  Rename-Item "$Deps\eigen-3.4.0" "eigen"
  Remove-Item $zip
}
Write-Host "Eigen:  $Deps\eigen"
