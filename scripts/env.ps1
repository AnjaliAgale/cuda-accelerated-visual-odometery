# Dot-source this file to load the repository's .env into the current PowerShell session:
#   . "$PSScriptRoot\env.ps1"
# Creates .env from .env.example on first use. Sets $VoRoot to the repository root and makes
# relative paths in .env absolute. Variables already set in the environment are overwritten.
$VoRoot = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $VoRoot ".env"
if (-not (Test-Path $envFile)) {
  Copy-Item (Join-Path $VoRoot ".env.example") $envFile
  Write-Host "Created .env from .env.example (edit it to change paths)."
}
foreach ($line in Get-Content $envFile) {
  $t = $line.Trim()
  if (-not $t -or $t.StartsWith("#")) { continue }
  $i = $t.IndexOf("=")
  if ($i -lt 1) { continue }
  $k = $t.Substring(0, $i).Trim()
  $v = $t.Substring($i + 1).Trim().Trim('"')
  if ($v -and ($k -like "*_DIR" -or $k -like "*_ROOT") -and -not [IO.Path]::IsPathRooted($v)) {
    $v = Join-Path $VoRoot $v
  }
  [Environment]::SetEnvironmentVariable($k, $v, "Process")
}

# Puts the MSVC x64 environment, CMake/Ninja (venv) and the CUDA toolkit on PATH.
function Import-VoToolchain {
  if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found: install Visual Studio 2022 (C++ workload)" }
    $vs = & $vswhere -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw "Visual Studio 2022 with the C++ x64 tools not found" }
    $vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
    Write-Host "MSVC environment: $vcvars"
    cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
      if ($_ -match "^([^=]+)=(.*)$") { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) }
    }
  }
  $venvScripts = Join-Path $VoRoot ".venv\Scripts"
  if (Test-Path (Join-Path $venvScripts "cmake.exe")) { $env:PATH = "$venvScripts;$env:PATH" }

  # CUDA: 1) VO_CUDA_ROOT, 2) nvcc on PATH, 3) official toolkit, 4) user-level conda toolkit in VO_DEPS_DIR.
  $cudaRoot = $null
  if ($env:VO_CUDA_ROOT -and (Test-Path "$env:VO_CUDA_ROOT\bin\nvcc.exe")) { $cudaRoot = $env:VO_CUDA_ROOT }
  elseif (-not (Get-Command nvcc.exe -ErrorAction SilentlyContinue)) {
    $cuda = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
            Where-Object { Test-Path "$($_.FullName)\bin\nvcc.exe" } | Sort-Object Name -Descending | Select-Object -First 1
    if ($cuda) { $cudaRoot = $cuda.FullName }
    elseif (Test-Path "$env:VO_DEPS_DIR\cuda-conda\Library\bin\nvcc.exe") { $cudaRoot = "$env:VO_DEPS_DIR\cuda-conda\Library" }
  }
  if ($cudaRoot) {
    $env:CUDA_PATH = $cudaRoot
    $env:CUDAToolkit_ROOT = $cudaRoot
    $env:CUDACXX = "$cudaRoot\bin\nvcc.exe"
    $env:PATH = "$cudaRoot\bin;$env:PATH"
  }
  if (Get-Command nvcc.exe -ErrorAction SilentlyContinue) { Write-Host "nvcc: $((Get-Command nvcc.exe).Source)" }
}

function Get-VoPython {
  $py = Join-Path $VoRoot ".venv\Scripts\python.exe"
  if (Test-Path $py) { return $py }
  return "python"
}
