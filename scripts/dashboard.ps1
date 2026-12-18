# Start the web dashboard (http://127.0.0.1:8765 by default, see .env) and open the browser.
#   .\scripts\dashboard.ps1
#   .\scripts\dashboard.ps1 -Tab camera          # open straight on the Live camera tab
#   .\scripts\dashboard.ps1 -Port 9000 -NoBrowser
param([int]$Port = 0, [switch]$NoBrowser,
      [ValidateSet("", "overview", "live", "camera", "runs", "features")][string]$Tab = "")
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\env.ps1"
Set-Location $VoRoot
$py = Get-VoPython
$a = @("dashboard\server.py")
if ($Port -gt 0) { $a += @("--port", "$Port") }
if ($NoBrowser) { $a += "--no-browser" }
if ($Tab) { $a += @("--tab", $Tab) }
& $py @a
