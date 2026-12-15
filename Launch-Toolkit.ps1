$ErrorActionPreference = 'Stop'
$root=$PSScriptRoot
$state=Get-Content -Raw -LiteralPath (Join-Path $root 'toolkit-local-runtime.json') | ConvertFrom-Json
$env:KOHAKU_MOSS_HOME=$state.trainerHome
$env:KOHAKU_MOSS_PYTHON=$state.trainerPython
if ($state.modelsHome) { $env:KOHAKU_COMFY_MODELS=$state.modelsHome }
$ui=Join-Path $root 'ui'
$node=(Get-Command node.exe).Source
$port=[int]$state.port
if ($port -lt 1024 -or $port -gt 65535) { throw 'Invalid local UI port.' }
$probe=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$port)
try { $probe.Start() } catch { throw "Local port $port is already in use. Close that instance or rerun setup with a different port." } finally { $probe.Stop() }
$worker=Start-Process -FilePath $node -WorkingDirectory $ui -ArgumentList 'dist/cron/worker.js' -WindowStyle Hidden -PassThru
try {
    Push-Location -LiteralPath $ui
    Write-Host "Toolkit: http://127.0.0.1:$port"
    & $node (Join-Path $ui 'node_modules/next/dist/bin/next') start --hostname 127.0.0.1 --port $port
    if ($LASTEXITCODE -ne 0) { throw "Toolkit web server exited with code $LASTEXITCODE." }
} finally {
    Pop-Location
    if (!$worker.HasExited) { Stop-Process -Id $worker.Id }
}