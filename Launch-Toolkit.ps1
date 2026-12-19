param([ValidateSet('cuda','xpu')] [string]$Accelerator)
$ErrorActionPreference = 'Stop'
$root=$PSScriptRoot
$stateFile=Join-Path $root 'toolkit-local-runtime.json'
if (!$Accelerator -and (Test-Path -LiteralPath (Join-Path $root 'toolkit-local-runtime.cuda.json')) -and
    (Test-Path -LiteralPath (Join-Path $root 'toolkit-local-runtime.xpu.json'))) {
    $choice=(Read-Host 'Launch NVIDIA CUDA [C, default] or Intel XPU [X]').Trim()
    if ($choice -in @('X','XPU')) {$Accelerator='xpu'}
    elseif ($choice -in @('','C','CUDA')) {$Accelerator='cuda'}
    else {throw 'Enter C or X.'}
}
if ($Accelerator) {$stateFile=Join-Path $root "toolkit-local-runtime.$Accelerator.json"}
$state=Get-Content -Raw -LiteralPath $stateFile | ConvertFrom-Json
if ($Accelerator -and $state.accelerator -ne $Accelerator) {throw 'Launch profile has the wrong accelerator.'}
$env:KOHAKU_TOOLKIT_DB_PATH=Join-Path $root $(if ($state.accelerator -eq 'xpu') {'aitk_xpu.db'} else {'aitk_db.db'})
if (!(Test-Path -LiteralPath $env:KOHAKU_TOOLKIT_DB_PATH -PathType Leaf)) {throw 'Toolkit database is missing; run setup for this profile first.'}
$env:KOHAKU_MOSS_HOME=$state.trainerHome
$env:KOHAKU_MOSS_PYTHON=$state.trainerPython
$env:KOHAKU_MOSS_ACCELERATOR='cuda'
if ($state.accelerator -eq 'xpu') {
    $env:KOHAKU_MOSS_ACCELERATOR='xpu'
    $venvRoot=Split-Path (Split-Path $state.trainerPython -Parent) -Parent
    $runtimeBin=Join-Path $venvRoot 'Library\bin'
    if (Test-Path -LiteralPath $runtimeBin) { $env:Path="$runtimeBin;$env:Path" }
} elseif ($state.accelerator -and $state.accelerator -ne 'cuda') {
    throw "Unrecognized accelerator '$($state.accelerator)' in the local Toolkit runtime."
}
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