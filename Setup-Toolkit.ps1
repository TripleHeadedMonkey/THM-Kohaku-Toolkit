[CmdletBinding()]
param([string]$TrainerHome, [switch]$CheckOnly, [switch]$NoLaunch, [string]$ModelsHome, [switch]$DownloadBaseModels, [int]$Port = 8675)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$ui = Join-Path $root 'ui'
$repo = 'https://github.com/TripleHeadedMonkey/KohakuMossTrainer.git'
$lock = Get-Content -Raw -LiteralPath (Join-Path $root 'trainer-lock.json') | ConvertFrom-Json
if ($lock.repository -cne $repo -or $lock.commit -notmatch '^[a-f0-9]{40}$') {
    throw 'The trainer fork lock is missing or invalid.'
}

function Run([string]$Exe, [string[]]$CallArgs) {
    & $Exe @CallArgs
    if ($LASTEXITCODE -ne 0) { throw "$Exe exited with code $LASTEXITCODE." }
}

function Need([string]$Command, [string]$Package) {
    $found = Get-Command $Command -ErrorAction SilentlyContinue
    if ($found) { return $found.Source }
    if ($CheckOnly -or -not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
        throw "$Command is missing. Install $Package, then rerun setup."
    }
    Write-Host "Installing $Package through Windows Package Manager. Review any prompts it displays."
    Run 'winget.exe' @('install','--source','winget','--exact','--id',$Package)
    foreach ($scope in 'Machine','User') {
        $newPath = [Environment]::GetEnvironmentVariable('PATH',$scope)
        if ($newPath) { $env:PATH += ";$newPath" }
    }
    $found = Get-Command $Command -ErrorAction SilentlyContinue
    if (!$found) { throw "$Command was installed but is not yet on PATH. Reopen setup to continue." }
    return $found.Source
}

function Resolve-Fork([string]$Path, [string]$Git) {
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { throw "Trainer directory not found: $Path" }
    $full = (Resolve-Path -LiteralPath $Path).Path
    $remote = (& $Git -C $full remote get-url origin 2>$null)
    if ($LASTEXITCODE -ne 0 -or $remote -notmatch '^(https://github\.com/|git@github\.com:|ssh://git@github\.com/)TripleHeadedMonkey/KohakuMossTrainer(?:\.git)?/?$') {
        throw 'Choose a checkout of TripleHeadedMonkey/KohakuMossTrainer, not the stock upstream trainer.'
    }
    & $Git -C $full merge-base --is-ancestor $lock.commit HEAD
    if ($LASTEXITCODE -ne 0) { throw 'The selected fork checkout is older than this Toolkit release, or uses a different branch.' }
    return $full
}

$git = Need 'git.exe' 'Git.Git'
$state = Join-Path $root 'toolkit-local-runtime.json'
$managed = Join-Path $root 'dependencies\KohakuMossTrainer'
if (!$TrainerHome -and (Test-Path -LiteralPath $state)) {
    $TrainerHome = (Get-Content -Raw -LiteralPath $state | ConvertFrom-Json).trainerHome
}
if (!$TrainerHome -and $env:KOHAKU_MOSS_HOME) { $TrainerHome = $env:KOHAKU_MOSS_HOME }
if (!$TrainerHome -and (Test-Path -LiteralPath $managed)) { $TrainerHome = $managed }
if (!$TrainerHome -and !$CheckOnly) {
    $TrainerHome = Read-Host 'Press Enter to install the pinned trainer fork, or paste the folder of an existing copy of this fork'
    if ($TrainerHome) { $TrainerHome = $TrainerHome.Trim('"') }
}
$newTrainer = !$TrainerHome
if ($newTrainer -and $CheckOnly) { throw 'Provide -TrainerHome to check an existing fork without changes.' }
if ($newTrainer) {
    $driveRoot = [IO.Path]::GetPathRoot($root)
    if (([IO.DriveInfo]::new($driveRoot)).AvailableFreeSpace -lt 12GB) {
        throw 'Choose a folder on a drive with at least 12 GiB free for runtime dependencies. Model weights need separate space.'
    }
    if (!(Get-Command uv.exe -ErrorAction SilentlyContinue)) { $null = Need 'py.exe' 'Python.Python.3.12' }
    New-Item -ItemType Directory -Path (Split-Path -Parent $managed) -Force | Out-Null
    Run $git @('clone','--no-checkout',$repo,$managed)
    Run $git @('-C',$managed,'checkout','--detach',$lock.commit)
    $TrainerHome = $managed
}
$TrainerHome = Resolve-Fork $TrainerHome $git
$python = Join-Path $TrainerHome '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    if ($CheckOnly -or $TrainerHome -ne $managed) { throw 'The selected external fork has no Python environment. Install its dependencies there, or let this Toolkit install an isolated copy instead.' }
    $env:UV_CACHE_DIR = Join-Path $root '.setup-cache\uv'
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.setup-cache\python'
    Push-Location -LiteralPath $TrainerHome
    try { Run 'powershell.exe' @('-NoProfile','-ExecutionPolicy','RemoteSigned','-File',(Join-Path $TrainerHome 'scripts\install\install.ps1')) } finally { Pop-Location }
}
$env:KOHAKU_MOSS_HOME = $TrainerHome
$env:KOHAKU_MOSS_PYTHON = $python
Run $python @('-B',(Join-Path $root 'scripts\probe_kohaku_runtime.py'),'--trainer-root',$TrainerHome)
if ($CheckOnly) { Write-Host 'Existing fork passed the compatibility probe. No changes made.'; return }

if (!$ModelsHome -and !$DownloadBaseModels -and (Test-Path -LiteralPath $state)) {
    $ModelsHome = (Get-Content -Raw -LiteralPath $state | ConvertFrom-Json).modelsHome
}
if (!$ModelsHome -and !$DownloadBaseModels) { $ModelsHome = $env:KOHAKU_COMFY_MODELS }
if (!$ModelsHome -and !$DownloadBaseModels) {
    $choice = Read-Host 'Paste an existing ComfyUI models folder, enter D for public Base starter weights, or press Enter to configure later'
    if ($choice -eq 'D') { $DownloadBaseModels = $true }
    elseif ($choice) { $ModelsHome = $choice.Trim('"') }
}
if ($DownloadBaseModels) {
    if (!$ModelsHome) { $ModelsHome = Join-Path $root 'models' }
    $ModelsHome = [IO.Path]::GetFullPath($ModelsHome)
    $hf = Join-Path $TrainerHome '.venv\Scripts\hf.exe'
    if (!(Test-Path -LiteralPath $hf)) { throw 'The trainer environment is missing the Hugging Face download CLI.' }
    if (([IO.DriveInfo]::new([IO.Path]::GetPathRoot($ModelsHome))).AvailableFreeSpace -lt 20GB) {
        throw 'Choose a models drive with at least 20 GiB free, or reuse a local models folder.'
    }
    $catalog = Get-Content -Raw -LiteralPath (Join-Path $root 'backend\engines\moss_starter_assets.json') | ConvertFrom-Json
    $assets = @($catalog.files.WEIGHTS.path, $catalog.files.TEXT_ENCODER.path, $catalog.files.VAE.path)
    Run $hf (@('download', $catalog.repo, '--revision', $catalog.revision) + $assets + @('--local-dir', $ModelsHome))
}
if ($ModelsHome) {
    $ModelsHome = (Resolve-Path -LiteralPath $ModelsHome).Path
    if (!(Test-Path -LiteralPath $ModelsHome -PathType Container)) { throw 'ModelsHome must be a folder.' }
}

$node = Need 'node.exe' 'OpenJS.NodeJS.LTS'
$npm = Join-Path (Split-Path -Parent $node) 'npm.cmd'
if (!(Test-Path -LiteralPath $npm)) { throw 'Node.js was found but npm is missing.' }
Push-Location -LiteralPath $ui
try {
    Run $npm @('ci')
    Run $npm @('run','update_db')
    Run $node @('node_modules/typescript/bin/tsc','--noEmit','--incremental','false')
    Run $npm @('run','build')
} finally { Pop-Location }
@{trainerHome=$TrainerHome; trainerPython=$python; modelsHome=$ModelsHome; port=$Port} |
    ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath $state
if (!$NoLaunch) { & (Join-Path $root 'Launch-Toolkit.ps1') }