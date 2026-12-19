[CmdletBinding()]
param([string]$TrainerHome, [switch]$CheckOnly, [switch]$NoLaunch, [string]$ModelsHome, [switch]$DownloadBaseModels, [int]$Port = 8675, [ValidateSet('cuda','xpu','both')] [string]$Accelerator, [string]$TrainerPython, [string]$XpuPython, [switch]$KeepDefault, [switch]$ReuseUiBuild, [switch]$InstallManagedTrainer)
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

# Explicit Intel setup never runs the trainer's NVIDIA-first auto installer.
function Install-ManagedXpu([string]$TrainerSource, [string]$PythonPath) {
    $drive = [IO.Path]::GetPathRoot($TrainerSource)
    if (([IO.DriveInfo]::new($drive)).AvailableFreeSpace -lt 12GB) {
        throw 'Intel runtime setup needs 12 GiB free on the trainer drive. Reuse an existing XPU Python or choose another install drive.'
    }
    $intel = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Intel.*Arc' }
    if (!$intel) { throw 'No Intel Arc graphics adapter was detected. Check the Intel graphics driver or supply an existing XPU Python.' }
    $venvRoot=Split-Path (Split-Path $PythonPath -Parent) -Parent
    $torchIndex='https://download.pytorch.org/whl/xpu'
    $torchSpec='torch>=2.13,<2.15'
    $uv=Get-Command uv.exe -ErrorAction SilentlyContinue
    if ($uv) {
        $env:UV_CACHE_DIR = Join-Path $root '.setup-cache\uv'
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.setup-cache\python'
        Run $uv.Source @('venv','--allow-existing','--python','3.12',$venvRoot)
        Run $uv.Source @('pip','install','--python',$PythonPath,'--index-url',$torchIndex,$torchSpec,'torchvision')
        Run $uv.Source @('pip','install','--python',$PythonPath,'-e',"${TrainerSource}[xpu]",$torchSpec,'--extra-index-url',$torchIndex)
    } else {
        $py=Need 'py.exe' 'Python.Python.3.12'
        Run $py @('-3.12','-m','venv',$venvRoot)
        Run $PythonPath @('-m','pip','install','--index-url',$torchIndex,$torchSpec,'torchvision')
        Run $PythonPath @('-m','pip','install','-e',"${TrainerSource}[xpu]",$torchSpec,'--extra-index-url',$torchIndex)
    }
}

$git = Need 'git.exe' 'Git.Git'
$state = Join-Path $root 'toolkit-local-runtime.json'
$managed = Join-Path $root 'dependencies\KohakuMossTrainer'
$previous = $null
if (Test-Path -LiteralPath $state) { $previous=(Get-Content -Raw -LiteralPath $state | ConvertFrom-Json) }
if (!$Accelerator -and !$CheckOnly) {
    $default = if ($previous -and $previous.accelerator -in @('cuda','xpu')) { $previous.accelerator } else { 'cuda' }
    $choice=(Read-Host "Training device: C for NVIDIA CUDA, X for Intel XPU, B for Both [default: $default]").Trim()
    $Accelerator = switch ($choice) {
        {$_ -in @('C','CUDA','NVIDIA')} {'cuda'; break}
        {$_ -in @('X','XPU','Intel')} {'xpu'; break}
        {$_ -in @('B','Both')} {'both'; break}
        '' {$default; break}
        default { throw 'Enter C for CUDA, X for Intel XPU, or B for both.' }
    }
}
if (!$Accelerator) {
    $Accelerator=if ($previous -and $previous.accelerator -in @('cuda','xpu')) {$previous.accelerator} else {'cuda'}
}
if ($Accelerator -eq 'both') {
    if ($CheckOnly) { throw 'Check CUDA and Intel XPU separately with -CheckOnly.' }
    if ($Port -lt 1024 -or $Port -ge 65535) { throw 'Both requires two consecutive valid local ports.' }
    $common=@{ NoLaunch=$true }
    if ($TrainerHome) {$common.TrainerHome=$TrainerHome}
    if ($InstallManagedTrainer) {$common.InstallManagedTrainer=$true}
    $cuda=@{Accelerator='cuda'; Port=$Port}
    if ($TrainerPython) {$cuda.TrainerPython=$TrainerPython}
    if ($ModelsHome) {$cuda.ModelsHome=$ModelsHome}
    if ($DownloadBaseModels) {$cuda.DownloadBaseModels=$true}
    & $PSCommandPath @common @cuda
    $cudaState=Get-Content -Raw -LiteralPath (Join-Path $root 'toolkit-local-runtime.cuda.json') | ConvertFrom-Json
    $intel=@{Accelerator='xpu'; Port=($Port+1); TrainerHome=$cudaState.trainerHome; KeepDefault=$true; ReuseUiBuild=$true}
    if ($XpuPython) {$intel.TrainerPython=$XpuPython}
    if ($cudaState.modelsHome) {$intel.ModelsHome=$cudaState.modelsHome}
    try {
        & $PSCommandPath -NoLaunch @intel
    } catch {
        throw "CUDA setup completed; Intel setup did not. CUDA is still available. Intel setup: $($_.Exception.Message)"
    }
    if (!$NoLaunch) { & (Join-Path $root 'Launch-Toolkit.ps1') }
    return
}
$profileState = Join-Path $root "toolkit-local-runtime.$Accelerator.json"
if (Test-Path -LiteralPath $profileState) {
    $previous=Get-Content -Raw -LiteralPath $profileState | ConvertFrom-Json
}
if (!$TrainerPython -and $previous -and $previous.accelerator -eq $Accelerator) {
    $TrainerPython=$previous.trainerPython
}
if (!$TrainerHome -and $previous -and $previous.trainerHome) {
    $TrainerHome = $previous.trainerHome
}
if (!$TrainerHome -and $env:KOHAKU_MOSS_HOME) { $TrainerHome = $env:KOHAKU_MOSS_HOME }
if (!$TrainerHome -and (Test-Path -LiteralPath $managed)) { $TrainerHome = $managed }
if (!$TrainerHome -and !$CheckOnly -and !$InstallManagedTrainer) {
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
$leaf = if ($Accelerator -eq 'xpu') { '.venv-xpu\Scripts\python.exe' } else { '.venv\Scripts\python.exe' }
$python = Join-Path $TrainerHome $leaf
if ($TrainerPython) {
    if (-not [IO.Path]::IsPathRooted($TrainerPython) -or !(Test-Path -LiteralPath $TrainerPython -PathType Leaf)) {
        throw '-TrainerPython must point to an existing absolute Python executable.'
    }
    $python=(Resolve-Path -LiteralPath $TrainerPython).Path
}
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    if ($Accelerator -eq 'xpu') {
        if ($CheckOnly -or $TrainerHome -ne $managed) {
            throw 'No separate Intel XPU Python found. Supply -TrainerPython or set up .venv-xpu using the trainer Windows guide. The CUDA installer was not run.'
        }
        Install-ManagedXpu $TrainerHome $python
    } else {
        if ($CheckOnly -or $TrainerHome -ne $managed) { throw 'The selected external fork has no Python environment. Install its dependencies there, or let this Toolkit install an isolated copy instead.' }
        $env:UV_CACHE_DIR = Join-Path $root '.setup-cache\uv'
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.setup-cache\python'
        Push-Location -LiteralPath $TrainerHome
        try { Run 'powershell.exe' @('-NoProfile','-ExecutionPolicy','RemoteSigned','-File',(Join-Path $TrainerHome 'scripts\install\install.ps1')) } finally { Pop-Location }
    }
}
$env:KOHAKU_MOSS_ACCELERATOR=$Accelerator
if ($Accelerator -eq 'xpu') {
    $venvRoot=Split-Path (Split-Path $python -Parent) -Parent
    $runtimeBin=Join-Path $venvRoot 'Library\bin'
    if (Test-Path -LiteralPath $runtimeBin) { $env:Path="$runtimeBin;$env:Path" }
    Run $python @('-B','-c','import torch; assert torch.version.xpu and torch.xpu.is_available() and not torch.cuda.is_available(), "Separate Intel XPU PyTorch runtime required"; print("Intel XPU: " + ", ".join(torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())))')
}
$env:KOHAKU_MOSS_HOME = $TrainerHome
$env:KOHAKU_MOSS_PYTHON = $python
Run $python @('-B',(Join-Path $root 'scripts\probe_kohaku_runtime.py'),'--trainer-root',$TrainerHome)
if ($CheckOnly) { Write-Host 'Existing fork passed the compatibility probe. No changes made.'; return }

if (!$ModelsHome -and !$DownloadBaseModels -and (Test-Path -LiteralPath $state)) {
    $ModelsHome = (Get-Content -Raw -LiteralPath $state | ConvertFrom-Json).modelsHome
}
if (!$ModelsHome -and !$DownloadBaseModels) { $ModelsHome = $env:KOHAKU_COMFY_MODELS }
if (!$ModelsHome -and !$DownloadBaseModels -and !$ReuseUiBuild) {
    $choice = Read-Host 'Paste an existing ComfyUI models folder, enter D for public Base starter weights, or press Enter to configure later'
    if ($choice -eq 'D') { $DownloadBaseModels = $true }
    elseif ($choice) { $ModelsHome = $choice.Trim('"') }
}
if ($DownloadBaseModels) {
    if (!$ModelsHome) { $ModelsHome = Join-Path $root 'models' }
    $ModelsHome = [IO.Path]::GetFullPath($ModelsHome)
    $hf = Join-Path (Split-Path $python -Parent) 'hf.exe'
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
    if (!$ReuseUiBuild) {
        Run $npm @('ci')
        if ($Accelerator -eq 'xpu') {
            Run $node @('node_modules/prisma/build/index.js','generate')
        } else {
            Run $npm @('run','update_db')
        }
    }
    if ($Accelerator -eq 'xpu') {
        $schema = Join-Path $ui 'prisma\schema.prisma'
        $isolated = Join-Path $ui 'prisma\.toolkit-xpu.prisma'
        $schemaText = [IO.File]::ReadAllText($schema)
        if (!$schemaText.Contains('file:../../aitk_db.db')) { throw 'Expected default Toolkit database not found.' }
        [IO.File]::WriteAllText($isolated,$schemaText.Replace('file:../../aitk_db.db','file:../../aitk_xpu.db'))
        Run $node @('node_modules/prisma/build/index.js','db','push','--schema',$isolated,'--skip-generate')
    }
    if (!$ReuseUiBuild) {
        Run $node @('node_modules/typescript/bin/tsc','--noEmit','--incremental','false')
        Run $npm @('run','build')
    }
} finally { Pop-Location }
$json=@{trainerHome=$TrainerHome; trainerPython=$python; modelsHome=$ModelsHome; port=$Port; accelerator=$Accelerator} | ConvertTo-Json
$json | Set-Content -Encoding UTF8 -LiteralPath $profileState
if (!$KeepDefault) { $json | Set-Content -Encoding UTF8 -LiteralPath $state }
if (!$NoLaunch) { & (Join-Path $root 'Launch-Toolkit.ps1') }