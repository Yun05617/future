param(
    [ValidateSet('all', 'showcase', 'training', 'augmentation')][string]$Mode = 'all',
    [string]$WorkspaceRoot
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$stamp = Join-Path $root '.venv\.requirements-installed'
$requirements = Join-Path $root 'requirements.txt'
if (!(Test-Path -LiteralPath $python) -or ((Test-Path -LiteralPath $requirements) -and
    (!(Test-Path -LiteralPath $stamp) -or (Get-FileHash -LiteralPath $requirements).Hash -ne (Get-FileHash -LiteralPath $stamp).Hash))) {
    Write-Host 'First launch: preparing the Windows Python environment...'
    & (Join-Path $root 'setup_windows.ps1')
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $python)) {
        throw 'Automatic Windows setup did not complete. Read the error above.'
    }
}
if (!(Get-Command ffmpeg -ErrorAction SilentlyContinue) -and
    !(Test-Path -LiteralPath (Join-Path $root 'tools\ffmpeg.exe'))) {
    throw 'FFmpeg is missing. Add its bin directory to PATH or read tools/README.md.'
}

if ($Mode -ne 'augmentation') {
    & $python (Join-Path $root 'scripts/prepare_emotion_v3.py')
    if ($LASTEXITCODE -ne 0) { throw 'Emotion V3 setup did not complete.' }
}

$ports = switch ($Mode) {
    'all' { 7860; 7862; 7876 }
    'showcase' { 7862 }
    'training' { 7860 }
    'augmentation' { 7876 }
}
foreach ($port in $ports) {
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port)
    try {
        $listener.Start()
    } catch {
        throw "Port $port is unavailable. Close the existing server before starting another. No process was stopped."
    } finally {
        $listener.Stop()
    }
}

if (!$WorkspaceRoot) { $WorkspaceRoot = $env:VOICE_PROJECT_WORKSPACE }
$existingWorkspace = Join-Path (Split-Path -Parent $root) '專題研究資料'
# Prefer a bundled release over an adjacent legacy data directory.
$includedModel = Join-Path $root 'workspace\03_語音身分辨識\learned_identity.npz'
if (!$WorkspaceRoot -and !(Test-Path -LiteralPath $includedModel) -and (Test-Path -LiteralPath (Join-Path $existingWorkspace '01_原始音檔'))) {
    $WorkspaceRoot = $existingWorkspace
}
if (!$WorkspaceRoot) { $WorkspaceRoot = Join-Path $root 'workspace' }
$env:VOICE_PROJECT_WORKSPACE = [IO.Path]::GetFullPath($WorkspaceRoot)
$env:PYTHONPATH = Join-Path $root 'src'
$env:MPLCONFIGDIR = Join-Path $root '.matplotlib'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$entry = switch ($Mode) {
    'all' { 'run_competition_demo.py' }
    'showcase' { 'run_showcase_demo.py' }
    'training' { 'run_personal_demo.py' }
    'augmentation' { 'audio_augmentation_tool.py' }
}
$entryArguments = @()
if ($Mode -eq 'augmentation') { $entryArguments = @('--port', '7876', '--strict-port') }

# Rebase metadata only for the bundled handoff workspace. An existing external
# workspace belongs to the local installation and must not be rewritten.
$bundledWorkspace = [IO.Path]::GetFullPath((Join-Path $root 'workspace'))
if ($env:VOICE_PROJECT_WORKSPACE -eq $bundledWorkspace) {
    & $python (Join-Path $root 'scripts\prepare_handoff.py')
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare copied training paths.' }
}
$env:PATH = (Join-Path $root 'tools') + [IO.Path]::PathSeparator + $env:PATH

Write-Host "Local data: $env:VOICE_PROJECT_WORKSPACE"
Write-Host 'Integrated page (opens automatically): http://127.0.0.1:7862/'
Write-Host 'Training (when enabled): http://127.0.0.1:7860/'
Write-Host 'Augmentation (when enabled): http://127.0.0.1:7876/'
Write-Host 'Keep this console open. Press Ctrl+C to stop the server.'
Push-Location $root
try {
    & $python (Join-Path $root "scripts\$entry") @entryArguments
    if ($LASTEXITCODE -ne 0) { throw "Server exited with code $LASTEXITCODE." }
} finally {
    Pop-Location
}
