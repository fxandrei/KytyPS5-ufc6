[CmdletBinding()]
param(
    [ValidateSet('Collect', 'Verify')][string]$Pass = 'Collect',
    [string]$RuntimeRoot = 'D:\games\_kytyps5-ufc6-preview.1',
    [string]$GamePath = 'D:\games\_ps5\_dumps\PPSA23566-ufc6',
    [switch]$Output1080p,
    [switch]$EnablePadFile,
    [switch]$FrameTrace,
    [switch]$StageLargeInvalidationReadbacks,
    [uint64]$AbMask,
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'

function Get-DDrivePath([string]$Path) {
    $fullPath = [IO.Path]::GetFullPath($Path)
    if ($fullPath -notmatch '^D:[\\/]') {
        throw "The cache pass requires a path on D: ($fullPath)."
    }
    return $fullPath
}

$repo = Get-DDrivePath (Split-Path -Parent $PSScriptRoot)
$runtime = (Resolve-Path -LiteralPath (Get-DDrivePath $RuntimeRoot)).Path
$game = Get-DDrivePath $GamePath
$launcher = Join-Path $runtime 'Run-UFC6.ps1'
$plan = & $launcher -GamePath $game -Fullscreen -Output1080p:$Output1080p -CheckOnly |
    ConvertFrom-Json
if (-not $plan.Emulator -or -not $plan.WorkingDirectory -or '--shader-cache' -notin $plan.Arguments) {
    throw 'The installed launcher must return a CheckOnly plan with shader caching enabled.'
}
$plan.Emulator = Get-DDrivePath $plan.Emulator
$plan.WorkingDirectory = Get-DDrivePath $plan.WorkingDirectory
$argumentList = @($plan.Arguments)
$patchIndex = [Array]::IndexOf($argumentList, '--game-patch')
if ($patchIndex -ge 0) {
    $argumentList[$patchIndex + 1] = Get-DDrivePath $argumentList[$patchIndex + 1]
}
if ($CheckOnly) {
    $plan | Add-Member -NotePropertyName CachePass -NotePropertyValue $Pass
    $plan | Add-Member -NotePropertyName FrameTrace -NotePropertyValue ([bool]$FrameTrace)
    $plan | Add-Member -NotePropertyName StageLargeInvalidationReadbacks -NotePropertyValue ([bool]$StageLargeInvalidationReadbacks)
    if ($PSBoundParameters.ContainsKey('AbMask')) {
        $plan | Add-Member -NotePropertyName AbMask -NotePropertyValue $AbMask.ToString()
    }
    $plan | ConvertTo-Json -Depth 4
    return
}

$processName = [IO.Path]::GetFileNameWithoutExtension($plan.Emulator)
if (Get-Process -Name $processName -ErrorAction SilentlyContinue) {
    throw 'Close the running Kyty emulator before starting this cache pass.'
}

if ([IO.DriveInfo]::new('D').AvailableFreeSpace -lt 10GB) {
    throw 'D: has less than 10 GiB free.'
}
$pageFiles = @(Get-CimInstance Win32_PageFileUsage | Select-Object -ExpandProperty Name)
if ($pageFiles.Count -eq 0 -or ($pageFiles | Where-Object { $_ -notlike 'D:\*' })) {
    throw 'Windows must have an active paging file on D: only. Check the active state after restarting.'
}
$nvidiaRoot = Get-Item -LiteralPath (Join-Path $env:LOCALAPPDATA 'NVIDIA') -Force
$nvidiaPath = $nvidiaRoot.FullName
if ($nvidiaRoot.LinkType -eq 'Junction') {
    $nvidiaPath = @($nvidiaRoot.Target)[0]
}
$driverCache = Get-DDrivePath (Join-Path $nvidiaPath 'GLCache')
$driverCacheItem = Get-Item -LiteralPath $driverCache -Force
if (-not $driverCacheItem.PSIsContainer -or $driverCacheItem.LinkType) {
    throw 'Expected a direct NVIDIA GLCache directory on D:.'
}
$runName = '{0:yyyyMMdd-HHmmss-fff}-{1}' -f (Get-Date), $Pass.ToLowerInvariant()
$run = Join-Path $repo "_Build\diagnostics\ufc6-cache\$runName"
$tempPath = Join-Path $run 'tmp'
$perfPath = Join-Path $run 'perf.csv'
$consolePath = Join-Path $run 'console.log'
$cache = Join-Path $plan.WorkingDirectory '_PipelineCache'

function Get-CacheSnapshot {
    foreach ($extension in 'shaders', 'bin') {
        $file = Get-Item -LiteralPath (Join-Path $cache "PPSA23566.$extension") -ErrorAction SilentlyContinue
        if ($file) {
            [ordered]@{
                Path = $file.FullName
                Bytes = $file.Length
                LastWriteUtc = $file.LastWriteTimeUtc.ToString('o')
                Sha256 = (Get-FileHash -LiteralPath $file.FullName).Hash
            }
        }
    }
}

$environment = @{}
$plan.Environment | ForEach-Object {
    if ($_ -and $_.Contains('=')) {
        $name, $value = $_ -split '=', 2
        $environment[$name] = $value
    }
}
$environment['KYTY_PERF_CSV'] = $perfPath
if ($StageLargeInvalidationReadbacks) {
    $environment['KYTY_STAGE_LARGE_INVALIDATION_READBACKS'] = '1'
}
if ($PSBoundParameters.ContainsKey('AbMask')) {
    $environment['KYTY_AB'] = $AbMask.ToString()
}
$environment['TEMP'] = $tempPath
$environment['TMP'] = $tempPath
if ($EnablePadFile) {
    $environment['KYTY_PAD_FILE'] = Join-Path $run 'pad.txt'
}
if ($FrameTrace) {
    $environment['KYTY_FRAME_TRACE'] = Join-Path $run 'frame-trace.bin'
    $environment['KYTY_SAMPLE_CONTROL'] = Join-Path $run 'frame-trace.control'
}
$names = @([Environment]::GetEnvironmentVariables('Process').Keys | Where-Object { $_ -like 'KYTY_*' })
$names += @('VK_INSTANCE_LAYERS', 'VK_LOADER_LAYERS_ENABLE', 'VK_LAYER_ENABLES', 'VK_LOADER_DEBUG', 'TEMP', 'TMP')
$names += '__GL_SHADER_DISK_CACHE_PATH'
$names += @($environment.Keys)
$previous = @{}
foreach ($name in $names) {
    $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

$patchHash = $null
if ($patchIndex -ge 0) {
    $patchHash = (Get-FileHash -LiteralPath $argumentList[$patchIndex + 1]).Hash
}
$exeHash = (Get-FileHash -LiteralPath $plan.Emulator).Hash
$sourceRevision = $null
$buildInfoPath = Join-Path $runtime 'BUILD-INFO.json'
if (Test-Path -LiteralPath $buildInfoPath -PathType Leaf) {
    $buildInfo = Get-Content -LiteralPath $buildInfoPath -Raw | ConvertFrom-Json
    $exeName = [IO.Path]::GetFileName($plan.Emulator)
    if ($buildInfo.files | Where-Object { $_.path -eq $exeName -and $_.sha256 -eq $exeHash }) {
        $sourceRevision = $buildInfo.source_revision
    }
}
$manifest = [ordered]@{
    Pass = $Pass
    Scenario = 'White House: entrance, fight, replay'
    Executable = $plan.Emulator
    ExecutableSha256 = $exeHash
    ExecutableLastWriteUtc = (Get-Item -LiteralPath $plan.Emulator).LastWriteTimeUtc.ToString('o')
    SourceRevision = $sourceRevision
    WorkingDirectory = $plan.WorkingDirectory
    Arguments = $argumentList
    TimingPatchSha256 = $patchHash
    Environment = $environment
    ActivePageFiles = $pageFiles
    NvidiaDriverCache = $driverCache
    CacheBefore = @(Get-CacheSnapshot)
    CacheAfter = @()
    ExitCode = $null
}
$manifestPath = Join-Path $run 'run.json'

try {
    New-Item -ItemType Directory -Path $tempPath | Out-Null
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process')
    }
    if ($FrameTrace) {
        Set-Content -LiteralPath $environment['KYTY_SAMPLE_CONTROL'] -Value '0' -Encoding Ascii
    }
    $manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

    Write-Host "Cache pass $Pass. Play the White House entrance, fight and replay, then close Kyty normally."
    Write-Host "Run data: $run"
    Push-Location $plan.WorkingDirectory
    try {
        # Windows PowerShell wraps redirected native stderr as non-terminating errors.
        $ErrorActionPreference = 'Continue'
        & $plan.Emulator @argumentList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $consolePath
        $manifest.ExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = 'Stop'
        Pop-Location
    }
    $manifest.CacheAfter = @(Get-CacheSnapshot)
    $manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
    if (-not (Test-Path -LiteralPath $perfPath)) {
        Write-Warning 'No performance CSV was produced. Check console.log.'
    }
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}

exit $manifest.ExitCode
