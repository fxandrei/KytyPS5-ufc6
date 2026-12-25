[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$GamePath,
    # Profiles: the default is "Optimized". -Turbo and -OriginalPicture exclude each other.
    [switch]$Turbo,
    [switch]$OriginalPicture,
    # Experimental, with any profile: at most 60 frames per second in every phase, evenly paced.
    [switch]$Cap60,
    [switch]$Output1080p,
    [switch]$Fullscreen,
    [switch]$ExperimentalUnmappedBuffers,
    [switch]$OriginalTiming,
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
if($Turbo -and $OriginalPicture){throw 'Use -Turbo or -OriginalPicture, not both.'}
$runtimeRoot=$PSScriptRoot
$emulator=Join-Path $runtimeRoot 'kyty_emulator.exe'
if(-not (Test-Path -LiteralPath $emulator)){throw 'Extract the complete release archive before running this script.'}
$game=(Resolve-Path -LiteralPath $GamePath).Path
if(-not (Test-Path -LiteralPath (Join-Path $game 'eboot.bin'))){throw 'GamePath must point to the extracted game directory containing eboot.bin.'}

# The "Optimized" profile. This list is the only place where its emulator settings are written;
# the other profiles are derived from it below. README-UFC6.txt says what each line does.
$optimized=[ordered]@{
    KYTY_META_CLEAR_GUARD='3'
    KYTY_TEX_GC_ALIAS='1,1,8,512'
    KYTY_FRAME_TRACE_DETAIL='0'
    KYTY_HANG_DIAG='0'
    KYTY_CP_CORE='quiet'
    KYTY_GUEST_READ_EXACT='1'
    KYTY_SRT_WAIT_FIX='1'
    KYTY_CHAIN_CLASS='1'
    KYTY_BDA_PROTECT_BATCH='1'
    KYTY_CP_WRITE_NOFAULT='1'
    KYTY_SHADOW_RATE='2'
    KYTY_SHADOW_RATE_LINES='1'
    KYTY_FLIP_ON_READY='1'
    KYTY_CPU_GATHER='1'
    KYTY_CPU_FILL_DWORD='1'
    KYTY_DISPATCH_DIMS_GPU='1'
    KYTY_DISPATCH_DIMS_GPU_EVERY='1000'
    KYTY_REFRESH_SKIP='1'
    KYTY_WALKER_BATCH='1'
    KYTY_UNMAP_RANGED='1'
    KYTY_STAGE_LARGE_INVALIDATION_READBACKS='1'
    KYTY_RELAXED_FLOAT='2'
    KYTY_UNMAP_DEFER='1'
}
$profileName='Optimized'
# Title patch of the profile (PPSA23566 01.005.000 only): real-time game speed, 2560x1440 internal
# resolution, ray-traced lighting off, short intro, strand hair for the fighters only.
$patchName='ufc6-60fps-1440p-v1005.json'
$settings=[ordered]@{}
foreach($name in $optimized.Keys){$settings[$name]=$optimized[$name]}
if($Turbo){
    # Experimental: also skips GPU-side texture refreshes of images that are fully redrawn.
    # Not proven exact.
    $profileName='Turbo'
    $settings['KYTY_REFRESH_SKIP']='1,alias'
}
if($OriginalPicture){
    # The game's own picture: only the game-speed patch, full-rate shadows, exact shader floats.
    $profileName='OriginalPicture'
    $patchName='ufc6-realtime-elapsed.json'
    foreach($name in @('KYTY_SHADOW_RATE','KYTY_SHADOW_RATE_LINES','KYTY_RELAXED_FLOAT')){$settings.Remove($name)}
}
if($Cap60){
    # At most 60 frames per second in every phase, evenly paced. Experimental.
    $settings['KYTY_FLIP_RATE']='1'
    $settings['KYTY_VBLANK_FINE']='480'
}

$width,$height=if($Fullscreen){3840,2160}else{1280,720}
$arguments=@('--game',$game,'--shader-cache','--screen-width',$width,'--screen-height',$height,
    '--user-name','Player','--user-id','1000','--present-mode','Mailbox','--vblank-frequency','120',
    '--tessellation','--redzone','--skip-notice-screen','--no-splash',
    '--shader-log-direction','Silent','--printf-direction','Silent')
if($Fullscreen){$arguments+=@('--fullscreen','--hide-cursor')}
$patch=$null
if(-not $OriginalTiming){
    $patch=Join-Path $runtimeRoot (Join-Path 'patches' $patchName)
    if(-not (Test-Path -LiteralPath $patch -PathType Leaf)){throw "The packaged UFC 6 patch file patches\$patchName is missing. Extract the complete release archive."}
    $arguments+=@('--game-patch',$patch)
}
$overrides=@{
    KYTY_OUTPUT_1080P=if($Output1080p){'1'}else{'0'}
    DISABLE_RTSS_LAYER='1'
    DISABLE_VULKAN_OBS_CAPTURE='1'
    VK_LOADER_LAYERS_DISABLE='VK_LAYER_KHRONOS_validation'
}
foreach($name in $settings.Keys){$overrides[$name]=$settings[$name]}
if($ExperimentalUnmappedBuffers){$overrides['KYTY_DEVICE_LOCAL_GUEST_BUFFERS']='1'}
# Every KYTY_* variable of the calling shell is removed for the emulator unless the profile sets it.
$names=@([Environment]::GetEnvironmentVariables('Process').Keys | Where-Object {$_ -like 'KYTY_*'})
$names+=@('VK_INSTANCE_LAYERS','VK_LOADER_LAYERS_ENABLE','VK_LAYER_ENABLES','VK_LOADER_DEBUG')
$names+=@($overrides.Keys)
$previous=@{}
foreach($name in ($names | Sort-Object -Unique)){
    $previous[$name]=[Environment]::GetEnvironmentVariable($name,'Process')
}
try {
    foreach($name in $previous.Keys){
        [Environment]::SetEnvironmentVariable($name,$overrides[$name],'Process')
    }
    if($CheckOnly){
        [pscustomobject]@{
            Profile=$profileName
            Emulator=$emulator
            WorkingDirectory=$runtimeRoot
            Arguments=$arguments
            GamePatch=$patch
            Environment=@(Get-ChildItem Env: | Where-Object {$previous.ContainsKey($_.Name)} |
                Sort-Object Name | ForEach-Object {'{0}={1}' -f $_.Name,$_.Value})
        } | ConvertTo-Json -Depth 4
        return
    }
    Push-Location $runtimeRoot
    try { & $emulator @arguments; $gameExit=$LASTEXITCODE } finally { Pop-Location }
} finally {
    foreach($name in $names){[Environment]::SetEnvironmentVariable($name,$previous[$name],'Process')}
}
exit $gameExit
