#requires -Version 5.1
# UFC 6 launcher for KytyPS5: data and actions (no window code). Dot-sourced by ufc6-launcher.ps1.
# Windows PowerShell 5.1, ASCII only. Everything the launcher writes goes into its data folder:
#   <launcher>\user when that can be written, else %LOCALAPPDATA%\<emulator.dataFolderName of the profile>.
#   It holds ufc6-launcher-settings.json, generated\ (title patch file), logs\, reports\, tmp\.
# The switches, presets, environment values and title mods come from data\ufc6-profile.json.

Set-StrictMode -Version 1

$script:Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$script:Utf8Bom = New-Object System.Text.UTF8Encoding($true)
$script:Inv = [Globalization.CultureInfo]::InvariantCulture
$script:ShaCache = @{}
$script:ModSourceCache = @{}
$script:GpuCache = $null
$script:BaseDir = ''
$script:DataDir = ''
$script:Cfg = $null
$script:CfgFile = ''
$script:StateFile = ''
$script:OriginalTemp = $env:TEMP
$script:OriginalTmp = $env:TMP

# ---- Small helpers ----------------------------------------------------------------------------------------------

function Read-JsonFile([string]$Path) {
    # ReadAllText detects a byte-order mark; without one it reads UTF-8.
    $text = [IO.File]::ReadAllText($Path)
    return ($text | ConvertFrom-Json)
}

function Format-Size([long]$Bytes) {
    if ($Bytes -ge 1GB) { return [string]::Format($script:Inv, '{0:0.0} GiB', $Bytes / 1GB) }
    if ($Bytes -ge 1MB) { return [string]::Format($script:Inv, '{0:0.0} MiB', $Bytes / 1MB) }
    return [string]::Format($script:Inv, '{0:0} KiB', $Bytes / 1KB)
}

function Format-Time($Time) {
    if ($null -eq $Time) { return '' }
    return ([datetime]$Time).ToString('yyyy-MM-dd HH:mm:ss', $script:Inv)
}

function Get-Sha256([string]$Path) {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    try {
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $hash = $sha.ComputeHash($stream) } finally { $sha.Dispose() }
    } finally { $stream.Dispose() }
    return ([BitConverter]::ToString($hash)).Replace('-', '')
}

function Get-Sha256OfBytes([byte[]]$Bytes) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $hash = $sha.ComputeHash($Bytes) } finally { $sha.Dispose() }
    return ([BitConverter]::ToString($hash)).Replace('-', '')
}

function Read-FirstBytes([string]$Path, [int]$Count) {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    try {
        $buffer = New-Object byte[] $Count
        $read = $stream.Read($buffer, 0, $Count)
        if ($read -lt $Count) { [Array]::Resize([ref]$buffer, $read) }
        return , $buffer
    } finally { $stream.Dispose() }
}

# Lines of a text file that another process may still be writing.
function Read-SharedLines([string]$Path) {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    try {
        $reader = New-Object IO.StreamReader($stream, [Text.Encoding]::UTF8)
        $text = $reader.ReadToEnd()
    } finally { $stream.Dispose() }
    return , @($text -split "`r?`n")
}

# Quotes each argument that is not a plain word.
function ConvertTo-ArgumentString([object[]]$Items) {
    $parts = foreach ($item in $Items) {
        $text = [string]$item
        if ($text -match '^[A-Za-z0-9_.:\\/-]+$') {
            $text
        } else {
            $text = $text -replace '(\\*)"', '$1$1\"'
            $text = $text -replace '(\\+)$', '$1$1'
            '"' + $text + '"'
        }
    }
    return ($parts -join ' ')
}

function Get-ObjectPairs($Object) {
    # Name/value pairs of a JSON object (or nothing).
    if ($null -eq $Object) { return }
    foreach ($property in $Object.PSObject.Properties) {
        [pscustomobject]@{ Name = [string]$property.Name; Value = $property.Value }
    }
}

# ---- Profile ----------------------------------------------------------------------------------------------------

# The folder the launcher writes into: <launcher>\user when that can be written, so an extracted package stays
# in one place; else a folder under %LOCALAPPDATA%. Without -Probe nothing is created or written: the answer
# is the folder that already holds a settings file, else the one that exists, else the first choice.
function Resolve-DataDir([string]$Root, [switch]$Probe) {
    $beside = Join-Path $Root ([string]$script:Cfg.emulator.userFolder)
    $base = [string]$env:LOCALAPPDATA
    if (-not $base) { $base = [Environment]::GetFolderPath('LocalApplicationData') }
    $local = Join-Path $base ([string]$script:Cfg.emulator.dataFolderName)
    if (-not $Probe) {
        foreach ($folder in @($beside, $local)) {
            if (Test-Path -LiteralPath (Join-Path $folder 'ufc6-launcher-settings.json') -PathType Leaf) { return $folder }
        }
        foreach ($folder in @($beside, $local)) {
            if (Test-Path -LiteralPath $folder -PathType Container) { return $folder }
        }
        return $beside
    }
    try {
        if (-not (Test-Path -LiteralPath $beside -PathType Container)) { [void](New-Item -ItemType Directory -Path $beside -Force -ErrorAction Stop) }
        $probeFile = Join-Path $beside ('write-test-{0}.tmp' -f [Diagnostics.Process]::GetCurrentProcess().Id)
        [IO.File]::WriteAllText($probeFile, 'x')
        [IO.File]::Delete($probeFile)
        return $beside
    } catch {
        if (-not (Test-Path -LiteralPath $local -PathType Container)) { [void](New-Item -ItemType Directory -Path $local -Force) }
        return $local
    }
}

function Initialize-Ufc6Core([string]$Root, [string]$ProfileFile, [string]$SettingsFile, [switch]$Probe) {
    $script:BaseDir = $Root
    if (-not $ProfileFile) { $ProfileFile = Join-Path $Root 'data\ufc6-profile.json' }
    $script:CfgFile = $ProfileFile
    $script:Cfg = Read-JsonFile $ProfileFile
    $script:DataDir = Resolve-DataDir $Root -Probe:$Probe
    if (-not $SettingsFile) { $SettingsFile = Join-Path $script:DataDir 'ufc6-launcher-settings.json' }
    $script:StateFile = $SettingsFile
    $script:ModSourceCache = @{}
    foreach ($switch in $script:Cfg.switches) {
        $values = @(Get-SwitchValues $switch)
        if ($values -notcontains [string]$switch.default) {
            throw "Profile: the default '$($switch.default)' of switch '$($switch.id)' is not one of its values."
        }
    }
    foreach ($preset in $script:Cfg.presets) {
        foreach ($pair in (Get-ObjectPairs $preset.set)) {
            $switch = Get-Switch $pair.Name
            if (-not $switch) { throw "Profile: preset '$($preset.id)' names the unknown switch '$($pair.Name)'." }
            if (@(Get-SwitchValues $switch) -notcontains [string]$pair.Value) {
                throw "Profile: preset '$($preset.id)' sets '$($pair.Name)' to the unknown value '$($pair.Value)'."
            }
        }
    }
}

function Get-ProfileBuildText {
    return ('release {0}' -f [string]$script:Cfg.releaseTag)
}

function Get-Switch([string]$Id) {
    return @($script:Cfg.switches | Where-Object { $_.id -eq $Id }) | Select-Object -First 1
}

function Get-SwitchValues($Switch) {
    if ($Switch.type -eq 'choice') { return @($Switch.options | ForEach-Object { [string]$_.value }) }
    return @('off', 'on')
}

# What one value of a switch means: label, marker, explanation, test quote, environment, mods, arguments.
function Get-SwitchPart($Switch, [string]$Value) {
    $part = @{ Label = $Value; Marker = 'info'; Explain = ''; Test = ''; Env = [ordered]@{}; Mods = @(); Args = @(); Replaces = @() }
    $source = $null
    if ($Switch.type -eq 'choice') {
        $source = @($Switch.options | Where-Object { [string]$_.value -eq $Value }) | Select-Object -First 1
        if ($source) { $part.Label = [string]$source.label }
    } elseif ($Switch.type -eq 'toggle') {
        if ($Value -eq 'on') { $source = $Switch.on; $part.Label = 'On' } else { $source = $Switch.off; $part.Label = 'Off' }
    } elseif ($Switch.type -eq 'envset') {
        if ($Value -eq 'on') {
            $part.Label = 'On'
            $part.Marker = [string]$Switch.marker
            $part.Explain = [string]$Switch.explain
            $part.Test = [string]$Switch.note
            foreach ($item in $Switch.items) { $part.Env[[string]$item.name] = [string]$item.value }
        } else {
            $part.Label = 'Off'
            $part.Explain = [string]$Switch.offExplain
        }
        return $part
    }
    if ($source) {
        if ($source.PSObject.Properties['marker']) { $part.Marker = [string]$source.marker }
        if ($source.PSObject.Properties['explain']) { $part.Explain = [string]$source.explain }
        if ($source.PSObject.Properties['note']) { $part.Test = [string]$source.note }
        if ($source.PSObject.Properties['env']) {
            foreach ($pair in (Get-ObjectPairs $source.env)) { $part.Env[$pair.Name] = [string]$pair.Value }
        }
        if ($source.PSObject.Properties['mods']) { $part.Mods = @($source.mods | ForEach-Object { [string]$_ }) }
        if ($source.PSObject.Properties['args']) { $part.Args = @($source.args | ForEach-Object { [string]$_ }) }
        if ($source.PSObject.Properties['replaces']) { $part.Replaces = @($source.replaces | ForEach-Object { [string]$_ }) }
    }
    return $part
}

function Get-MarkerText([string]$Marker) {
    $property = $script:Cfg.markers.PSObject.Properties[$Marker]
    if ($property) { return [string]$property.Value }
    return ''
}

function New-DefaultValues {
    $values = @{}
    foreach ($switch in $script:Cfg.switches) { $values[[string]$switch.id] = [string]$switch.default }
    return $values
}

# Fills in missing switches and replaces values the profile no longer has.
function Repair-Values([hashtable]$Values) {
    $fixed = @{}
    foreach ($switch in $script:Cfg.switches) {
        $id = [string]$switch.id
        $value = [string]$switch.default
        if ($Values -and $Values.ContainsKey($id) -and (@(Get-SwitchValues $switch) -contains [string]$Values[$id])) {
            $value = [string]$Values[$id]
        }
        $fixed[$id] = $value
    }
    return $fixed
}

function Resolve-Preset([string]$Name) {
    $presets = @($script:Cfg.presets)
    $hit = @($presets | Where-Object { $_.id -eq $Name -or $_.label -eq $Name })
    if ($hit.Count -ne 1) { $hit = @($presets | Where-Object { ([string]$_.id).StartsWith($Name, [StringComparison]::OrdinalIgnoreCase) -or ([string]$_.label).StartsWith($Name, [StringComparison]::OrdinalIgnoreCase) }) }
    if ($hit.Count -ne 1) { $hit = @($presets | Where-Object { ([string]$_.id).IndexOf($Name, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or ([string]$_.label).IndexOf($Name, [StringComparison]::OrdinalIgnoreCase) -ge 0 }) }
    if ($hit.Count -ne 1) {
        $known = ($presets | ForEach-Object { "$($_.id) (`"$($_.label)`")" }) -join ', '
        throw "Preset '$Name' is not known (or not unique). Presets: $known"
    }
    return $hit[0]
}

function Set-PresetValues([hashtable]$Values, $Preset) {
    foreach ($pair in (Get-ObjectPairs $Preset.set)) { $Values[$pair.Name] = [string]$pair.Value }
}

# The id of the preset whose every setting equals the current values, or ''.
function Get-MatchingPresetId([hashtable]$Values) {
    foreach ($preset in $script:Cfg.presets) {
        $same = $true
        foreach ($pair in (Get-ObjectPairs $preset.set)) {
            if ([string]$Values[$pair.Name] -ne [string]$pair.Value) { $same = $false; break }
        }
        if ($same) { return [string]$preset.id }
    }
    return ''
}

# ---- Settings file ----------------------------------------------------------------------------------------------

# The folder above the launcher's folder (the root of the extracted package), when the emulator is there.
function Find-EmulatorFolder {
    $exe = [string]$script:Cfg.emulator.executable
    $candidate = Split-Path -Parent $script:BaseDir
    if ($candidate -and (Test-Path -LiteralPath (Join-Path $candidate $exe) -PathType Leaf)) { return $candidate }
    return ''
}

function New-State {
    return @{ EmulatorDir = ''; GameDir = ''; Vals = (New-DefaultValues); ExtraEnv = ''; FirstRun = $false }
}

# A first start: the emulator folder is the folder above the launcher when the emulator is there, the game
# folder is empty until chosen, and the switches are those of the profile's first preset.
function New-FirstState {
    $state = New-State
    $state.FirstRun = $true
    $state.EmulatorDir = Find-EmulatorFolder
    $first = @($script:Cfg.presets) | Select-Object -First 1
    if ($first) { Set-PresetValues $state.Vals $first }
    return $state
}

function Read-State {
    if (-not (Test-Path -LiteralPath $script:StateFile -PathType Leaf)) { return (New-FirstState) }
    try {
        $state = New-State
        $saved = Read-JsonFile $script:StateFile
        $state.EmulatorDir = [string]$saved.emulatorDir
        $state.GameDir = [string]$saved.gameDir
        $state.ExtraEnv = [string]$saved.extraEnv
        $values = @{}
        foreach ($pair in (Get-ObjectPairs $saved.values)) { $values[$pair.Name] = [string]$pair.Value }
        $state.Vals = Repair-Values $values
        # The package was moved or replaced: the remembered emulator folder is gone, the one above is there.
        $exe = [string]$script:Cfg.emulator.executable
        if (-not $state.EmulatorDir -or -not (Test-Path -LiteralPath (Join-Path $state.EmulatorDir $exe) -PathType Leaf)) {
            $found = Find-EmulatorFolder
            if ($found) { $state.EmulatorDir = $found }
        }
        return $state
    } catch {
        return (New-FirstState)
    }
}

function Save-State([hashtable]$State) {
    $values = [ordered]@{}
    foreach ($switch in $script:Cfg.switches) { $values[[string]$switch.id] = [string]$State.Vals[[string]$switch.id] }
    $document = [ordered]@{
        schema      = 1
        note        = 'Written by the UFC 6 launcher. Delete this file to start again with the defaults.'
        emulatorDir = [string]$State.EmulatorDir
        gameDir     = [string]$State.GameDir
        preset      = (Get-MatchingPresetId $State.Vals)
        values      = $values
        extraEnv    = [string]$State.ExtraEnv
    }
    $text = ($document | ConvertTo-Json -Depth 5)
    $folder = Split-Path -Parent $script:StateFile
    if ($folder -and -not (Test-Path -LiteralPath $folder)) { [void](New-Item -ItemType Directory -Path $folder -Force) }
    [IO.File]::WriteAllText($script:StateFile, $text + "`r`n", $script:Utf8NoBom)
}

# ---- What is in the folders -------------------------------------------------------------------------------------

function Get-EmulatorInfo([string]$Dir) {
    $info = @{ Dir = $Dir; Exe = ''; Found = $false; Sha256 = ''; Short = ''; WriteTime = $null; WriteTimeUtc = $null
               FileTime = [long]0; Length = [long]0; MatchesProfile = $false; KnownListed = $false; SourceRevision = ''; Text = 'Not chosen yet.' }
    if (-not $Dir) { return $info }
    try {
        $exe = Join-Path $Dir ([string]$script:Cfg.emulator.executable)
        $info.Exe = $exe
        if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
            $info.Text = "$($script:Cfg.emulator.executable) is not in this folder."
            return $info
        }
        $file = Get-Item -LiteralPath $exe
        $info.Found = $true
        $info.Length = [long]$file.Length
        $info.WriteTime = $file.LastWriteTime
        $info.WriteTimeUtc = $file.LastWriteTimeUtc
        $info.FileTime = $file.LastWriteTimeUtc.ToFileTimeUtc()
        $key = '{0}|{1}|{2}' -f $file.FullName, $file.Length, $info.FileTime
        if (-not $script:ShaCache.ContainsKey($key)) { $script:ShaCache[$key] = Get-Sha256 $file.FullName }
        $info.Sha256 = $script:ShaCache[$key]
        $info.Short = $info.Sha256.Substring(0, 8)
        # The release names its executables by SHA-256; an empty list means "no verdict".
        $known = @($script:Cfg.knownExeSha256 | Where-Object { $_ } | ForEach-Object { ([string]$_).ToUpperInvariant() })
        $info.KnownListed = ($known.Count -gt 0)
        $info.MatchesProfile = ($known -contains $info.Sha256)
        $buildInfo = Join-Path $Dir 'BUILD-INFO.json'
        if (Test-Path -LiteralPath $buildInfo -PathType Leaf) {
            try {
                $build = Read-JsonFile $buildInfo
                $name = [string]$script:Cfg.emulator.executable
                if (@($build.files | Where-Object { $_.path -eq $name -and $_.sha256 -eq $info.Sha256 }).Count) {
                    $info.SourceRevision = [string]$build.source_revision
                }
            } catch { }
        }
        $which = ''
        if ($info.MatchesProfile) { $which = ' (matches this release)' }
        elseif ($info.KnownListed) { $which = ' (another build: the switches may not exist there)' }
        $info.Text = 'exe {0}, written {1}, {2}{3}' -f $info.Short, (Format-Time $info.WriteTime), (Format-Size $info.Length), $which
    } catch {
        $info.Found = $false
        $info.Text = 'Cannot read this folder: ' + $_.Exception.Message
    }
    return $info
}

function Get-GameInfo([string]$Dir) {
    $info = @{ Dir = $Dir; Found = $false; HasEboot = $false; EbootBytes = [long]0; TitleId = ''; Version = ''; Name = ''
               TitleMatches = $false; VersionMatches = $false; Text = 'Not chosen yet.' }
    if (-not $Dir) { return $info }
    try {
        if (-not (Test-Path -LiteralPath $Dir -PathType Container)) { $info.Text = 'This folder does not exist.'; return $info }
        $eboot = Join-Path $Dir 'eboot.bin'
        if (Test-Path -LiteralPath $eboot -PathType Leaf) {
            $info.HasEboot = $true
            $info.EbootBytes = [long](Get-Item -LiteralPath $eboot).Length
        }
        $paramFile = Join-Path $Dir 'sce_sys\param.json'
        if (Test-Path -LiteralPath $paramFile -PathType Leaf) {
            $param = Read-JsonFile $paramFile
            $info.TitleId = [string]$param.titleId
            $info.Version = [string]$param.contentVersion
            try {
                $localized = $param.localizedParameters
                $language = [string]$localized.defaultLanguage
                $info.Name = [string]$localized.PSObject.Properties[$language].Value.titleName
            } catch { }
        }
        $info.TitleMatches = ($info.TitleId -eq [string]$script:Cfg.title.id)
        $info.VersionMatches = ($info.Version -eq [string]$script:Cfg.title.version)
        $info.Found = ($info.HasEboot -and $info.TitleId -ne '')
        if (-not $info.HasEboot) {
            $info.Text = 'eboot.bin is not in this folder (pick the extracted game folder).'
        } elseif (-not $info.TitleId) {
            $info.Text = 'eboot.bin found, but sce_sys\param.json is missing or unreadable.'
        } else {
            $verdict = 'title and version match the profile'
            if (-not $info.TitleMatches) { $verdict = "NOT $($script:Cfg.title.id): the profile does not apply" }
            elseif (-not $info.VersionMatches) { $verdict = "the title mods are for version $($script:Cfg.title.version)" }
            $info.Text = '{0} version {1}, eboot.bin {2} ({3})' -f $info.TitleId, $info.Version, (Format-Size $info.EbootBytes), $verdict
        }
    } catch {
        $info.Found = $false
        $info.Text = 'Cannot read this folder: ' + $_.Exception.Message
    }
    return $info
}

function Get-FloatModeOfEnvironment($Environment) {
    $text = ''
    if ($Environment.Contains('KYTY_RELAXED_FLOAT')) { $text = [string]$Environment['KYTY_RELAXED_FLOAT'] }
    if ($text -match '^[1-3]$') { return [int]$text }
    return 0
}

function Get-CacheFolder($Emulator) {
    return (Join-Path $Emulator.Dir ([string]$script:Cfg.emulator.cacheFolder))
}

# The drive that holds the caches (the cache folder may be a junction to another drive).
function Get-CacheDriveInfo($Emulator) {
    $result = @{ Root = ''; FreeBytes = [long]-1; Text = '' }
    try {
        if (-not $Emulator.Dir) { return $result }
        $path = Get-CacheFolder $Emulator
        if (Test-Path -LiteralPath $path) {
            $item = Get-Item -LiteralPath $path -Force
            if ($item.LinkType -and $item.Target) { $path = @($item.Target)[0] }
        } else {
            $path = $Emulator.Dir
        }
        $root = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($path))
        $drive = New-Object IO.DriveInfo($root)
        $result.Root = $root
        $result.FreeBytes = [long]$drive.AvailableFreeSpace
        $result.Text = '{0} {1} free' -f $root.TrimEnd('\'), (Format-Size $result.FreeBytes)
    } catch { $result.Text = 'free space unknown' }
    return $result
}

# The shader store of one float mode: <title>.shaders + <title>.bin, or <title>.f<n>.* for a relaxed mode.
# The store begins with the write time of the executable that made it; another write time makes it cold.
function Get-StoreInfo($Emulator, [int]$FloatMode) {
    $suffix = ''
    if ($FloatMode -gt 0) { $suffix = ".f$FloatMode" }
    $title = [string]$script:Cfg.title.id
    $info = @{ FloatMode = $FloatMode; State = 'no-emulator'; ShadersName = "$title$suffix.shaders"; BinName = "$title$suffix.bin"
               ShadersPath = ''; BinPath = ''; ShadersBytes = [long]0; BinBytes = [long]0; ShadersTime = $null; BinTime = $null
               Stamp = [long]0; StampMatches = $false; StampTimeUtc = $null; BinDriver = ''; Lines = @(); Summary = '' }
    $mode = 'exact float mode'
    if ($FloatMode -gt 0) { $mode = "float mode $FloatMode" }
    if (-not $Emulator.Found) {
        $info.Summary = "$mode`: no emulator folder chosen"
        $info.Lines = @($info.Summary)
        return $info
    }
    $folder = Get-CacheFolder $Emulator
    $info.ShadersPath = Join-Path $folder $info.ShadersName
    $info.BinPath = Join-Path $folder $info.BinName
    $lines = New-Object System.Collections.Generic.List[string]
    try {
        if (-not (Test-Path -LiteralPath $info.ShadersPath -PathType Leaf)) {
            $info.State = 'missing'
            $lines.Add("$($info.ShadersName): not there. The first run compiles every shader while you play.")
        } else {
            $file = Get-Item -LiteralPath $info.ShadersPath
            $info.ShadersBytes = [long]$file.Length
            $info.ShadersTime = $file.LastWriteTime
            $head = Read-FirstBytes $info.ShadersPath 8
            if ($head.Length -eq 8) {
                $info.Stamp = [BitConverter]::ToInt64($head, 0)
                try { $info.StampTimeUtc = [DateTime]::FromFileTimeUtc($info.Stamp) } catch { }
            }
            $info.StampMatches = ($info.Stamp -ne 0 -and $info.Stamp -eq $Emulator.FileTime)
            $lines.Add(('{0}: {1}, written {2}' -f $info.ShadersName, (Format-Size $info.ShadersBytes), (Format-Time $info.ShadersTime)))
            if ($info.StampMatches) {
                $info.State = 'warm'
                $lines.Add('  stamp matches the executable''s write time: the emulator can reuse it.')
            } else {
                $info.State = 'stale'
                $stampText = 'unreadable'
                if ($info.StampTimeUtc) { $stampText = (Format-Time $info.StampTimeUtc) + ' UTC' }
                $lines.Add(('  STAMP DIFFERS: the store was written by an executable with write time {0}; this one has {1} UTC.' -f $stampText, (Format-Time $Emulator.WriteTimeUtc)))
                $lines.Add('  The emulator starts the store over: the first run compiles every shader while you play.')
            }
        }
        if (Test-Path -LiteralPath $info.BinPath -PathType Leaf) {
            $file = Get-Item -LiteralPath $info.BinPath
            $info.BinBytes = [long]$file.Length
            $info.BinTime = $file.LastWriteTime
            $header = [Text.Encoding]::ASCII.GetString((Read-FirstBytes $info.BinPath 120))
            $header = ($header -split "`n")[0]
            if ($header -match '^KytyPC2:([0-9a-f]{8}):([0-9a-f]{8}):([0-9a-f]{8}):') {
                $vendor = $Matches[1].Substring(4); $device = $Matches[2].Substring(4)
                $version = [long][Convert]::ToUInt32($Matches[3], 16)
                $info.BinDriver = "device $vendor`:$device"
                if ($vendor -eq '10de') { $info.BinDriver += (', NVIDIA driver {0}.{1:00}' -f ($version -shr 22), (($version -shr 14) -band 0xff)) }
            }
            $driver = ''
            if ($info.BinDriver) { $driver = " (written for $($info.BinDriver))" }
            $lines.Add(('{0}: {1}, written {2}{3}' -f $info.BinName, (Format-Size $info.BinBytes), (Format-Time $info.BinTime), $driver))
        } else {
            $lines.Add("$($info.BinName): not there (the Vulkan pipeline cache of this float mode).")
        }
    } catch {
        $info.State = 'missing'
        $lines.Add('Cannot read the store: ' + $_.Exception.Message)
    }
    switch ($info.State) {
        'warm' { $info.Summary = '{0}: present, {1}, stamp matches the exe' -f $mode, (Format-Size $info.ShadersBytes) }
        'stale' { $info.Summary = "$mode`: present, but its stamp differs from the exe (cold)" }
        default { $info.Summary = "$mode`: no store yet (cold)" }
    }
    $info.Lines = $lines.ToArray()
    return $info
}

# Where the NVIDIA driver keeps its own shader cache. Read-only; nothing is ever changed here.
function Get-NvidiaCacheInfo {
    $info = @{ Found = $false; Path = ''; Shown = ''; Files = 0; Bytes = [long]0; Newest = $null; Oldest = $null; Lines = @() }
    $lines = New-Object System.Collections.Generic.List[string]
    try {
        $override = [string]$env:__GL_SHADER_DISK_CACHE_PATH
        if ($override) {
            $info.Path = $override
            $info.Shown = $override
            $lines.Add("Location: $override (set by __GL_SHADER_DISK_CACHE_PATH)")
        } else {
            $root = Join-Path $env:LOCALAPPDATA 'NVIDIA'
            $shown = '%LOCALAPPDATA%\NVIDIA\GLCache'
            if (Test-Path -LiteralPath $root) {
                $item = Get-Item -LiteralPath $root -Force
                if ($item.LinkType -and $item.Target) {
                    $root = @($item.Target)[0]
                    $shown = (Join-Path $root 'GLCache') + '  (%LOCALAPPDATA%\NVIDIA is a ' + $item.LinkType.ToString().ToLowerInvariant() + ' to ' + $root + ')'
                }
            }
            $info.Path = Join-Path $root 'GLCache'
            $info.Shown = $shown
            $lines.Add("Location: $shown")
        }
        if (Test-Path -LiteralPath $info.Path -PathType Container) {
            $info.Found = $true
            $files = @(Get-ChildItem -LiteralPath $info.Path -Recurse -File -Force -ErrorAction SilentlyContinue)
            $info.Files = $files.Count
            if ($files.Count) {
                $info.Bytes = [long](($files | Measure-Object Length -Sum).Sum)
                $sorted = @($files | Sort-Object LastWriteTime)
                $info.Oldest = $sorted[0].LastWriteTime
                $info.Newest = $sorted[$sorted.Count - 1].LastWriteTime
            }
            $lines.Add(('Content: {0} files, {1}; oldest {2}, newest {3}' -f $info.Files, (Format-Size $info.Bytes), (Format-Time $info.Oldest), (Format-Time $info.Newest)))
            $seconds = [Diagnostics.Stopwatch]::GetTimestamp() / [double][Diagnostics.Stopwatch]::Frequency
            $started = (Get-Date).AddSeconds(-$seconds)
            $logon = $null
            try {
                $session = [Diagnostics.Process]::GetCurrentProcess().SessionId
                $shell = @(Get-Process -Name explorer -ErrorAction SilentlyContinue | Where-Object { $_.SessionId -eq $session } | Sort-Object StartTime) | Select-Object -First 1
                if ($shell) { $logon = $shell.StartTime }
            } catch { }
            $since = $started
            $sinceText = 'Windows started ' + (Format-Time $started)
            if ($logon) { $since = $logon; $sinceText += ', this desktop session ' + (Format-Time $logon) }
            $lines.Add($sinceText)
            if ($info.Files -eq 0) {
                $lines.Add('State: EMPTY. The first run compiles in the driver again (long hitches at new shaders).')
            } elseif ($info.Oldest -gt $since) {
                $lines.Add('State: no file is older than this desktop session: the cache was emptied or is new. The first run')
                $lines.Add('       after it compiles in the driver again, even with a matching shader store.')
            } else {
                $lines.Add('State: holds files from before this desktop session (it was kept).')
            }
        } else {
            $lines.Add('The folder does not exist (no NVIDIA card, or the driver keeps its cache elsewhere).')
        }
    } catch {
        $lines.Add('Cannot read the driver cache folder: ' + $_.Exception.Message)
    }
    $lines.Add('The launcher only reports this folder. It never changes it, nor any driver setting.')
    $info.Lines = $lines.ToArray()
    return $info
}

# Card name and driver version (slow: asked only by the report and the Shaders page).
function Get-GpuText {
    if ($null -ne $script:GpuCache) { return $script:GpuCache }
    $lines = New-Object System.Collections.Generic.List[string]
    try {
        foreach ($card in @(Get-CimInstance Win32_VideoController -ErrorAction Stop)) {
            $text = '{0}, driver {1}' -f $card.Name, $card.DriverVersion
            if ([string]$card.Name -match 'NVIDIA' -and ([string]$card.DriverVersion -replace '\.', '') -match '(\d{3})(\d{2})$') {
                $text += ' (NVIDIA {0}.{1})' -f $Matches[1], $Matches[2]
            }
            $lines.Add($text)
        }
    } catch { $lines.Add('not read: ' + $_.Exception.Message) }
    $script:GpuCache = $lines.ToArray()
    return $script:GpuCache
}

# ---- Title patch file ---------------------------------------------------------------------------------------------

function Get-ModSource($Source) {
    $id = [string]$Source.id
    if (-not $script:ModSourceCache.ContainsKey($id)) {
        $path = [string]$Source.file
        if (-not [IO.Path]::IsPathRooted($path)) { $path = Join-Path (Join-Path $script:BaseDir 'data') $path }
        $script:ModSourceCache[$id] = @{ Id = $id; Path = $path; Document = (Read-JsonFile $path) }
    }
    return $script:ModSourceCache[$id]
}

# The catalogue entry of a title mod (profile: modInfo).
function Get-ModEntry([string]$Id) {
    return (@($script:Cfg.modInfo | Where-Object { [string]$_.id -eq $Id }) | Select-Object -First 1)
}

# The mod a catalogue id names: the mod with exactly that name, in the first mod file that has it.
function Find-Mod([string]$Id) {
    $entry = Get-ModEntry $Id
    if (-not $entry) { throw "Title mod '$Id' is not in the profile's modInfo list." }
    $name = [string]$entry.name
    foreach ($source in $script:Cfg.modSources) {
        $loaded = Get-ModSource $source
        $hits = @($loaded.Document.mods | Where-Object { [string]$_.name -ceq $name })
        if ($hits.Count -gt 1) { throw "Title mod '$Id' is $($hits.Count) times in $($loaded.Path)." }
        if ($hits.Count -eq 1) {
            $document = $loaded.Document
            if ([string]$document.id -ne [string]$script:Cfg.title.id -or [string]$document.version -ne [string]$script:Cfg.title.version) {
                throw "Mod file $($loaded.Path) is for $($document.id) $($document.version), not for the profile's title."
            }
            return @{ Prefix = $Id; Source = $loaded.Id; SourcePath = $loaded.Path; Mod = $hits[0]; Name = $name; Plain = [string]$entry.plain }
        }
    }
    throw "Title mod '$Id' ($name) is in none of the mod files."
}

# The mods go into the patch file in the order of the catalogue.
function Get-ModOrderIndex([string]$Id) {
    $index = 0
    foreach ($entry in $script:Cfg.modInfo) {
        if ([string]$entry.id -eq $Id) { return $index }
        $index++
    }
    return 999
}

function Get-ModSpans($Mod) {
    foreach ($write in $Mod.memory) {
        $offset = [Convert]::ToInt64((([string]$write.offset) -replace '^0[xX]', ''), 16)
        [pscustomobject]@{ Low = $offset; High = $offset + ([string]$write.on).Length / 2 }
    }
}

function ConvertTo-JsonText([string]$Text) {
    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append('"')
    foreach ($char in $Text.ToCharArray()) {
        $code = [int]$char
        if ($char -eq '"') { [void]$builder.Append('\"') }
        elseif ($char -eq '\') { [void]$builder.Append('\\') }
        elseif ($code -eq 10) { [void]$builder.Append('\n') }
        elseif ($code -eq 13) { [void]$builder.Append('\r') }
        elseif ($code -eq 9) { [void]$builder.Append('\t') }
        elseif ($code -eq 8) { [void]$builder.Append('\b') }
        elseif ($code -eq 12) { [void]$builder.Append('\f') }
        elseif ($code -lt 32) { [void]$builder.Append(('\u{0:x4}' -f $code)) }
        else { [void]$builder.Append($char) }
    }
    [void]$builder.Append('"')
    return $builder.ToString()
}

# JSON text as Python's json.dumps(indent=4, ensure_ascii=False) writes it: the form of the patch files in the
# patches folder of the release, so that the same mods give the same file.
function ConvertTo-PatchJson($Value, [int]$Level = 0) {
    $inner = ' ' * (4 * ($Level + 1))
    $outer = ' ' * (4 * $Level)
    if ($null -eq $Value) { return 'null' }
    if ($Value -is [bool]) { if ($Value) { return 'true' } else { return 'false' } }
    if ($Value -is [string]) { return (ConvertTo-JsonText $Value) }
    if ($Value -is [int] -or $Value -is [long] -or $Value -is [double] -or $Value -is [decimal]) {
        return ([IConvertible]$Value).ToString($script:Inv)
    }
    $pairs = $null
    if ($Value -is [Collections.IDictionary]) {
        $pairs = @(foreach ($key in $Value.Keys) { [pscustomobject]@{ Name = [string]$key; Value = $Value[$key] } })
    } elseif ($Value -is [System.Management.Automation.PSCustomObject]) {
        $pairs = @(Get-ObjectPairs $Value)
    }
    if ($null -ne $pairs) {
        if ($pairs.Count -eq 0) { return '{}' }
        $items = foreach ($pair in $pairs) { $inner + (ConvertTo-JsonText $pair.Name) + ': ' + (ConvertTo-PatchJson $pair.Value ($Level + 1)) }
        return "{`n" + ($items -join ",`n") + "`n$outer}"
    }
    $list = @($Value)
    if ($list.Count -eq 0) { return '[]' }
    $items = foreach ($item in $list) { $inner + (ConvertTo-PatchJson $item ($Level + 1)) }
    return "[`n" + ($items -join ",`n") + "`n$outer]"
}

# The patch document for the chosen prefixes: the title's id, version and process, then the mods, all enabled.
# Refuses mods that write the same bytes (alternatives of one site) and malformed byte strings.
function New-PatchPlan([string[]]$Prefixes) {
    $result = @{ Mods = @(); Problems = @(); Bytes = $null; Sha256 = ''; Text = '' }
    $problems = New-Object System.Collections.Generic.List[string]
    $found = New-Object System.Collections.Generic.List[object]
    $position = 0
    $ordered = @($Prefixes | Select-Object -Unique | ForEach-Object { [pscustomobject]@{ Prefix = $_; Order = (Get-ModOrderIndex $_); Position = ($position++) } } | Sort-Object Order, Position)
    foreach ($entry in $ordered) {
        try { $found.Add((Find-Mod $entry.Prefix)) } catch { $problems.Add($_.Exception.Message) }
    }
    $taken = New-Object System.Collections.Generic.List[object]
    $documents = New-Object System.Collections.Generic.List[object]
    foreach ($hit in $found) {
        $bad = $false
        foreach ($write in $hit.Mod.memory) {
            $off = [string]$write.off; $on = [string]$write.on
            if ($off.Length -eq 0 -or $off.Length -ne $on.Length -or ($off.Length % 2) -ne 0 -or $off -notmatch '^[0-9a-fA-F]+$' -or $on -notmatch '^[0-9a-fA-F]+$' -or [string]$write.offset -notmatch '^0[xX][0-9a-fA-F]+$') {
                $problems.Add("Title mod '$($hit.Prefix)' has a malformed write at $($write.offset).")
                $bad = $true
            }
        }
        if ($bad) { continue }
        foreach ($span in @(Get-ModSpans $hit.Mod)) {
            foreach ($other in $taken) {
                if ($span.Low -lt $other.High -and $other.Low -lt $span.High) {
                    $problems.Add(('Mods {0} and {1} write the same bytes (0x{2:x}): they are alternatives, enable one.' -f $other.Prefix, $hit.Prefix, $span.Low))
                    $bad = $true
                }
            }
        }
        if ($bad) { continue }
        foreach ($span in @(Get-ModSpans $hit.Mod)) { $taken.Add([pscustomobject]@{ Low = $span.Low; High = $span.High; Prefix = $hit.Prefix }) }
        $copy = [ordered]@{}
        foreach ($pair in (Get-ObjectPairs $hit.Mod)) { $copy[$pair.Name] = $pair.Value }
        $copy['enabled'] = $true
        $documents.Add($copy)
    }
    $result.Mods = $found.ToArray()
    $result.Problems = $problems.ToArray()
    if ($problems.Count -eq 0 -and $documents.Count -gt 0) {
        $document = [ordered]@{
            id      = [string]$script:Cfg.title.id
            version = [string]$script:Cfg.title.version
            process = [string]$script:Cfg.title.process
            mods    = $documents.ToArray()
        }
        $result.Text = ConvertTo-PatchJson $document
        # The text form of the release's own patch files: a final newline and CRLF line ends, when the profile says so.
        if ($script:Cfg.emulator.patchFinalNewline) { $result.Text += "`n" }
        if ([string]$script:Cfg.emulator.patchNewline -eq 'crlf') { $result.Text = $result.Text.Replace("`n", "`r`n") }
        $body = $script:Utf8NoBom.GetBytes($result.Text)
        if ($script:Cfg.emulator.patchBom) { $body = [byte[]](@(0xEF, 0xBB, 0xBF) + $body) }
        $result.Bytes = [byte[]]$body
        $result.Sha256 = Get-Sha256OfBytes $result.Bytes
    }
    return $result
}

function Get-PatchRecordFile { return (Join-Path $script:DataDir 'generated\patch-records.json') }

function Read-PatchRecords {
    $records = @{}
    $file = Get-PatchRecordFile
    if (Test-Path -LiteralPath $file -PathType Leaf) {
        try { foreach ($pair in (Get-ObjectPairs (Read-JsonFile $file))) { $records[$pair.Name] = [string]$pair.Value } } catch { }
    }
    return $records
}

# Writes the patch file. A file there that the launcher did not write itself is kept once, beside it, as
# <name>.backup-<date>-<time>; a file the launcher wrote is replaced. Returns what happened, in words.
function Write-PatchFile($Plan) {
    if (-not $Plan.PatchPath -or $null -eq $Plan.Patch.Bytes) { return 'No title patch file is needed.' }
    $path = [string]$Plan.PatchPath
    $folder = Split-Path -Parent $path
    if (-not (Test-Path -LiteralPath $folder)) { [void](New-Item -ItemType Directory -Path $folder -Force) }
    $records = Read-PatchRecords
    $action = 'written'
    $kept = ''
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        $existing = Get-Sha256 $path
        if ($existing -eq $Plan.Patch.Sha256) {
            $action = 'unchanged'
        } elseif ($records.ContainsKey($path) -and $records[$path] -eq $existing) {
            $action = 'replaced (the old file was the launcher''s own)'
        } else {
            $backup = '{0}.backup-{1}' -f $path, (Get-Date).ToString('yyyyMMdd-HHmmss')
            Copy-Item -LiteralPath $path -Destination $backup
            $action = 'replaced'
            $kept = " (the file that was there is kept as $backup)"
        }
    }
    if ($action -ne 'unchanged') { [IO.File]::WriteAllBytes($path, $Plan.Patch.Bytes) }
    $records[$path] = $Plan.Patch.Sha256
    $recordFolder = Split-Path -Parent (Get-PatchRecordFile)
    if (-not (Test-Path -LiteralPath $recordFolder)) { [void](New-Item -ItemType Directory -Path $recordFolder -Force) }
    $ordered = [ordered]@{}
    foreach ($key in ($records.Keys | Sort-Object)) { $ordered[$key] = $records[$key] }
    [IO.File]::WriteAllText((Get-PatchRecordFile), ($ordered | ConvertTo-Json), $script:Utf8NoBom)
    return "Title patch file ${action}: $path$kept"
}

# ---- The plan of a start ------------------------------------------------------------------------------------------

function ConvertFrom-ExtraEnvironment([string]$Text) {
    $result = @{ Pairs = [ordered]@{}; Problems = @() }
    $problems = New-Object System.Collections.Generic.List[string]
    foreach ($piece in ([string]$Text -split ';')) {
        $piece = $piece.Trim()
        if (-not $piece) { continue }
        if ($piece -match '^([A-Za-z_][A-Za-z0-9_]*)=(.*)$') {
            $result.Pairs[$Matches[1]] = $Matches[2]
        } else {
            $problems.Add("Extra environment: '$piece' is not NAME=VALUE.")
        }
    }
    $result.Problems = $problems.ToArray()
    return $result
}

# Everything a start would use. Reads only; writes nothing.
function New-Plan([hashtable]$State) {
    $problems = New-Object System.Collections.Generic.List[string]
    $warnings = New-Object System.Collections.Generic.List[string]
    $emulatorProfile = $script:Cfg.emulator
    $values = Repair-Values $State.Vals
    $emulator = Get-EmulatorInfo ([string]$State.EmulatorDir)
    $game = Get-GameInfo ([string]$State.GameDir)
    $stamp = (Get-Date).ToString('yyyyMMdd-HHmmss')
    $logs = Join-Path $script:DataDir 'logs'
    $runBase = Join-Path $logs "ufc6-$stamp"

    if (-not $emulator.Found) { $problems.Add('Emulator folder: ' + $emulator.Text) }
    elseif ($emulator.KnownListed -and -not $emulator.MatchesProfile) {
        $warnings.Add("The executable ($($emulator.Short)) is another build than $(Get-ProfileBuildText): the switches may not exist there. An emulator ignores the switches it does not know.")
    }
    if (-not $game.Found) { $problems.Add('Game folder: ' + $game.Text) }
    elseif (-not $game.TitleMatches) { $problems.Add("Game folder: this is $($game.TitleId), the profile is for $($script:Cfg.title.id).") }

    # Environment, arguments and mods, in the order of the profile's switches.
    $environment = [ordered]@{}
    $owner = @{}
    foreach ($pair in (Get-ObjectPairs $emulatorProfile.environment)) { $environment[$pair.Name] = [string]$pair.Value; $owner[$pair.Name] = 'profile' }
    $arguments = New-Object System.Collections.Generic.List[string]
    $arguments.Add('--game'); $arguments.Add([string]$State.GameDir)
    foreach ($argument in $emulatorProfile.arguments) { $arguments.Add([string]$argument) }
    $prefixes = New-Object System.Collections.Generic.List[string]
    $settings = New-Object System.Collections.Generic.List[object]
    foreach ($switch in $script:Cfg.switches) {
        $id = [string]$switch.id
        $part = Get-SwitchPart $switch $values[$id]
        $settings.Add([pscustomobject]@{ Id = $id; Label = [string]$switch.label; Value = $values[$id]; ValueLabel = $part.Label; Marker = $part.Marker; MarkerText = (Get-MarkerText $part.Marker) })
        if ($part.Marker -eq 'unproven') { $warnings.Add("'$($switch.label)' is on: $(Get-MarkerText 'unproven').") }
        foreach ($name in $part.Env.Keys) {
            $value = ([string]$part.Env[$name]).Replace('{run}', $runBase).Replace('{logs}', $logs)
            if ($environment.Contains($name) -and $environment[$name] -ne $value -and $part.Replaces -notcontains $name) {
                $warnings.Add("$name is set by '$($owner[$name])' and by '$id': '$id' wins ($value).")
            }
            $environment[$name] = $value
            $owner[$name] = $id
        }
        foreach ($argument in $part.Args) { $arguments.Add($argument) }
        foreach ($prefix in $part.Mods) { $prefixes.Add($prefix) }
    }
    $extra = ConvertFrom-ExtraEnvironment ([string]$State.ExtraEnv)
    foreach ($problem in $extra.Problems) { $problems.Add($problem) }
    foreach ($name in $extra.Pairs.Keys) {
        if ($environment.Contains($name) -and $environment[$name] -ne $extra.Pairs[$name]) {
            $warnings.Add("Extra environment replaces $name=$($environment[$name]) (from '$($owner[$name])') with $($extra.Pairs[$name]).")
        }
        $environment[$name] = [string]$extra.Pairs[$name]
        $owner[$name] = 'extra environment'
    }
    if ($emulatorProfile.ownTempFolder) {
        $temp = Join-Path $script:DataDir 'tmp'
        $environment['TEMP'] = $temp
        $environment['TMP'] = $temp
    }

    # Variables of the calling process that must not reach the game.
    $cleared = New-Object System.Collections.Generic.List[string]
    foreach ($name in @([Environment]::GetEnvironmentVariables('Process').Keys | Sort-Object)) {
        $drop = (@($emulatorProfile.clearVariables) -contains $name)
        foreach ($prefix in $emulatorProfile.clearPrefixes) { if (([string]$name).StartsWith([string]$prefix, [StringComparison]::OrdinalIgnoreCase)) { $drop = $true } }
        if ($drop -and -not $environment.Contains($name)) { $cleared.Add([string]$name) }
    }

    # Title patch file.
    $patch = @{ Mods = @(); Problems = @(); Bytes = $null; Sha256 = ''; Text = '' }
    $patchPath = ''
    if ($prefixes.Count) {
        $patch = New-PatchPlan $prefixes.ToArray()
        foreach ($problem in $patch.Problems) { $problems.Add($problem) }
        $patchPath = Join-Path $script:DataDir ([string]$emulatorProfile.patchFile)
        $arguments.Add('--game-patch'); $arguments.Add($patchPath)
        if ($game.Found -and $game.TitleMatches -and -not $game.VersionMatches) {
            $problems.Add("The title mods are for version $($script:Cfg.title.version); this game is $($game.Version). The emulator would stop at 'cheat file does not match the loaded game'. Turn the title mods off or use that version of the game.")
        }
    } elseif ($game.Found -and $game.TitleMatches -and -not $game.VersionMatches) {
        $warnings.Add("The game is version $($game.Version); these settings are for $($script:Cfg.title.version).")
    }

    # Shader store and free space.
    $floatMode = Get-FloatModeOfEnvironment $environment
    $store = Get-StoreInfo $emulator $floatMode
    if ($emulator.Found -and $store.State -ne 'warm') {
        $warnings.Add("Shader store ($($store.Summary)): this run compiles shaders while you play. See the Shaders page.")
    }
    $drive = Get-CacheDriveInfo $emulator
    if ($drive.FreeBytes -ge 0) {
        if ($drive.FreeBytes -lt ([long]$emulatorProfile.freeSpaceStopGiB * 1GB)) {
            $problems.Add("Only $($drive.Text) on the drive that holds the caches (at least $($emulatorProfile.freeSpaceStopGiB) GiB are needed).")
        } elseif ($drive.FreeBytes -lt ([long]$emulatorProfile.freeSpaceWarnGiB * 1GB)) {
            $warnings.Add("$($drive.Text) on the drive that holds the caches (less than $($emulatorProfile.freeSpaceWarnGiB) GiB).")
        }
    }

    # Command line. With the console log the emulator runs under cmd.exe, which writes its output to the file.
    $keepLog = ($values.ContainsKey('consoleLog') -and $values['consoleLog'] -eq 'on')
    $consoleLog = ''
    if ($keepLog) { $consoleLog = "$runBase.console.log" }
    $command = '"{0}" {1}' -f $emulator.Exe, (ConvertTo-ArgumentString $arguments.ToArray())
    $application = $emulator.Exe
    $processLine = $command
    if ($keepLog -and ($command + $consoleLog).Contains('%')) {
        $warnings.Add('A path holds a % sign: cmd.exe would change it, so this run keeps no console log.')
        $consoleLog = ''
    }
    if ($consoleLog) {
        $application = Join-Path $env:SystemRoot 'System32\cmd.exe'
        $processLine = '"{0}" /d /v:off /s /c "{1} >"{2}" 2>&1"' -f $application, $command, $consoleLog
    }
    $running = @(Get-Process -Name ([string]$emulatorProfile.processName) -ErrorAction SilentlyContinue)
    if ($running.Count) {
        $warnings.Add("An emulator process is running now (process id $(($running | ForEach-Object { $_.Id }) -join ', ')): Launch refuses to start a second one.")
    }

    return @{
        Stamp = $stamp; Problems = $problems.ToArray(); Warnings = $warnings.ToArray()
        Emulator = $emulator; Game = $game; Vals = $values; PresetId = (Get-MatchingPresetId $values)
        Settings = $settings.ToArray(); Environment = $environment; Cleared = $cleared.ToArray()
        Arguments = $arguments.ToArray(); CommandLine = $command; Application = $application; ProcessLine = $processLine
        WorkingDirectory = [string]$State.EmulatorDir
        Patch = $patch; PatchPath = $patchPath
        FloatMode = $floatMode; Store = $store; Drive = $drive
        RunBase = $runBase; LogsFolder = $logs; ConsoleLog = $consoleLog; Running = $running.Count
        ExtraEnv = [string]$State.ExtraEnv
    }
}

function Get-PresetLabel([string]$Id) {
    if (-not $Id) { return 'Custom (differs from every preset)' }
    return [string](@($script:Cfg.presets | Where-Object { $_.id -eq $Id })[0].label)
}

# The plan as text: the dry run, and the record written beside the console log at a start.
function Format-Plan($Plan, [string]$Heading = 'DRY RUN: nothing is started and nothing is written.') {
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("UFC 6 launcher - $Heading")
    $lines.Add('')
    $lines.Add("Profile            $($script:CfgFile)")
    $lines.Add("                   $(Get-ProfileBuildText)")
    $lines.Add("Data folder        $($script:DataDir)")
    $lines.Add("Preset             $(Get-PresetLabel $Plan.PresetId)")
    $lines.Add("Emulator folder    $($Plan.Emulator.Dir)")
    $lines.Add("                   $($Plan.Emulator.Text)")
    if ($Plan.Emulator.Sha256) { $lines.Add("                   SHA-256 $($Plan.Emulator.Sha256)") }
    if ($Plan.Emulator.SourceRevision) { $lines.Add("                   source revision $($Plan.Emulator.SourceRevision) (BUILD-INFO.json)") }
    $lines.Add("Game folder        $($Plan.Game.Dir)")
    $lines.Add("                   $($Plan.Game.Text)")
    $lines.Add('')
    $lines.Add("Working directory  $($Plan.WorkingDirectory)")
    $lines.Add('Command line       ' + $Plan.CommandLine)
    if ($Plan.ConsoleLog) {
        $lines.Add('Started as         ' + $Plan.ProcessLine)
        $lines.Add("Console log        $($Plan.ConsoleLog)")
    } else {
        $lines.Add('Console log        none (the emulator''s output is discarded)')
    }
    $lines.Add('')
    $lines.Add('Arguments')
    $index = 0
    $arguments = @($Plan.Arguments)
    while ($index -lt $arguments.Count) {
        $text = $arguments[$index]
        if ($index + 1 -lt $arguments.Count -and -not ([string]$arguments[$index + 1]).StartsWith('--')) { $index++; $text += ' ' + $arguments[$index] }
        $lines.Add("    $text")
        $index++
    }
    $lines.Add('')
    $lines.Add('Environment set for the emulator')
    foreach ($name in @($Plan.Environment.Keys | Sort-Object)) { $lines.Add("    $name=$($Plan.Environment[$name])") }
    $lines.Add('Environment removed for the emulator (inherited variables that must not reach it)')
    $rule = (@($script:Cfg.emulator.clearPrefixes | ForEach-Object { "$_*" }) + @($script:Cfg.emulator.clearVariables)) -join ', '
    $lines.Add("    rule: $rule")
    if (@($Plan.Cleared).Count) { $lines.Add('    present now: ' + (@($Plan.Cleared) -join ', ')) } else { $lines.Add('    present now: none') }
    $lines.Add('')
    if ($Plan.PatchPath) {
        $lines.Add("Title patch file   $($Plan.PatchPath)")
        if ($Plan.Patch.Sha256) { $lines.Add("                   $(@($Plan.Patch.Mods).Count) mods enabled, $($Plan.Patch.Bytes.Length) bytes, SHA-256 $($Plan.Patch.Sha256)") }
        foreach ($mod in @($Plan.Patch.Mods)) { $lines.Add("    on  $($mod.Plain)") }
    } else {
        $lines.Add('Title patch file   none (no title mod is chosen; --game-patch is not passed)')
    }
    $lines.Add('')
    $lines.Add('Settings')
    foreach ($setting in @($Plan.Settings)) {
        $marker = ''
        if ($setting.MarkerText) { $marker = "  [$($setting.MarkerText)]" }
        $lines.Add(('    {0,-44} {1}{2}' -f $setting.Label, $setting.ValueLabel, $marker))
    }
    if ($Plan.ExtraEnv) { $lines.Add("    Extra environment: $($Plan.ExtraEnv)") }
    $lines.Add('')
    $lines.Add("Shader store       $($Plan.Store.Summary)")
    foreach ($line in @($Plan.Store.Lines)) { $lines.Add("    $line") }
    $lines.Add("Cache drive        $($Plan.Drive.Text)")
    $lines.Add('')
    if (@($Plan.Problems).Count) {
        $lines.Add('PROBLEMS (Launch refuses to start)')
        foreach ($problem in @($Plan.Problems)) { $lines.Add("    - $problem") }
    } else {
        $lines.Add('Problems           none')
    }
    if (@($Plan.Warnings).Count) {
        $lines.Add('Warnings')
        foreach ($warning in @($Plan.Warnings)) { $lines.Add("    - $warning") }
    }
    return ($lines -join "`r`n")
}

# The plan as an object for other scripts (-DryRun -Json).
function ConvertTo-PlanObject($Plan) {
    $environment = [ordered]@{}
    foreach ($name in @($Plan.Environment.Keys | Sort-Object)) { $environment[$name] = [string]$Plan.Environment[$name] }
    $settings = [ordered]@{}
    foreach ($setting in @($Plan.Settings)) { $settings[$setting.Id] = $setting.Value }
    return [ordered]@{
        preset = $Plan.PresetId
        releaseTag = [string]$script:Cfg.releaseTag
        dataFolder = $script:DataDir
        emulator = [ordered]@{ folder = $Plan.Emulator.Dir; exe = $Plan.Emulator.Exe; sha256 = $Plan.Emulator.Sha256; writeTimeUtc = (Format-Time $Plan.Emulator.WriteTimeUtc); releaseExeKnown = $Plan.Emulator.KnownListed; matchesRelease = $Plan.Emulator.MatchesProfile }
        game = [ordered]@{ folder = $Plan.Game.Dir; titleId = $Plan.Game.TitleId; version = $Plan.Game.Version }
        workingDirectory = $Plan.WorkingDirectory
        commandLine = $Plan.CommandLine
        processLine = $Plan.ProcessLine
        arguments = @($Plan.Arguments)
        environment = $environment
        cleared = @($Plan.Cleared)
        patchFile = $Plan.PatchPath
        patchSha256 = $Plan.Patch.Sha256
        mods = @($Plan.Patch.Mods | ForEach-Object { $_.Name })
        settings = $settings
        floatMode = $Plan.FloatMode
        shaderStore = [ordered]@{ state = $Plan.Store.State; shaders = $Plan.Store.ShadersPath; bytes = $Plan.Store.ShadersBytes; stampMatches = $Plan.Store.StampMatches }
        consoleLog = $Plan.ConsoleLog
        problems = @($Plan.Problems)
        warnings = @($Plan.Warnings)
    }
}

# ---- Starting the emulator ----------------------------------------------------------------------------------------

function Initialize-Native {
    if ('Ufc6LauncherNative' -as [type]) { return }
    # The C# compiler behind Add-Type writes its temporary files to TEMP: keep them in the launcher's data folder.
    $temp = Join-Path $script:DataDir 'tmp'
    if (-not (Test-Path -LiteralPath $temp)) { [void](New-Item -ItemType Directory -Path $temp -Force) }
    $env:TEMP = $temp
    $env:TMP = $temp
    try {
        Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;

public static class Ufc6LauncherNative {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct StartupInfo {
        public int cb;
        public string lpReserved, lpDesktop, lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2;
        public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct ProcessInformation {
        public IntPtr hProcess, hThread;
        public int dwProcessId, dwThreadId;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CreateProcessW(string application, StringBuilder commandLine, IntPtr processAttributes,
                                      IntPtr threadAttributes, bool inheritHandles, uint flags, IntPtr environment,
                                      string directory, ref StartupInfo startupInfo, out ProcessInformation info);

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetExitCodeProcess(IntPtr process, out uint code);

    [DllImport("kernel32.dll")]
    static extern bool CloseHandle(IntPtr handle);

    const uint CreateNoWindow = 0x08000000;
    const uint CreateUnicodeEnvironment = 0x00000400;
    const uint StillActive = 259;

    // No inherited handles (nothing waits on the launcher's output while the game runs) and a console of its
    // own without a window. environmentBlock: "NAME=VALUE\0NAME=VALUE\0". Returns { process id, process handle }.
    public static long[] Start(string application, string commandLine, string directory, string environmentBlock) {
        var startupInfo = new StartupInfo();
        startupInfo.cb = Marshal.SizeOf(typeof(StartupInfo));
        ProcessInformation info;
        IntPtr environment = Marshal.StringToHGlobalUni(environmentBlock);
        try {
            if (!CreateProcessW(application, new StringBuilder(commandLine), IntPtr.Zero, IntPtr.Zero, false,
                                CreateNoWindow | CreateUnicodeEnvironment, environment, directory, ref startupInfo, out info)) {
                throw new Win32Exception(Marshal.GetLastWin32Error());
            }
        } finally {
            Marshal.FreeHGlobal(environment);
        }
        CloseHandle(info.hThread);
        return new long[] { info.dwProcessId, info.hProcess.ToInt64() };
    }

    // -1 while the process runs, else its exit code (as an unsigned value).
    public static long ExitCode(long handle) {
        uint code;
        if (!GetExitCodeProcess(new IntPtr(handle), out code)) { return -2; }
        return code == StillActive ? -1 : (long)code;
    }

    public static void Close(long handle) { CloseHandle(new IntPtr(handle)); }
}
'@
    } finally {
        $env:TEMP = $script:OriginalTemp
        $env:TMP = $script:OriginalTmp
    }
}

# The environment block of the new process: this process's variables without the cleared ones, then the plan's.
function New-EnvironmentBlock($Plan) {
    $map = New-Object 'System.Collections.Generic.SortedDictionary[string,string]' ([StringComparer]::OrdinalIgnoreCase)
    $current = [Environment]::GetEnvironmentVariables('Process')
    foreach ($name in $current.Keys) {
        if (-not $name -or ([string]$name).Contains('=')) { continue }
        $map[[string]$name] = [string]$current[$name]
    }
    if ($script:OriginalTemp) { $map['TEMP'] = $script:OriginalTemp }
    if ($script:OriginalTmp) { $map['TMP'] = $script:OriginalTmp }
    foreach ($name in @($Plan.Cleared)) { [void]$map.Remove($name) }
    foreach ($name in $Plan.Environment.Keys) { $map[[string]$name] = [string]$Plan.Environment[$name] }
    $builder = New-Object System.Text.StringBuilder
    foreach ($pair in $map.GetEnumerator()) { [void]$builder.Append($pair.Key).Append('=').Append($pair.Value).Append([char]0) }
    return $builder.ToString()
}

# Keeps the files of the newest runs in the launcher's logs folder.
function Remove-OldLogs {
    $keep = [int]$script:Cfg.emulator.keepLogs
    $logs = Join-Path $script:DataDir 'logs'
    if ($keep -le 0 -or -not (Test-Path -LiteralPath $logs)) { return }
    $runs = @(Get-ChildItem -LiteralPath $logs -File -Filter 'ufc6-*' | Where-Object { $_.Name -match '^(ufc6-\d{8}-\d{6})\.' } | Group-Object { $_.Name.Substring(0, 20) } | Sort-Object Name -Descending)
    foreach ($run in ($runs | Select-Object -Skip $keep)) {
        foreach ($file in $run.Group) { Remove-Item -LiteralPath $file.FullName -Force -ErrorAction SilentlyContinue }
    }
}

# Starts the emulator as the plan says. Returns @{ ProcessId; Handle; ConsoleLog; Record; PatchNote }.
function Start-Emulator($Plan, [string]$Purpose = 'Launch') {
    if (@($Plan.Problems).Count) { throw ("Not started:`r`n - " + (@($Plan.Problems) -join "`r`n - ")) }
    $name = [string]$script:Cfg.emulator.processName
    if (@(Get-Process -Name $name -ErrorAction SilentlyContinue).Count) { throw 'The emulator is already running. Close it first.' }
    Initialize-Native
    foreach ($folder in @($Plan.LogsFolder, (Join-Path $script:DataDir 'tmp'))) {
        if (-not (Test-Path -LiteralPath $folder)) { [void](New-Item -ItemType Directory -Path $folder -Force) }
    }
    Remove-OldLogs
    $patchNote = Write-PatchFile $Plan
    $record = "$($Plan.RunBase).launch.txt"
    $text = (Format-Plan $Plan "$Purpose at $(Format-Time (Get-Date)). This is what was started.") + "`r`n`r`n$patchNote`r`n"
    [IO.File]::WriteAllText($record, $text, $script:Utf8NoBom)
    $block = New-EnvironmentBlock $Plan
    $started = [Ufc6LauncherNative]::Start($Plan.Application, $Plan.ProcessLine, $Plan.WorkingDirectory, $block)
    $processNote = ''
    if ($Plan.ConsoleLog) { $processNote = ' (cmd.exe: it runs the emulator and writes the console log)' }
    return @{ ProcessId = [int]$started[0]; ProcessNote = $processNote; Handle = [long]$started[1]; ConsoleLog = $Plan.ConsoleLog; Record = $record; PatchNote = $patchNote
              StoreBefore = $Plan.Store; Started = (Get-Date) }
}

# ---- After a run ----------------------------------------------------------------------------------------------------

function Get-LatestConsoleLog {
    $logs = Join-Path $script:DataDir 'logs'
    if (-not (Test-Path -LiteralPath $logs)) { return '' }
    $file = @(Get-ChildItem -LiteralPath $logs -File -Filter 'ufc6-*.console.log' | Sort-Object Name -Descending) | Select-Object -First 1
    if ($file) { return $file.FullName }
    return ''
}

# What a console log says about the shader store, the title mods and failures.
function Get-RunSummary([string]$ConsoleLog) {
    $summary = @{ Lines = @(); Programs = ''; Fatal = 0 }
    if (-not $ConsoleLog -or -not (Test-Path -LiteralPath $ConsoleLog -PathType Leaf)) { return $summary }
    $lines = Read-SharedLines $ConsoleLog
    $out = New-Object System.Collections.Generic.List[string]
    $store = @($lines | Where-Object { $_ -match '^Shader cache: (loaded|float mode|compiling)' -or $_ -match '^shader float: mode' -or $_ -match '^Vulkan pipeline cache: (loaded|invalidating|initializ|disabled|driver rejected)' })
    foreach ($line in ($store | Select-Object -First 8)) { $out.Add($line) }
    $loaded = @($lines | Where-Object { $_ -match '^Shader cache: loaded (\d+) programs' }) | Select-Object -First 1
    if ($loaded -and $loaded -match 'loaded (\d+) programs, (\d+) modules, (\d+) pipelines in (\d+) ms') { $summary.Programs = $Matches[1] }
    $applied = @($lines | Where-Object { $_ -match '^Successfully applied cheat:' }).Count
    $cheatErrors = @($lines | Where-Object { $_ -match 'Game cheat error|Failed to apply game cheat' })
    $out.Add("Title mods applied: $applied")
    foreach ($line in $cheatErrors) { $out.Add($line) }
    $lost = @($lines | Where-Object { $_ -match 'ErrorDeviceLost' }).Count
    if ($lost) { $out.Add("ErrorDeviceLost lines: $lost") }
    $summary.Fatal = $lost + $cheatErrors.Count
    $summary.Lines = $out.ToArray()
    return $summary
}

function Get-StoreChangeText($Before, $After) {
    if (-not $Before -or -not $After) { return '' }
    $delta = [long]$After.ShadersBytes - [long]$Before.ShadersBytes
    if ($Before.State -eq 'warm' -and $delta -eq 0) { return "$($After.ShadersName): unchanged ($(Format-Size $After.ShadersBytes)); this run met no new shader." }
    if ($Before.State -eq 'warm') { return "$($After.ShadersName): grew by $(Format-Size $delta) to $(Format-Size $After.ShadersBytes) (new shaders were compiled and stored)." }
    if ($After.State -eq 'warm') { return "$($After.ShadersName): now $(Format-Size $After.ShadersBytes) and its stamp matches (it was cold before this run)." }
    return "$($After.ShadersName): still not usable after this run ($($After.Summary))."
}

# ---- Report ---------------------------------------------------------------------------------------------------------

function New-ReportText([hashtable]$State) {
    $plan = New-Plan $State
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("UFC 6 launcher report, $(Format-Time (Get-Date))")
    $lines.Add('This file stays on this PC. Nothing is uploaded anywhere.')
    $lines.Add('')
    $lines.Add('== Versions ==')
    $lines.Add("Launcher profile   $(Get-ProfileBuildText)")
    $lines.Add("Data folder        $($script:DataDir)")
    $lines.Add("Emulator           $($plan.Emulator.Text)")
    if ($plan.Emulator.Sha256) { $lines.Add("                   SHA-256 $($plan.Emulator.Sha256)") }
    $lines.Add("Game               $($plan.Game.Text)")
    if ($plan.Game.Name) { $lines.Add("                   $($plan.Game.Name -replace '[^\x20-\x7e]', '')") }
    $known = [string]$script:Cfg.title.ebootSha256
    if ($plan.Game.HasEboot -and $known) {
        try {
            $actual = Get-Sha256 (Join-Path $plan.Game.Dir 'eboot.bin')
            $verdict = 'NOT the image the title mods were made for'
            if ($actual -eq $known) { $verdict = 'the image the title mods were made for' }
            $lines.Add("                   eboot.bin SHA-256 $actual ($verdict)")
        } catch { $lines.Add('                   eboot.bin could not be read: ' + $_.Exception.Message) }
    }
    $lines.Add("Windows            $([Environment]::OSVersion.Version), PowerShell $($PSVersionTable.PSVersion)")
    foreach ($card in @(Get-GpuText)) { $lines.Add("Graphics card      $card") }
    $lines.Add('')
    $lines.Add('== Shader caches ==')
    foreach ($mode in @(0, 2)) {
        $store = $plan.Store
        if ($mode -ne $plan.FloatMode) { $store = Get-StoreInfo $plan.Emulator $mode }
        $chosen = ''
        if ($mode -eq $plan.FloatMode) { $chosen = '  <- the chosen float mode' }
        $lines.Add("$($store.Summary)$chosen")
        foreach ($line in @($store.Lines)) { $lines.Add("    $line") }
    }
    $lines.Add("Cache drive: $($plan.Drive.Text)")
    $lines.Add('NVIDIA driver shader cache')
    foreach ($line in @((Get-NvidiaCacheInfo).Lines)) { $lines.Add("    $line") }
    $lines.Add('')
    $lines.Add('== Last run ==')
    $log = Get-LatestConsoleLog
    if ($log) {
        $lines.Add("Console log: $log")
        $record = $log -replace '\.console\.log$', '.launch.txt'
        foreach ($line in @((Get-RunSummary $log).Lines)) { $lines.Add("    $line") }
        $all = Read-SharedLines $log
        $tail = @($all | Where-Object { $_ -ne '' } | Select-Object -Last 40)
        $lines.Add("Last $($tail.Count) lines of $($all.Count):")
        foreach ($line in $tail) {
            if ($line.Length -gt 300) { $line = $line.Substring(0, 297) + '...' }
            $lines.Add("    $line")
        }
        if (Test-Path -LiteralPath $record -PathType Leaf) {
            $lines.Add('')
            $lines.Add("== What that run was started with ($record) ==")
            foreach ($line in [IO.File]::ReadAllLines($record)) { $lines.Add($line) }
        }
    } else {
        $lines.Add('No console log yet (the launcher has not started the game, or the console log is switched off).')
    }
    $lines.Add('')
    $lines.Add('== Current settings ==')
    $lines.Add((Format-Plan $plan 'what the current settings would start'))
    return ($lines -join "`r`n")
}

function Save-Report([hashtable]$State) {
    $folder = Join-Path $script:DataDir 'reports'
    if (-not (Test-Path -LiteralPath $folder)) { [void](New-Item -ItemType Directory -Path $folder -Force) }
    $file = Join-Path $folder ('ufc6-report-{0}.txt' -f (Get-Date).ToString('yyyyMMdd-HHmmss'))
    $text = New-ReportText $State
    [IO.File]::WriteAllText($file, $text + "`r`n", $script:Utf8NoBom)
    return @{ File = $file; Text = $text }
}

# ---- Copy an emulator folder keeping the file times -----------------------------------------------------------------

# robocopy with data, attributes and times of files and folders, so the executable keeps its write time and
# the shader stores in the copy stay valid. The destination must not exist yet (or be empty).
function Copy-EmulatorFolder([string]$Source, [string]$Destination) {
    $exe = [string]$script:Cfg.emulator.executable
    if (-not (Test-Path -LiteralPath (Join-Path $Source $exe) -PathType Leaf)) { throw "The source folder does not hold $exe." }
    $sourceFull = [IO.Path]::GetFullPath($Source).TrimEnd('\')
    $destinationFull = [IO.Path]::GetFullPath($Destination).TrimEnd('\')
    if ($destinationFull.StartsWith($sourceFull + '\', [StringComparison]::OrdinalIgnoreCase) -or $destinationFull -eq $sourceFull) { throw 'The destination must not be inside the source folder.' }
    if ((Test-Path -LiteralPath $destinationFull) -and @(Get-ChildItem -LiteralPath $destinationFull -Force | Select-Object -First 1).Count) { throw 'The destination folder exists and is not empty. Pick a new folder.' }
    $bytes = [long]((Get-ChildItem -LiteralPath $sourceFull -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum)
    $drive = New-Object IO.DriveInfo([IO.Path]::GetPathRoot($destinationFull))
    $left = [long]$drive.AvailableFreeSpace - $bytes
    if ($left -lt ([long]$script:Cfg.emulator.freeSpaceWarnGiB * 1GB)) {
        throw "Not enough room: the copy needs $(Format-Size $bytes) and would leave $(Format-Size ([Math]::Max($left, 0))) free on $($drive.Name) (keep $($script:Cfg.emulator.freeSpaceWarnGiB) GiB free)."
    }
    $robocopy = Join-Path $env:SystemRoot 'System32\robocopy.exe'
    $output = & $robocopy $sourceFull $destinationFull /E /COPY:DAT /DCOPY:DAT /R:1 /W:1 /NP /NFL /NDL /NJH 2>&1
    $code = $LASTEXITCODE
    if ($code -ge 8) { throw ("robocopy reported errors (exit code $code):`r`n" + (($output | Select-Object -Last 12) -join "`r`n")) }
    $before = Get-Item -LiteralPath (Join-Path $sourceFull $exe)
    $after = Get-Item -LiteralPath (Join-Path $destinationFull $exe)
    $sameTime = ($before.LastWriteTimeUtc.ToFileTimeUtc() -eq $after.LastWriteTimeUtc.ToFileTimeUtc())
    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("Copied $(Format-Size $bytes) to $destinationFull (robocopy exit code $code).")
    if ($sameTime) { $lines.Add("$exe kept its write time ($(Format-Time $after.LastWriteTime)).") } else { $lines.Add("WARNING: $exe has another write time in the copy: its shader stores will be cold.") }
    $copy = Get-EmulatorInfo $destinationFull
    foreach ($mode in @(0, 2)) { $lines.Add((Get-StoreInfo $copy $mode).Summary) }
    return ($lines -join "`r`n")
}
