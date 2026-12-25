<#
.SYNOPSIS
Assemble the UFC 6 real-time game-speed hook and cave (ufc6-realtime-elapsed.s / .ld) and compare the bytes
with the patch files that carry the mod. Writes only below the output directory; deploys and starts nothing.
#>
[CmdletBinding()]
param(
    [string] $LlvmBin = 'D:\Tools\LLVM\bin',
    [string] $OutputDirectory = ''
)
$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $repo '_Build\diagnostics\realtime-elapsed-patch' }
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$source = Join-Path $PSScriptRoot 'ufc6-realtime-elapsed.s'
$linker = Join-Path $PSScriptRoot 'ufc6-realtime-elapsed.ld'
$object = Join-Path $OutputDirectory 'timing.o'
$elf = Join-Path $OutputDirectory 'timing.elf'
$hookFile = Join-Path $OutputDirectory 'hook.bin'
$caveFile = Join-Path $OutputDirectory 'cave.bin'
& (Join-Path $LlvmBin 'clang.exe') --target=x86_64-unknown-linux-gnu -c -x assembler $source -o $object
if ($LASTEXITCODE -ne 0) { throw 'Assembly failed.' }
& (Join-Path $LlvmBin 'ld.lld.exe') -T $linker $object -o $elf
if ($LASTEXITCODE -ne 0) { throw 'Linking failed.' }
& (Join-Path $LlvmBin 'llvm-objcopy.exe') -O binary --only-section=.hook $elf $hookFile
if ($LASTEXITCODE -ne 0) { throw 'Hook extraction failed.' }
& (Join-Path $LlvmBin 'llvm-objcopy.exe') -O binary --only-section=.cave $elf $caveFile
if ($LASTEXITCODE -ne 0) { throw 'Cave extraction failed.' }
$listing = & (Join-Path $LlvmBin 'llvm-objdump.exe') -d -M intel --no-show-raw-insn $elf
if ($LASTEXITCODE -ne 0) { throw 'Disassembly failed.' }
$listingText = $listing -join "`n"
[IO.File]::WriteAllText((Join-Path $OutputDirectory 'disassembly.txt'), $listingText + "`n", (New-Object Text.UTF8Encoding($false)))
if ($listingText -notmatch 'jmp\s+0x90f000000\b' -or $listingText -notmatch 'jmp\s+0x9000353e9\b') {
    throw 'The linked hook / cave jump destinations are incorrect.'
}
$hook = [IO.File]::ReadAllBytes($hookFile)
$cave = [IO.File]::ReadAllBytes($caveFile)
$hookHex = ([BitConverter]::ToString($hook) -replace '-', '').ToLowerInvariant()
$caveHex = ([BitConverter]::ToString($cave) -replace '-', '').ToLowerInvariant()

# The bytes that were tested in the game (PPSA23566 01.005.000).
$testedHook = '4c89f84c29e0e91aacfc0e909090'
$testedCave = '498946184c897b38498b46104885c07e1f483d00e1f5057e05b800e1f505498b4e084885c97e0949f72e48f7f9498906e9b45303f1'
if ($hookHex -ne $testedHook) { throw "The assembled hook differs from the tested 14-byte hook: $hookHex" }
if ($caveHex -ne $testedCave) { throw "The assembled cave differs from the tested 53-byte cave: $caveHex" }

# Both patch files carry the mod as their first entry: the same two writes.
foreach ($name in 'ufc6-realtime-elapsed.json', 'ufc6-60fps-1440p-v1005.json') {
    $document = [IO.File]::ReadAllText((Join-Path $PSScriptRoot $name)) | ConvertFrom-Json
    $memory = @($document.mods[0].memory)
    $carriesMod = $memory.Count -eq 2 -and
        $memory[0].offset -eq '0x353db' -and $memory[0].on -eq $hookHex -and $memory[0].off.Length -eq $hookHex.Length -and
        $memory[1].offset -eq '0xf000000' -and $memory[1].on -eq $caveHex -and $memory[1].off -eq ('00' * $cave.Length)
    if (-not $carriesMod) { throw "${name}: the first mod does not carry the assembled hook and cave." }
}

# Integer reference cases of the cave's arithmetic (nanoseconds). They check the formula, its cap and its
# guards; how the game behaves with it was measured in matches, not here.
function Get-GameStep([long] $step, [long] $budget, [long] $elapsed) {
    if ($elapsed -le 0) { return $step }
    $capped = [Math]::Min($elapsed, [long]100000000)
    if ($budget -le 0) { return $step }
    return [long]([Numerics.BigInteger]::Divide(([Numerics.BigInteger]$step * [Numerics.BigInteger]$capped), [Numerics.BigInteger]$budget))
}
$nominal = [long]16666666
$cases = @(
    @{ Name = '20 FPS'; Step = $nominal; Budget = $nominal; Elapsed = 50000000L; Expected = 50000000L },
    @{ Name = '30 FPS'; Step = $nominal; Budget = $nominal; Elapsed = 33333333L; Expected = 33333333L },
    @{ Name = '60 FPS'; Step = $nominal; Budget = $nominal; Elapsed = 16666666L; Expected = 16666666L },
    @{ Name = '66 FPS'; Step = $nominal; Budget = $nominal; Elapsed = 15151515L; Expected = 15151515L },
    @{ Name = '120 FPS'; Step = $nominal; Budget = $nominal; Elapsed = 8333333L; Expected = 8333333L },
    @{ Name = '150 ms hitch'; Step = $nominal; Budget = $nominal; Elapsed = 150000000L; Expected = 100000000L },
    @{ Name = 'Zero budget'; Step = 123L; Budget = 0L; Elapsed = 33333333L; Expected = 123L },
    @{ Name = 'Negative budget'; Step = 123L; Budget = -1L; Elapsed = 33333333L; Expected = 123L },
    @{ Name = 'Zero elapsed'; Step = $nominal; Budget = $nominal; Elapsed = 0L; Expected = $nominal },
    @{ Name = 'Negative elapsed'; Step = $nominal; Budget = $nominal; Elapsed = -5L; Expected = $nominal },
    @{ Name = 'Paused (step 0)'; Step = 0L; Budget = $nominal; Elapsed = 33333333L; Expected = 0L },
    @{ Name = 'Half speed at 30 FPS'; Step = 8333333L; Budget = $nominal; Elapsed = 33333333L; Expected = 16666666L }
)
foreach ($case in $cases) {
    $actual = Get-GameStep $case.Step $case.Budget $case.Elapsed
    if ($actual -ne $case.Expected) { throw "Reference case '$($case.Name)' failed: $actual, expected $($case.Expected)" }
}
Write-Output "Hook $($hook.Length) bytes and cave $($cave.Length) bytes equal the tested bytes and both patch files; $($cases.Count) arithmetic cases passed."
Write-Output "Disassembly: $(Join-Path $OutputDirectory 'disassembly.txt')"
