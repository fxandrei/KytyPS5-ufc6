# UFC 6 launcher (experimental)

A small settings window for starting EA SPORTS UFC 6 (PPSA23566, version 01.005.000) on this KytyPS5
release. You pick the game folder and a preset, press Launch, and the launcher starts `kyty_emulator.exe`
with the matching emulator switches and title changes.

It is an extra. `Run-UFC6-Optimized.cmd` and `Run-UFC6.ps1` in the folder above start the game without it,
and `README-UFC6.txt` there describes the release itself.

**Status: experimental.** The launcher was checked with dry runs and automated tests of its window. It has
had little use for real starts so far. If it gets in your way, use `Run-UFC6-Optimized.cmd`.

## Start

1. Extract the complete release archive. The launcher is the `launcher` folder inside it.
2. Double-click `launcher\UFC6-Launcher.cmd`.
3. On the Play page, choose your game folder: the extracted game, the folder that holds `eboot.bin` and
   `sce_sys`. The emulator folder is already filled in when the launcher sits inside the release folder.
4. Leave the preset on "Optimized (recommended)" and press Launch.

The first run of a preset compiles its shaders while you play and stutters until that is done. Later runs
load them. Do not judge performance on a first run.

Nothing is installed. The launcher needs Windows PowerShell 5.1, which is part of Windows 10 and 11 (it was
tried on Windows 11 only). The `.cmd` file starts PowerShell with `-ExecutionPolicy Bypass` for that one
process; no system setting is changed.

## What you need

- Your own extracted copy of UFC 6, PPSA23566, version 01.005.000. No game files are included.
- The title changes ("mods") are made for exactly this version. With another version the launcher refuses
  to start while a title mod is chosen and tells you why.
- A 4K (3840x2160) screen for "Fullscreen 4K". The Settings page also has window sizes.

## Presets

| Preset | What it is |
| --- | --- |
| Optimized (recommended) | 1440p internal resolution scaled to 4K by the game, strand hair for the two fighters only, half-rate shadows, menu ray tracing off, short boot, relaxed shader float mode, real-time game speed, and every performance switch that keeps the picture the same. |
| Turbo (experimental) | Optimized, and it also skips the texture refreshes of aliased images (the "alias class" of the refresh skip). **Not proven exact**: picture errors are possible. |
| Original picture | Nothing that changes the picture: the game's own resolution, strand hair for everyone, full-rate shadows, exact shader floats. Real-time game speed and the performance switches that keep the picture stay on. Heavier on the graphics card. |
| Maximum speed | Turbo with simple hair for everyone. |

Optimized, Turbo and Original picture set the same emulator switches and the same title changes as
`Run-UFC6.ps1` does by default, with `-Turbo` and with `-OriginalPicture`. The window settings are the
launcher's own: it starts in fullscreen 4K unless you choose a window size.

When you change a single switch, the preset shown becomes "Custom". Click a preset to go back to it.

## Pages

- **Play**: the two folders, the presets, a summary of what will be started, and the result of the last
  run. Beside the emulator folder you see the first characters of the SHA-256 of `kyty_emulator.exe`. When
  the launcher knows the executables of this release it adds "matches this release" or "another build: the
  switches may not exist there".
- **Settings**: picture, game flow and window. Every choice carries a label:
  - *original*: what the game does by itself
  - *exact*: the picture stays the same
  - *changes the picture*
  - *changes game flow*: speed handling or the boot sequence
  - *not proven exact*: picture errors are possible
- **Advanced**: the emulator's performance switches one by one, the experimental switch, logs, and a box
  for extra environment variables (`NAME=VALUE;NAME2=VALUE`) if you know the emulator's switches.
- **Shaders**: whether the emulator's shader cache for the chosen float mode exists and fits this
  executable, and a guided "Prepare shaders" run.
- **Dry run**: the exact command line, working folder, environment and title patch file a Launch would
  use. Nothing is started.
- **Report**: writes one text file with versions, settings, shader cache state and the end of the last
  console log. Useful when you report a problem. It stays on your PC; nothing is uploaded. The file names
  your folders, so read it before you share it.

## Settings in short

| Switch | Choices |
| --- | --- |
| Internal resolution | Original (the game decides, up to 4K) / 1440p everywhere / Cinematics 4K, fight 1440p (less tested) |
| Output resolution | 4K / 1080p / 1080p with a sharper upscale |
| Strand hair | Everyone / Fighters only / Simple hair for everyone |
| Half-rate shadows | Shadow maps drawn every second frame; shadows follow motion one frame late |
| Menu ray tracing off | The game's ray-traced lighting is switched off (the game uses it in the main menu) |
| Shader float mode | Exact / Relaxed (tiny rounding differences possible; it has its own shader cache) |
| Real-time game speed | The game advances by the real duration of each frame, so it runs at real speed at any frame rate. Off: the game advances 1/60 s per frame, slow below 60 FPS and fast above |
| Short boot | Boot movie cut short, no hold on the legal screen |
| Window | Fullscreen 4K / window 1920x1080 / window 1280x720 |
| Virtual vblank | 60 / 120 / 240 Hz. Scenes the game shows on every second vblank are capped at half this rate; 120 is the default of this release |
| Limit to 60 FPS | Experimental, off by default: at most one frame per two virtual vblanks, evenly paced. That is 60 frames per second in every scene with the 120 Hz virtual vblank of the presets (`Run-UFC6.ps1 -Cap60` does the same) |
| Performance panel | The emulator's own panel from the start (F2 toggles it at any time) |
| No trophy pop-ups | |
| Performance switches | The emulator optimizations that keep the picture the same; leave on |
| No copy when the game releases memory | New in this release; keeps the picture the same; its own switch so it can be turned off alone |
| Refresh skip: alias class | Experimental, **not proven exact**; off unless you choose Turbo or Maximum speed |
| Keep the emulator's console output | Needed for the "Last run" box and the report |
| Performance table | One row of counters per second, written next to the console log |

Another emulator build ignores the switches it does not know. The launcher does not check that.

## Title mods

The game changes are small patches of the game's program in memory, in the cheat-file format the emulator
reads with `--game-patch`. `data\mods\PPSA23566-title-mods.json` holds the eight the window can enable:

| Mod | What it does |
| --- | --- |
| Real-time game speed | The game advances by the real duration of each frame, so it runs at real speed at any frame rate |
| 1440p internal resolution | The game renders at 2560x1440 and scales the picture to 4K itself |
| Internal resolution per scene | 3840x2160 in cinematic scenes (walkouts, replays), 2560x1440 elsewhere |
| Ray-traced lighting off | The game's other lighting is used |
| Short boot movie | Cut after about half a second |
| Legal screen without its hold | The 2.5 second wait is removed |
| Strand hair for the fighters only | Referee, corner and officials get the simpler hair; replays show strand hair for everybody |
| No strand hair | Everybody gets the simpler hair |

At Launch the launcher writes the chosen mods to one file of its own, `generated\PPSA23566-launcher.json`
in its data folder (see below), and passes only that file to the emulator. Patch files you keep elsewhere,
for example in the emulator's `_Patches` folder, are never read or changed by the launcher. Two mods that
change the same bytes of the game cannot be chosen together; the launcher refuses and names them.

## Where the launcher keeps its files

Everything the launcher writes goes into one data folder:

- `launcher\user\` beside the launcher, when that folder can be written;
- otherwise `%LOCALAPPDATA%\KytyPS5-UFC6-Launcher\` (for example when the release was extracted to a
  read-only place).

The window shows the folder in use at the bottom left. It holds:

| Item | Content |
| --- | --- |
| `ufc6-launcher-settings.json` | Your folders and switches |
| `generated\` | The title patch file the launcher wrote |
| `logs\` | The emulator's console output per run (the newest 20 are kept) and the launch record |
| `reports\` | Reports you asked for |
| `tmp\` | Used for a moment at Launch |

To reset the launcher, delete that folder. The launcher writes nowhere else: not into the game folder, and
into the emulator folder only what the emulator itself writes there (its shader cache, saves and so on).

## What Launch does

1. Checks both folders, the game's title and version, and the chosen mods. With a problem it starts
   nothing and shows the reason.
2. Refuses when an emulator is already running.
3. Writes the title patch file.
4. Starts `kyty_emulator.exe` in the emulator folder. Environment variables named `KYTY_*` and the Vulkan
   layer variables of your session are not passed on; only the chosen switches are set. The Vulkan
   validation layer and the RTSS and OBS Vulkan layers are turned off for the emulator process only.
5. Shows the exit code and the shader cache lines of the console log when the emulator ends.

## Command line

The same without the window, from the `launcher` folder:

```
UFC6-Launcher.cmd -DryRun -Preset optimized -GameDir "<your game folder>"
UFC6-Launcher.cmd -DryRun -Json
UFC6-Launcher.cmd -Launch -Preset turbo -GameDir "<your game folder>"
UFC6-Launcher.cmd -WritePatch -Preset optimized
UFC6-Launcher.cmd -Report
```

`-EmulatorDir <folder>` names another emulator folder, `-Set id=value[,id=value]` changes single switches
(the ids are in `data\ufc6-profile.json`), `-ExtraEnv "NAME=VALUE;NAME2=VALUE"` adds environment variables,
`-Out <file>` also writes the dry run text to a file. Preset names: `optimized`, `turbo`, `original`,
`max-speed`. Without `-EmulatorDir` / `-GameDir` the remembered folders are used. A dry run starts nothing
and writes nothing except the file you name with `-Out`. Exit code 0 means no problem, 2 means the plan has
a problem and nothing was started.

## Shaders

The emulator keeps compiled shaders per title in its `_PipelineCache` folder. The exact and the relaxed
float mode have separate caches, so Optimized / Turbo / Maximum speed share one and Original picture uses
the other. The Shaders page shows both and says whether the emulator will reuse them.

A cache can only be filled by playing. "Prepare shaders" starts the game with your current settings and
lists what to walk through once (title screen, a match with walkouts, one round, a replay, a normal exit).

The cache belongs to one executable: it is tied to the write time of `kyty_emulator.exe`. If you copy a
prepared emulator folder with a tool that does not keep file times, the emulator starts over.
"Copy emulator folder keeping times" on the Shaders page makes a copy that keeps them.

The page also reports the NVIDIA driver's own shader cache folder, read-only. The launcher never changes
it, nor any driver setting.

## Changing presets and switches

`data\ufc6-profile.json` is the one data file behind the window: presets, switches, their environment
variables, command-line arguments and mods. Its first lines explain the fields. Two examples:

- Two emulator switches are kept apart from the rest so that one edit turns either off in every preset:
  `unmapDefer` (sets `KYTY_UNMAP_DEFER=1`) and `refreshAlias` (sets `KYTY_REFRESH_SKIP=1,alias`). Change the
  `"env": {...}` of that switch's `on` part to `"env": {}` and the switch no longer sets anything.
- A preset is a list of switch values (`set`). Switches a preset does not name keep the value you chose.
- `knownExeSha256` lists the SHA-256 of the `kyty_emulator.exe` files of this release. When it is empty the
  Play page shows the hash without a verdict.

Keep the file valid JSON; the launcher says so at start when it is not.
