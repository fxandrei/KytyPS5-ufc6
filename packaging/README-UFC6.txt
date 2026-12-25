KytyPS5 UFC 6 preview for Windows x64

Requirements
  - Your own extracted copy of UFC 6, PPSA23566, eboot version 01.005.000. The
    bundled title patches are made for exactly this version: with any other
    version the emulator stops at start ("cheat file does not match the
    loaded game"); add -OriginalTiming to start without a title patch.
  - A 4K (3840x2160) desktop for -Fullscreen. The profiles below were tuned
    and tested at 4K output only.
  - No game files, saves, keys or shader caches are included.

Start
  Extract the complete archive into its own folder. Use kyty_launcher.exe for
  general settings, or start the UFC 6 profile from the extracted folder.
  GamePath is your extracted game directory, the one that holds eboot.bin.

    Run-UFC6-Optimized.cmd -GamePath "C:\Games\UFC 6" -Fullscreen

  From PowerShell:

    powershell -NoProfile -ExecutionPolicy Bypass -File .\Run-UFC6.ps1 -GamePath "C:\Games\UFC 6" -Fullscreen

  With -Fullscreen the game is shown at 3840x2160; without it in a 1280x720
  window. The script removes every KYTY_* setting inherited from the shell,
  keeps the Vulkan validation layer off and turns the RTSS and OBS Vulkan
  layers off for the emulator process.

Profiles
  (default)          "Optimized": title patch ufc6-60fps-1440p-v1005.json and
                     every optimisation listed below.
  -Turbo             Optimized, and it also skips GPU-side texture refreshes of
                     images that are fully redrawn. Experimental: not proven
                     exact, it may show wrong pixels.
  -OriginalPicture   The game's own picture: only the game-speed patch
                     (ufc6-realtime-elapsed.json), the game's own dynamic
                     resolution, hair and ray-traced lighting, shadows at
                     their full rate, exact shader arithmetic. The
                     optimisations meant not to change the picture stay on.
                     Measured for this release only in the main menu: about
                     26 FPS (ray-traced lighting and the game's own
                     resolution). Not measured in a fight. It leaves the
                     game's own dynamic resolution on, as the December 19
                     preview did: the picture errors and the video-memory
                     use found with the dynamic resolution, which led to
                     the fixed 2560x1440 resolution of the Optimized
                     profile, apply to it.

Other switches
  -Cap60             experimental, with any profile: at most 60 frames per
                     second in every phase, evenly paced (KYTY_FLIP_RATE=1,
                     KYTY_VBLANK_FINE=480). Measured: 59.7 and 59.8 FPS in
                     rounds 1 and 2 of one match, with even frame times.
                     Off by default.
  -Output1080p       asks the game for 1080p output instead of 4K.
  -OriginalTiming    starts without any title patch: the game's speed then
                     follows the frame rate (frames per second / 60), and
                     none of the title changes below apply.
  -CheckOnly         prints the profile, the emulator's arguments, the title
                     patch and the environment; starts nothing.
  -ExperimentalUnmappedBuffers
                     a diagnostic allocation switch that produced Vulkan
                     semaphore failures in earlier controls. Not recommended.

What the Optimized profile changes in the game (title patch, one mod each)
  Real-time game speed           the game advances by the real duration of
                                 each frame, so it runs at real speed at any
                                 frame rate; without the mod speed = frames
                                 per second / 60.
  2560x1440 internal resolution  the game's resolution scale is capped at 0.6667
                                 of the 4K output; the picture is scaled to 4K.
  Ray-traced lighting off        the game's other lighting is used.
  Strand hair for fighters only  referee, corner and officials get the simpler
                                 hair; replays show strand hair for everybody.
  Short boot movie, no hold on   start-up is shorter; nothing else changes.
  the legal screen

What it changes in the emulator
  Changes the picture:
    KYTY_SHADOW_RATE=2, KYTY_SHADOW_RATE_LINES=1
                                 each shadow map is redrawn every second frame
                                 (shadows of fast movement follow one frame late).
    KYTY_RELAXED_FLOAT=2         shaders are compiled with relaxed floating-point
                                 rules; the results are not bit-exact with
                                 the exact mode. It has its own shader cache.
  Meant not to change the picture:
    KYTY_CP_CORE=quiet           keeps the GPU command thread on the least busy
                                 performance core (Windows; needs 8 or more
                                 cores, otherwise it has no effect).
    KYTY_FLIP_ON_READY=1         shows a finished frame without waiting for the
                                 next timer tick.
    KYTY_GUEST_READ_EXACT=1, KYTY_SRT_WAIT_FIX=1, KYTY_BDA_PROTECT_BATCH=1,
    KYTY_CP_WRITE_NOFAULT=1      fewer waits and page faults when the game and
                                 the GPU emulation touch the same memory.
    KYTY_CHAIN_CLASS=1, KYTY_WALKER_BATCH=1
                                 less CPU work per draw call.
    KYTY_CPU_GATHER=1, KYTY_CPU_FILL_DWORD=1, KYTY_DISPATCH_DIMS_GPU=1
    (KYTY_DISPATCH_DIMS_GPU_EVERY=1000)
                                 small compute jobs run on the CPU, or stay on
                                 the GPU without a read-back wait.
    KYTY_REFRESH_SKIP=1          skips a texture upload that the next compute
                                 pass overwrites completely.
    KYTY_UNMAP_RANGED=1, KYTY_STAGE_LARGE_INVALIDATION_READBACKS=1,
    KYTY_UNMAP_DEFER=1           shorter stalls when the game releases GPU
                                 memory.
    KYTY_META_CLEAR_GUARD=3      stricter recognition of depth-metadata clears
                                 (a correctness guard used in all test matches).
    KYTY_TEX_GC_ALIAS=1,1,8,512  tuning of the clean-up of unused texture copies.
    KYTY_FRAME_TRACE_DETAIL=0, KYTY_HANG_DIAG=0
                                 diagnostics off.
  The optimisations are off in the emulator unless these variables are set;
  kyty_launcher.exe does not set them. Run-UFC6.ps1 holds the profile; the
  settings window below has its own copy in launcher\data\ufc6-profile.json.

UFC 6 settings window (experimental)
  launcher\UFC6-Launcher.cmd opens a settings window for UFC 6. It is a
  PowerShell / WPF window run by the Windows PowerShell 5.1 that is part of
  Windows; nothing is installed. It has nothing to do with kyty_launcher.exe.
  It offers the game folder, the presets Optimized, Turbo, Original picture
  and Maximum speed, the single switches, the state of the shader cache, a
  dry run that shows what a start would use, and a report for problem
  descriptions. launcher\README.md describes it.
  The window is an extra and was checked by automated dry runs only. One of
  them is part of this release's checks: the presets Optimized, Turbo and
  Original picture set the same environment variables, emulator options and
  title-patch writes as Run-UFC6.ps1 -Fullscreen does by default, with
  -Turbo and with -OriginalPicture (see VALIDATION.json). Maximum speed has
  no counterpart in Run-UFC6.ps1. Run-UFC6.ps1 remains the reference: use it
  when the window gets in your way, and name the one you used in a report.

First run
  The first run of a profile compiles its shaders and stutters until the
  cache is filled; later runs load it. Optimized / Turbo and -OriginalPicture
  use different shader caches. Do not judge performance on a first run.

Known issues
  (see the release notes)

See the release notes, BUILD-INFO.json and VALIDATION.json for testing and
build provenance.
