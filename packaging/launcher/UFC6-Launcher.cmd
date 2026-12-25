@echo off
rem UFC 6 launcher for KytyPS5. Double-click: the settings window. With arguments: no window, for example
rem   UFC6-Launcher.cmd -DryRun -Preset optimized
rem   UFC6-Launcher.cmd -Report
rem See README.md. Windows PowerShell 5.1 (part of Windows) runs scripts\ufc6-launcher.ps1; nothing is installed.
setlocal
set "UFC6_PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "UFC6_SCRIPT=%~dp0scripts\ufc6-launcher.ps1"
if not exist "%UFC6_SCRIPT%" (
    echo scripts\ufc6-launcher.ps1 is missing next to this file. Extract the complete archive.
    pause
    exit /b 1
)
if "%~1"=="" (
    start "" "%UFC6_PS%" -NoProfile -ExecutionPolicy Bypass -STA -WindowStyle Hidden -File "%UFC6_SCRIPT%"
    exit /b 0
)
"%UFC6_PS%" -NoProfile -ExecutionPolicy Bypass -STA -File "%UFC6_SCRIPT%" %*
exit /b %ERRORLEVEL%
