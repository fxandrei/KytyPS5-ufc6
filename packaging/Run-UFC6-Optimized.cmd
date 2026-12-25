@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Run-UFC6.ps1" %*
set "runExit=%ERRORLEVEL%"
if not "%runExit%"=="0" pause
exit /b %runExit%
