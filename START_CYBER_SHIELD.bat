@echo off
title Cyber Shield AI Launcher
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0START_CYBER_SHIELD.ps1"
if errorlevel 1 echo Startup failed. Check the output above.
pause
