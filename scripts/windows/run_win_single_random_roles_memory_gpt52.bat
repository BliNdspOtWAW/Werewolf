@echo off
setlocal
cd /d "%~dp0\..\.."

powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\windows\run_win_single_random_roles_memory_gpt52.ps1"

endlocal
