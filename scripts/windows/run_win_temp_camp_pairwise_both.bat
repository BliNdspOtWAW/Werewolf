@echo off
setlocal
pushd "%~dp0\..\.."

echo Launching both temporary camp pairwise runs...
echo.
echo [1/2] Starting claude evil vs gpt good
start "temp_camp_claude_evil_vs_gpt_good" cmd /k ".\scripts\windows\run_win_temp_camp_pairwise.bat"

echo [2/2] Starting gpt evil vs claude good
start "temp_camp_gpt_evil_vs_claude_good" cmd /k ".\scripts\windows\run_win_temp_camp_pairwise_3.bat"

echo.
echo Both launchers have been started in separate windows.
echo Please make sure both BAT files have TEMP_API_KEY filled in before use.

popd
endlocal
