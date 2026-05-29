@echo off
setlocal
pushd "%~dp0\..\.."

rem Fill in your temporary API key before running.
rem You can also set TEMP_API_KEY in the shell before launching this script.
set "TEMP_API_KEY="
set "TEMP_API_BASE_URL=https://api.bltcy.ai/v1"

rem MODEL_A is evil camp, MODEL_B is good camp.
rem This launcher runs: gpt evil vs claude good.
set "MODEL_A=gpt-5.2"
set "MODEL_B=claude-sonnet-4.5"
set "DIRECTIONS=single"

rem Optional run metadata.
set "EXPERIMENT_ID=temp_camp_pairwise_gpt_evil_vs_claude_good_v2"
set "START_GAME_NUMBER=6400"
set "MAX_WORKERS=3"

if "%TEMP_API_KEY%"=="" (
  echo Please set TEMP_API_KEY in run_win_temp_camp_pairwise_3.bat before running.
  exit /b 1
)

echo Starting temporary camp pairwise run...
echo Model A: %MODEL_A%
echo Model B: %MODEL_B%
echo API_BASE_URL: %TEMP_API_BASE_URL%
echo Experiment ID: %EXPERIMENT_ID%
echo Max workers: %MAX_WORKERS%
echo Camp assignment: evil=%MODEL_A% good=%MODEL_B%

powershell -ExecutionPolicy Bypass -File ".\scripts\windows\run_temp_camp_pairwise.ps1" ^
  -ApiKey "%TEMP_API_KEY%" ^
  -ApiBaseUrl "%TEMP_API_BASE_URL%" ^
  -ModelA "%MODEL_A%" ^
  -ModelB "%MODEL_B%" ^
  -Directions "%DIRECTIONS%" ^
  -ExperimentId "%EXPERIMENT_ID%" ^
  -StartGameNumber %START_GAME_NUMBER% ^
  -MaxWorkers %MAX_WORKERS%

popd
endlocal
