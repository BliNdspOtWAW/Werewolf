@echo off
setlocal
pushd "%~dp0\..\.."

rem Fill in your temporary API key before running.
rem You can also set TEMP_API_KEY in the shell before launching this script.
set "TEMP_API_KEY="
set "TEMP_API_BASE_URL=https://api.bltcy.ai/v1"

rem MODEL_A is evil camp, MODEL_B is good camp.
rem Default: gpt evil vs claude good, 9-player game.
set "MODEL_A=gpt-5.2"
set "MODEL_B=claude-sonnet-4.5"
set "DIRECTIONS=single"

rem Single-game metadata.
set "EXPERIMENT_ID=temp_camp_pairwise_single_9p_gpt_vs_claude_v1"
set "START_GAME_NUMBER=6600"
set "MAX_WORKERS=1"
set "ENVIRONMENT_CONFIG=./examples/werewolf_9players.json"
set "ROLE_CONFIG=./config/role_config/9players_hsw.json"
set "ROLE_TEMPLATE=./config/role_assignment/9players_1.json"

if "%TEMP_API_KEY%"=="" (
  echo Please set TEMP_API_KEY in run_win_temp_camp_pairwise_single_9p_gpt_claude.bat before running.
  exit /b 1
)

echo Starting single temporary 9-player camp pairwise run...
echo Model A: %MODEL_A%
echo Model B: %MODEL_B%
echo API_BASE_URL: %TEMP_API_BASE_URL%
echo Experiment ID: %EXPERIMENT_ID%
echo Environment: %ENVIRONMENT_CONFIG%
echo Role config: %ROLE_CONFIG%
echo Role template: %ROLE_TEMPLATE%
echo Camp assignment: evil=%MODEL_A% good=%MODEL_B%

powershell -ExecutionPolicy Bypass -File ".\scripts\windows\run_temp_camp_pairwise.ps1" ^
  -ApiKey "%TEMP_API_KEY%" ^
  -ApiBaseUrl "%TEMP_API_BASE_URL%" ^
  -ModelA "%MODEL_A%" ^
  -ModelB "%MODEL_B%" ^
  -Directions "%DIRECTIONS%" ^
  -ExperimentId "%EXPERIMENT_ID%" ^
  -StartGameNumber %START_GAME_NUMBER% ^
  -MaxWorkers %MAX_WORKERS% ^
  -EnvironmentConfig "%ENVIRONMENT_CONFIG%" ^
  -RoleConfig "%ROLE_CONFIG%" ^
  -RoleTemplates "%ROLE_TEMPLATE%" ^
  -Repeats 1

popd
endlocal
