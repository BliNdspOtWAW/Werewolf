@echo off
setlocal
pushd "%~dp0\..\.."

if not exist logs mkdir logs
if not exist memory mkdir memory
if not exist memory\exps mkdir memory\exps
if not exist memory\exps\single_random_models_gpt35 mkdir memory\exps\single_random_models_gpt35

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "API_SERVER=1"
set "GAME_ID=202"
set "EXP_DIR=./memory/exps/single_random_models_gpt35"

echo Starting single baseline random-model-mode game: %GAME_ID%
echo Player assignment: fixed role assignment + random model pool
date /t & time /t

conda run --no-capture-output -n werewolf python run_werewolf.py ^
  --current-game-number %GAME_ID% ^
  --message-window 20 ^
  --max-tokens 100 ^
  --temperature 0.3 ^
  --use-api-server %API_SERVER% ^
  --environment-config ./examples/werewolf.json ^
  --role-config ./config/role_config/6players.json ^
  --logs-path-to ./logs ^
  --player-assignment ./config/player_assignment/6_no_guard_player_assignment_random_gpt35.json ^
  --model-config ./config/model_config/model_config.json ^
  --agent-mode baseline ^
  --save-exps-incremental ^
  --exps-path-to %EXP_DIR% ^
  > ./logs/%GAME_ID%.con 2>&1

echo Single baseline random-model-mode game %GAME_ID% finished. Check ./logs/%GAME_ID%.con, ./logs/%GAME_ID%.md and %EXP_DIR%
popd
endlocal
