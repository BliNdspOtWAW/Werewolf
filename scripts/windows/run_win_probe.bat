@echo off
setlocal
pushd "%~dp0\..\.."

if not exist logs mkdir logs

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "API_SERVER=0"
set "GAME_ID=19"

echo Starting single baseline game: %GAME_ID%
date /t & time /t

conda run --no-capture-output -n werewolf python run_werewolf.py ^
  --current-game-number %GAME_ID% ^
  --message-window 20 ^
  --answer-topk 5 ^
  --retri-question-number 5 ^
  --exps-retrieval-threshold 0.80 ^
  --similar-exps-threshold 0.01 ^
  --max-tokens 100 ^
  --temperature 0.3 ^
  --use-api-server %API_SERVER% ^
  --environment-config ./examples/werewolf.json ^
  --role-config ./config/role_config/6_no_guard_role_config.json ^
  --save-exps-incremental ^
  --exps-path-to ./exps/exps ^
  --logs-path-to ./logs ^
  --roles-assignment ./config/role_assignment/6_no_guard.json ^
  --player-assignment ./config/player_assignment/6_no_guard_player_assignment.json ^
  --agent-mode baseline ^
  > ./logs/%GAME_ID%.con 2>&1

echo Baseline game %GAME_ID% finished. Check ./logs/%GAME_ID%.con and ./logs/%GAME_ID%.md
popd
endlocal
