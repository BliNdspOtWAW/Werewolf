@echo off
setlocal
pushd "%~dp0\..\.."

if not exist logs mkdir logs
if not exist memory mkdir memory
if not exist memory\exps mkdir memory\exps
if not exist memory\exps\batch mkdir memory\exps\batch

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "API_SERVER=1"
set "ROLES_ASSIGNMENT=./config/roles_assignment_by_name_example.json"

echo Starting API Server: %API_SERVER%
date /t & time /t

:: Launch 3 games in background and capture each child process log in its own .con file.
for /L %%i in (1,1,3) do (
    echo Launching Combat %%i...
    start "" /b cmd /c "conda run --no-capture-output -n werewolf python run_werewolf.py ^
      --current-game-number %%i ^
      --message-window 20 ^
      --answer-topk 5 ^
      --retri-question-number 5 ^
      --exps-retrieval-threshold 0.80 ^
      --similar-exps-threshold 0.01 ^
      --max-tokens 100 ^
      --temperature 0.3 ^
      --use-api-server %API_SERVER% ^
      --environment-config ./examples/werewolf.json ^
      --role-config ./config/1.json ^
      --roles-assignment %ROLES_ASSIGNMENT% ^
      --agent-mode baseline ^
      --save-exps-incremental ^
      --use-crossgame-ques ^
      --exps-path-to ./memory/exps/batch ^
      --ques-path-to ./exps/ques ^
      --logs-path-to ./logs ^
      --who-use-ques Player 1 Player 2 Player 3 Player 4 Player 5 Player 6 Player 7 ^
      1>>.\logs\%%i.con 2>&1"
)

echo All 3 processes started in background with roles assignment %ROLES_ASSIGNMENT%. Check ./logs for output.
popd
endlocal
