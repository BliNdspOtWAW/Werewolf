@echo off
setlocal
pushd "%~dp0\..\.."

if not exist logs mkdir logs
if not exist logs\launcher mkdir logs\launcher
if not exist artifacts mkdir artifacts
if not exist memory mkdir memory

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "CONFIG=./config/experiments/smoke_crossplay_3models_parallel3_v1.json"
set "PYTHON_EXE=D:\anaconda3\envs\werewolf\python.exe"
set "LAUNCH_LOG=./logs/launcher/crossplay_3models_parallel3_launcher.log"

echo Starting crossplay 3-models parallel-3 run...
echo Config: %CONFIG%
echo Time:
date /t
time /t

"%PYTHON_EXE%" run_experiments.py --config %CONFIG% > %LAUNCH_LOG% 2>&1

echo.
echo Finished. Launcher log:
echo %LAUNCH_LOG%
echo Experiment logs:
echo ./logs/experiments/smoke_crossplay_3models_parallel3_v1

popd
endlocal
