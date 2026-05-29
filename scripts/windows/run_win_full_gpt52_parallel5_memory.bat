@echo off
setlocal
pushd "%~dp0\..\.."

if not exist logs mkdir logs
if not exist logs\launcher mkdir logs\launcher
if not exist artifacts mkdir artifacts
if not exist memory mkdir memory

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "CONFIG=./config/experiments/full_gpt52_parallel5_memory_v1.json"
set "PYTHON_EXE=D:\anaconda3\envs\werewolf\python.exe"
set "LAUNCH_LOG=./logs/launcher/full_gpt52_parallel5_memory_launcher.log"

echo Starting GPT-5.2 full-mode parallel-5 memory run...
echo Config: %CONFIG%
echo.
echo This launcher uses the new policy memory only.
echo It intentionally does not pass any legacy exp-saving flags.
echo.
date /t
time /t

"%PYTHON_EXE%" run_experiments.py --config %CONFIG% --max-workers 5 > %LAUNCH_LOG% 2>&1

echo.
echo Finished. Launcher log:
echo %LAUNCH_LOG%
echo Experiment logs:
echo ./logs/experiments/full_gpt52_parallel5_memory_v1
echo Policy memory root:
echo ./memory/policy/experiments/full_gpt52_parallel5_memory_v1

popd
endlocal
