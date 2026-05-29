@echo off
setlocal

rem Resolve this launcher folder to an absolute path (do NOT rely on %~dp0 after pushd).
for %%I in ("%~dp0.") do set "SCRIPT_DIR=%%~fI"

pushd "%SCRIPT_DIR%\..\.."

if not exist logs mkdir logs
if not exist logs\launcher mkdir logs\launcher
if not exist artifacts mkdir artifacts
if not exist memory mkdir memory

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

rem Usage:
rem   run_win_experiments_full.bat [config.json] [extra args...]
rem Examples:
rem   run_win_experiments_full.bat .\config\experiments\smoke_crossplay_3models_parallel3_v1.json --max-workers 3
rem   run_win_experiments_full.bat .\config\experiments\main_6p_three_regimes_v1.json --max-workers 6 --timeout-sec 7200

set "CONFIG=%~1"
if "%CONFIG%"=="" set "CONFIG=./config/experiments/smoke_crossplay_3models_parallel3_v1.json"
if not "%~1"=="" shift

rem If CONFIG was provided as a relative path from this launcher folder (e.g. ..\..\config\...),
rem it will not exist relative to repo root after we pushd. In that case, resolve it via %~dp0.
set "RAW_CONFIG=%CONFIG%"
if not "%RAW_CONFIG%"=="" (
  if exist "%RAW_CONFIG%" (
    for %%I in ("%RAW_CONFIG%") do set "CONFIG=%%~fI"
  ) else (
    for %%I in ("%SCRIPT_DIR%\%RAW_CONFIG%") do set "CONFIG=%%~fI"
  )
)

rem Build EXTRA_ARGS from the remaining arguments. Note: `%*` is not affected by SHIFT in cmd.
setlocal EnableDelayedExpansion
set "EXTRA_ARGS="
:collect_args
if "%~1"=="" goto collected_args
set "EXTRA_ARGS=!EXTRA_ARGS! %1"
shift
goto collect_args
:collected_args
endlocal & set "EXTRA_ARGS=%EXTRA_ARGS%"

rem Prefer a direct interpreter path (mirrors other launchers in this folder).
set "PYTHON_EXE=D:\anaconda3\envs\werewolf\python.exe"
set "LAUNCH_LOG=.\logs\launcher\experiments_full_launcher.log"

echo Starting FULL experiment batch run...
echo Config: %CONFIG%
echo Python: %PYTHON_EXE%
echo Extra args: %EXTRA_ARGS%
echo Time:
date /t
time /t

if exist "%PYTHON_EXE%" (
  "%PYTHON_EXE%" run_experiments_full.py --config "%CONFIG%" %EXTRA_ARGS% > "%LAUNCH_LOG%" 2>&1
) else (
  echo WARN: %PYTHON_EXE% not found. Falling back to conda run. >> "%LAUNCH_LOG%"
  conda run --no-capture-output -n werewolf python run_experiments_full.py --config "%CONFIG%" %EXTRA_ARGS% >> "%LAUNCH_LOG%" 2>&1
)

echo.
echo Finished. Launcher log:
echo %LAUNCH_LOG%
echo Experiment logs:
echo .\logs\experiments\(experiment_id)_full

if exist "%LAUNCH_LOG%" (
  type "%LAUNCH_LOG%" | more
) else (
  echo WARN: launcher log not found: %LAUNCH_LOG%
)

popd
endlocal
