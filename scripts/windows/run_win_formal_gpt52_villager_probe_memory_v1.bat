@echo off
setlocal
cd /d "%~dp0\..\.."

echo Running formal_gpt52_villager_probe_memory_v1...
D:\anaconda3\envs\werewolf\python.exe run_experiments.py --config .\config\experiments\formal_gpt52_villager_probe_memory_v1.json

endlocal
