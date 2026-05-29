# Windows Launchers

This folder contains the Windows launcher scripts for local runs and experiment entrypoints.

- `run_win*.bat`: Windows batch launchers.
- `run_temp_camp_pairwise.ps1`: Shared PowerShell helper used by the temporary camp pairwise launchers.
- `run_win_experiments_full.bat`: Runs `run_experiments_full.py` to force the `full` agent preset in batch experiments.

All scripts are written to switch back to the repository root before executing, so they can be launched directly from this folder.
