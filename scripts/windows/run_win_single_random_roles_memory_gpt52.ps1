param(
    [string]$BaseConfig = ".\config\experiments\memory_exp_parallel5_random_roles_v1.json",
    [string]$PythonExe = "D:\anaconda3\envs\werewolf\python.exe",
    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $repoRoot

$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$gid = Get-Date -Format "MMddHHmm"
$configPath = Resolve-Path $BaseConfig
$cfg = Get-Content $configPath -Raw | ConvertFrom-Json

$cfg.experiment_id = "memory_exp_auto_$ts"
$cfg.schedule.start_game_number = [int]$gid
$cfg.schedule.max_workers = 1
$cfg.suites[0].repeats = 1

$out = Join-Path $repoRoot "tmp\memory_exp_auto_$ts.json"
$json = $cfg | ConvertTo-Json -Depth 20
[System.IO.File]::WriteAllText($out, $json, (New-Object System.Text.UTF8Encoding($false)))

Write-Host "Generated config: $out"
Write-Host "Experiment ID: $($cfg.experiment_id)"
Write-Host "Start game number: $($cfg.schedule.start_game_number)"

$args = @("run_experiments.py", "--config", $out, "--no-resume")
if ($PlanOnly) {
    $args = @("run_experiments.py", "--config", $out, "--plan-only")
}

& $PythonExe @args
exit $LASTEXITCODE
