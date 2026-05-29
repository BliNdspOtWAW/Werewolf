param(
    [Parameter(Mandatory = $true)]
    [string]$ApiKey,

    [string]$ApiBaseUrl = "https://api.bltcy.ai/v1",

    [string]$ModelA = "gpt-5.2",

    [string]$ModelB = "claude-sonnet-4.5",

    [string]$ExperimentId = "temp_camp_pairwise_v1",

    [int]$StartGameNumber = 5600,

    [int]$MaxWorkers = 3,

    [string]$EnvironmentConfig = "./examples/werewolf.json",

    [string]$RoleConfig = "./config/role_config/6players.json",

    [string[]]$RoleTemplates = @(
        "./config/role_assignment/6players_1.json",
        "./config/role_assignment/6players_2.json",
        "./config/role_assignment/6players_3.json"
    ),

    [string[]]$Directions = @("single"),

    [int]$Repeats = 1
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $repoRoot
$envPath = Join-Path $repoRoot ".env"
$envBackupPath = Join-Path $repoRoot ".env.temp_backup"
$tempConfigPath = Join-Path $repoRoot "config\experiments\__temp_camp_pairwise_runtime.json"
$pythonExe = "D:\anaconda3\envs\werewolf\python.exe"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Restore-EnvFile {
    if (Test-Path -LiteralPath $envBackupPath) {
        Move-Item -LiteralPath $envBackupPath -Destination $envPath -Force
    } elseif (Test-Path -LiteralPath $envPath) {
        Remove-Item -LiteralPath $envPath -Force
    }
}

try {
    if (Test-Path -LiteralPath $envBackupPath) {
        Remove-Item -LiteralPath $envBackupPath -Force
    }
    if (Test-Path -LiteralPath $envPath) {
        Move-Item -LiteralPath $envPath -Destination $envBackupPath -Force
    }

    $envContent = @(
        "API_KEY=$ApiKey"
        "API_BASE_URL=$ApiBaseUrl"
    ) -join [Environment]::NewLine
    [System.IO.File]::WriteAllText($envPath, $envContent, $utf8NoBom)

    $config = [ordered]@{
        experiment_id = $ExperimentId
        base_args = [ordered]@{
            environment_config = $EnvironmentConfig
            role_config = $RoleConfig
            model_config = "./config/model_config/model_config.json"
            agent_mode = "baseline"
            message_window = 20
            max_tokens = 100
            temperature = 0.3
            use_api_server = 1
            save_exps_incremental = $true
        }
        output_roots = [ordered]@{
            logs = "./logs/experiments"
            eval = "./artifacts/eval"
            exps = "./memory/exps/experiments"
        }
        schedule = [ordered]@{
            start_game_number = $StartGameNumber
            repeats = 1
            max_workers = $MaxWorkers
            timeout_sec = 7200
            resume = $true
            fail_fast = $false
        }
        suites = @(
            [ordered]@{
                name = "temp_camp_pairwise"
                type = "camp_pairwise_cross_play"
                models = @($ModelA, $ModelB)
                role_templates = $RoleTemplates
                directions = $Directions
                repeats = $Repeats
            }
        )
    }

    $configJson = $config | ConvertTo-Json -Depth 10
    [System.IO.File]::WriteAllText($tempConfigPath, $configJson, $utf8NoBom)

    Write-Host "Running camp pairwise experiment with temporary API key..."
    Write-Host "Model A: $ModelA"
    Write-Host "Model B: $ModelB"
    Write-Host "API_BASE_URL: $ApiBaseUrl"
    Write-Host "Experiment ID: $ExperimentId"
    Write-Host "Max workers: $MaxWorkers"

    & $pythonExe run_experiments.py --config $tempConfigPath
}
finally {
    if (Test-Path -LiteralPath $tempConfigPath) {
        Remove-Item -LiteralPath $tempConfigPath -Force
    }
    Restore-EnvFile
    Pop-Location
}
