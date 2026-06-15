$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Python = "D:/Anaconda3/python.exe"
$RunLog = Join-Path $ProjectRoot "outputs/logs/stage5_full_powershell_run.log"

Set-Location $ProjectRoot
New-Item -ItemType Directory -Force -Path "outputs/logs", "outputs/results", "data/processed", "models" | Out-Null

function Run-Step {
    param(
        [string]$Name,
        [string[]]$StepArgs
    )
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$stamp] START $Name" | Tee-Object -FilePath $RunLog -Append
    & $Python @StepArgs *>> $RunLog
    if ($LASTEXITCODE -ne 0) {
        $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        "[$stamp] FAILED $Name exit_code=$LASTEXITCODE" | Tee-Object -FilePath $RunLog -Append
        exit $LASTEXITCODE
    }
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$stamp] DONE $Name" | Tee-Object -FilePath $RunLog -Append
}

"========== Stage 5 full run started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==========" | Tee-Object -FilePath $RunLog -Append

Run-Step "5.1-5.3 sentiment features" @(
    "code/14_finbert_sentiment_features.py",
    "--fallback-dictionary",
    "--max-text-chars", "8000",
    "--max-sentences-per-doc", "30",
    "--batch-size", "8",
    "--progress-every", "500"
)

Run-Step "5.4 merge sentiment features" @(
    "code/15_merge_finbert_features.py"
)

Run-Step "5.6 train models with sentiment" @(
    "code/16_train_models_with_finbert.py"
)

"========== Stage 5 full run finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==========" | Tee-Object -FilePath $RunLog -Append
