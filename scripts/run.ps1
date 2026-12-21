[CmdletBinding()]
param(
    [ValidateSet('pilot', 'evaluation', 'shopping')][string]$Phase = 'evaluation',
    [ValidateSet('4b', '9b', '27b')][string[]]$Models = @('4b'),
    [ValidateRange(1, 500)][int]$PerClass = 40,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$')][string]$RunName,
    [string]$ArchivePath,
    [switch]$ExcludePrevious,
    [ValidateRange(1, 32)][int]$Bf16BatchSize = 1,
    [ValidateRange(1, 8)][int]$GgufParallel = 1,
    [ValidateSet('vulkan', 'cuda')][string]$GgufBackend = 'vulkan',
    [ValidateRange(4, 1000)][int]$GgufChunkSize = 60,
    [switch]$Fetch,
    [switch]$FullArchive
)

$ErrorActionPreference = 'Stop'
$PreviousRunName = $env:PHISH_RUN_NAME
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ($ArchivePath) {
        if ($Phase -eq 'shopping') { throw 'ArchivePath is for Zenodo, not the shopping corpus.' }
        if (-not (Test-Path -LiteralPath $ArchivePath -PathType Leaf)) { throw "Archive not found: $ArchivePath" }
        if (-not $RunName) { $RunName = 'zenodo-v2-full' }
        if (-not $PSBoundParameters.ContainsKey('PerClass')) { $PerClass = 500 }
        if (-not $PSBoundParameters.ContainsKey('Bf16BatchSize')) { $Bf16BatchSize = 32 }
        if (-not $PSBoundParameters.ContainsKey('GgufParallel')) { $GgufParallel = 4 }
        if (-not $PSBoundParameters.ContainsKey('GgufChunkSize')) { $GgufChunkSize = 160 }
    }
    if ($RunName) { $env:PHISH_RUN_NAME = $RunName }
    $DataDirectory = 'data'
    $ResultsDirectory = 'results'
    if ($env:PHISH_RUN_NAME) {
        if ($env:PHISH_RUN_NAME -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$') { throw 'Invalid run name.' }
        $DataDirectory = "data/runs/$env:PHISH_RUN_NAME"
        $ResultsDirectory = "results/runs/$env:PHISH_RUN_NAME"
    }
    $ExperimentPython = Join-Path (Get-Location) '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $ExperimentPython)) {
        throw 'Create the project .venv and install dependencies using README.md.'
    }
    $env:HF_HOME = Join-Path (Get-Location) '.cache/hf'
    function Invoke-ExperimentPython {
        & $ExperimentPython -X utf8 -B @args
        if ($LASTEXITCODE -ne 0) {
            throw "Python exited with code $LASTEXITCODE."
        }
    }
    if ($Fetch) {
        if ($Phase -eq 'shopping') {
            Invoke-ExperimentPython -m src.fetch_shopping
        } elseif (-not $ArchivePath -and $FullArchive) {
            Invoke-ExperimentPython -m src.fetch dataset
        } elseif (-not $ArchivePath) {
            Invoke-ExperimentPython -m src.fetch_subset --per-class $PerClass
        }
        foreach ($Model in $Models) {
            Invoke-ExperimentPython -m src.fetch $Model
        }
    }
    if (-not (Test-Path -LiteralPath "$DataDirectory/processed/$Phase-summary.json")) {
        if ($Phase -eq 'shopping') {
            Invoke-ExperimentPython -m src.prepare --source shopping
        } elseif ($ArchivePath) {
            $PrepareArgs = @('-m', 'src.prepare', '--archive', $ArchivePath, '--per-class', $PerClass)
            if ($ExcludePrevious -or $env:PHISH_RUN_NAME -eq 'zenodo-v2-full') { $PrepareArgs += '--exclude-previous' }
            Invoke-ExperimentPython @PrepareArgs
        } elseif ($FullArchive) {
            Invoke-ExperimentPython -m src.prepare --per-class $PerClass
        } else {
            Invoke-ExperimentPython -m src.prepare --fragments --per-class $PerClass
        }
    }
    foreach ($Model in $Models) {
        $BatchSize = if ($Model -eq '27b') { $GgufParallel } else { $Bf16BatchSize }
        $PilotBatchSize = if ($ArchivePath -and $Model -ne '27b') { [Math]::Min(8, $BatchSize) } else { $BatchSize }
        if ($Phase -eq 'evaluation') {
            Invoke-ExperimentPython -m src.infer $Model pilot --batch-size $PilotBatchSize --gguf-backend $GgufBackend --retry-runtime-errors
        }
        if ($Model -eq '27b' -and $Phase -eq 'evaluation') {
            $SampleCount = @(Get-Content -Raw -Encoding utf8 "$DataDirectory/manifests/$Phase-labels.json" | ConvertFrom-Json).Count
            $ConditionCount = (Get-Content -Raw -Encoding utf8 'configs/experiment.json' | ConvertFrom-Json).conditions.Count
            $ChunkCount = [Math]::Ceiling($SampleCount * $ConditionCount / $GgufChunkSize)
            $Retries = 0
            for ($Chunk = 0; $Chunk -lt $ChunkCount; $Chunk++) {
                try {
                    Invoke-ExperimentPython -m src.infer $Model $Phase --batch-size $BatchSize --gguf-backend $GgufBackend --chunk-size $GgufChunkSize --retry-runtime-errors
                    $Retries = 0
                } catch {
                    if ($Retries -ge 2) { throw }
                    $Retries++
                    $Chunk--
                    Write-Warning '27B stopped during inference. Restarting from the last saved result.'
                    Start-Sleep -Seconds 3
                }
            }
        } elseif ($Phase -eq 'pilot') {
            Invoke-ExperimentPython -m src.infer $Model $Phase --batch-size $PilotBatchSize --gguf-backend $GgufBackend --retry-runtime-errors
        } else {
            Invoke-ExperimentPython -m src.infer $Model $Phase --batch-size $BatchSize --gguf-backend $GgufBackend --retry-runtime-errors
        }
    }
    if ($ArchivePath -and $Phase -eq 'evaluation' -and -not (Test-Path -LiteralPath "$ResultsDirectory/metrics/evaluation/baseline.json")) {
        Invoke-ExperimentPython -m src.baseline --archive $ArchivePath
    }
    Invoke-ExperimentPython -m src.evaluate $Phase --gguf-backend $GgufBackend
    Invoke-ExperimentPython -m src.figures $Phase
} finally {
    $env:PHISH_RUN_NAME = $PreviousRunName
    Pop-Location
}
