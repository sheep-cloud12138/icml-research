param(
    [ValidateSet("smoke", "full", "verify")]
    [string]$Mode = "smoke"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$env:PYTHONPATH = $root

if ($Mode -eq "smoke") {
    $out = Join-Path $root "research/results/repro_smoke"
    New-Item -ItemType Directory -Force $out | Out-Null

    python -m research.e49_online_augmentation `
        --out (Join-Path $out "e49") `
        --folds 0 --seeds 4 --epochs 15 --patience 3
    if ($LASTEXITCODE -ne 0) { throw "E49 smoke failed." }

    python -m research.e57_epistemic_probe `
        --checkpoints (Join-Path $out "e49") `
        --folds 0 --seed 4 --out (Join-Path $out "e57.json")
    if ($LASTEXITCODE -ne 0) { throw "E57 smoke failed." }

    python -m research.e62_fact_order_dose_probe `
        --folds 0 --seeds 0 --epochs 15 --patience 3 `
        --out (Join-Path $out "e62.json")
    if ($LASTEXITCODE -ne 0) { throw "E62 smoke failed." }

    python -m research.e78_readout_steering `
        --checkpoints (Join-Path $out "e49") `
        --folds 0 --seed 4 --out (Join-Path $out "e78.json")
    if ($LASTEXITCODE -ne 0) { throw "E78 smoke failed." }
} elseif ($Mode -eq "full") {
    $out = Join-Path $root "research/results"

    python -m research.e49_online_augmentation `
        --out (Join-Path $out "e49_full") `
        --folds 0 1 2 3 4 --seeds 0 1 2 3 4
    if ($LASTEXITCODE -ne 0) { throw "E49 full run failed." }

    python -m research.e57_epistemic_probe `
        --checkpoints (Join-Path $out "e49_full") `
        --folds 0 1 2 3 4 --seed 4 `
        --out (Join-Path $out "e57_epistemic_probe.json")
    if ($LASTEXITCODE -ne 0) { throw "E57 full run failed." }

    python -m research.e61_probe_across_seeds
    if ($LASTEXITCODE -ne 0) { throw "E61 full run failed." }

    python -m research.e62_fact_order_dose_probe
    if ($LASTEXITCODE -ne 0) { throw "E62 full run failed." }

    python -m research.e78_readout_steering `
        --checkpoints (Join-Path $out "e49_full") `
        --folds 0 1 2 3 4 --seed 4 `
        --out (Join-Path $out "e78_readout_steering.json")
    if ($LASTEXITCODE -ne 0) { throw "E78 full run failed." }
} else {
    python -m research.verify_main_results --results-root (Join-Path $root "research/results")
    if ($LASTEXITCODE -ne 0) { throw "Result verification failed." }
}

Write-Output "Reproduction finished: $Mode"
