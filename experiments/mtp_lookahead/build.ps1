$ErrorActionPreference = "Stop"

python -m py_compile pilot.py interventions.py head_analysis.py analyze.py `
    test_protocol.py prepare_blind_review.py
python test_protocol.py
pdflatex -interaction=nonstopmode -halt-on-error paper.tex | Out-Null
pdflatex -interaction=nonstopmode -halt-on-error paper.tex | Out-Null
python prepare_blind_review.py
$validator = Join-Path $env:USERPROFILE `
    ".codex\skills\paper-blind-review\scripts\validate_comparator_set.py"
if (Test-Path $validator) {
    python $validator private_mapping.csv --target-id D `
        --target-journal "International Conference on Machine Learning (ICML)"
}
python analyze.py
Write-Output "Artifact build completed."
