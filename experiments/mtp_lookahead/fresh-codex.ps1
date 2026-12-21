param(
    [string] $ReviewDir = (Get-Location).Path,
    [string] $OutputFile
)

$ErrorActionPreference = "Stop"
$reviewPrompt = @($input) -join "`n"
if ([string]::IsNullOrWhiteSpace($reviewPrompt)) {
    throw "No review prompt provided through stdin."
}

$catalogSource = Join-Path $env:USERPROFILE ".codex\cc-switch-model-catalog.json"
$catalogFixed = Join-Path $env:TEMP "codex-catalog-max-to-high.json"
((Get-Content -Raw $catalogSource) -replace '"effort": "max"', '"effort": "high"') |
    Set-Content -NoNewline -Encoding utf8 $catalogFixed
$catalogTomlPath = $catalogFixed.Replace("\", "/")

$codexArgs = @(
    "exec", "--ephemeral", "--skip-git-repo-check", "-s", "danger-full-access",
    "-C", $ReviewDir,
    "-c", "model_catalog_json='$catalogTomlPath'"
)
if ($OutputFile) {
    $codexArgs += @("-o", $OutputFile)
}
$codexArgs += "-"

$reviewPrompt | & codex @codexArgs
exit $LASTEXITCODE
