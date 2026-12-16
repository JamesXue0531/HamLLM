param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py311 = "C:\Users\58409\AppData\Local\Programs\Python\Python311\python.exe"

if (Test-Path $Py311) {
    & $Py311 (Join-Path $RepoRoot "scripts\upload_to_hf.py") @ExtraArgs
} else {
    python (Join-Path $RepoRoot "scripts\upload_to_hf.py") @ExtraArgs
}
exit $LASTEXITCODE
