param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = (Join-Path $PSScriptRoot 'code') + ';' + (Join-Path $PSScriptRoot 'runtime')
$env:PYTHONUTF8 = '1'
& $Python (Join-Path $PSScriptRoot 'code\run_experiments.py')
if ($LASTEXITCODE -ne 0) { throw 'Training or evaluation failed. See results logs.' }
& $Python (Join-Path $PSScriptRoot 'code\build_results.py') --root $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Result generation failed.' }
& $Python (Join-Path $PSScriptRoot 'code\verify_experiment.py') --root $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Result verification failed.' }
