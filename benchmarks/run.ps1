# Run from a clean shell on the host being measured. Builds are sequential.
[CmdletBinding()]
param([string]$OutputDirectory = (Join-Path $PSScriptRoot '../target/measurements'))
$ErrorActionPreference = 'Stop'
$previousFlags = $env:RUSTFLAGS
$previousCase = $env:CORNERSTONE_CONTROL
$previousTarget = $env:CARGO_TARGET_DIR
if ($env:CARGO_ENCODED_RUSTFLAGS) { throw 'Clear CARGO_ENCODED_RUSTFLAGS before running the sweep.' }
$null = New-Item -ItemType Directory -Force -Path $OutputDirectory
$directory = (Resolve-Path -LiteralPath $OutputDirectory).Path

function Measure-PopulationSweep([string]$Control, [string]$Flags) {
    $env:CORNERSTONE_CONTROL = $Control
    $env:RUSTFLAGS = $Flags
    if (!$Control) { $env:CORNERSTONE_CONTROL = $null }
    $rows = cargo bench --quiet --locked --bench populations
    if ($LASTEXITCODE -ne 0 -or $rows.Count -lt 2) { throw "Sweep failed for '$Control'" }
    if ($Control) { $rows | Select-Object -Skip 1 } else { $rows }
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (!$env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR = Join-Path (Get-Location) 'target' }
    Write-Host 'Measuring portable, explicit SIMD and automatic dispatch'
    $results = @(Measure-PopulationSweep '' '')
    Write-Host 'Measuring native and unvectorized compiler controls'
    $results += @(Measure-PopulationSweep 'native' '-Ctarget-cpu=native')
    $results += @(Measure-PopulationSweep 'unvectorized' '-Cno-vectorize-loops -Cno-vectorize-slp')
    $results | Set-Content -Encoding ascii -LiteralPath (Join-Path $directory 'populations.csv')
    $env:CORNERSTONE_CONTROL = $null
    $env:RUSTFLAGS = $null
    Write-Host 'Measuring Bevy table fragmentation'
    $ecs = cargo run --quiet --release --locked --manifest-path benchmarks/ecs/Cargo.toml
    if ($LASTEXITCODE -ne 0 -or $ecs.Count -lt 2) { throw 'ECS benchmark failed' }
    $ecs | Set-Content -Encoding ascii -LiteralPath (Join-Path $directory 'tables.csv')
    $template = Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $PSScriptRoot 'report.template.html')
    $report = $template.Replace('SWEEP_DATA', ($results -join "`n")).Replace('TABLE_DATA', ($ecs -join "`n"))
    [IO.File]::WriteAllText((Join-Path $directory 'index.html'), $report)
    Write-Host "Results saved in $directory"
} finally {
    Pop-Location
    $env:RUSTFLAGS = $previousFlags
    $env:CORNERSTONE_CONTROL = $previousCase
    $env:CARGO_TARGET_DIR = $previousTarget
}
