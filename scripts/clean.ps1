# SpectraShield — Clean old checkpoints, results, and logs
# PowerShell script for Windows (VS Code compatible)

Write-Host "Cleaning SpectraShield results..." -ForegroundColor Yellow

$dirs = @("results/checkpoints", "results/logs", "results/tables")

foreach ($dir in $dirs) {
    if (Test-Path $dir) {
        Remove-Item -Recurse -Force $dir
        Write-Host "  Removed: $dir" -ForegroundColor Red
    }
}

# Also clean throughput results
if (Test-Path "results/throughput.json") {
    Remove-Item "results/throughput.json"
    Write-Host "  Removed: results/throughput.json" -ForegroundColor Red
}

Write-Host "Clean complete." -ForegroundColor Green
