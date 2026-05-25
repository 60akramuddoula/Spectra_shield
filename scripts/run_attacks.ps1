# SpectraShield — Run all privacy attacks + image throughput
# PowerShell script for Windows (VS Code compatible)

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "SpectraShield — Privacy Attack Evaluation" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

# Step 1: Measure image throughput (Table 4)
Write-Host "`nMeasuring image throughput (Table 4)..." -ForegroundColor Yellow
python measure_image_throughput.py --all --config configs/cifar10.yaml
if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: Image throughput measurement failed" -ForegroundColor Red
}

# Step 2: Run NND + IMA attacks (Tables 5 & 6)
Write-Host "`nRunning privacy attacks (Tables 5 & 6)..." -ForegroundColor Yellow
python run_attacks.py --all_backbones --config configs/fiqa.yaml
if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNING: Attack evaluation failed" -ForegroundColor Red
}

# Step 3: Generate all 6 tables
Write-Host "`nGenerating all 6 paper tables..." -ForegroundColor Yellow
python generate_tables.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Table generation failed" -ForegroundColor Red
}

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "All attack evaluations complete!" -ForegroundColor Cyan
Write-Host "Tables saved to: results/tables/" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan
