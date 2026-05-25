# SpectraShield — Run all FiQA experiments + throughput measurement
# PowerShell script for Windows (VS Code compatible)

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "SpectraShield — FiQA Experiments" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

$backbones = @("bilstm", "textcnn", "transenc", "bert", "roberta")

foreach ($bb in $backbones) {
    Write-Host "`nTraining $bb..." -ForegroundColor Yellow
    python train_text.py --backbone $bb --config configs/fiqa.yaml
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: $bb training failed!" -ForegroundColor Red
    } else {
        Write-Host "$bb training complete." -ForegroundColor Green
    }
}

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "Measuring throughput for all text models..." -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

python measure_throughput.py --all --config configs/fiqa.yaml

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "All FiQA experiments complete!" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
