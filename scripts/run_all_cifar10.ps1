# SpectraShield — Run all CIFAR-10 experiments
# PowerShell script for Windows (VS Code compatible)

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "SpectraShield — CIFAR-10 Experiments" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

$backbones = @("alexnet", "vgg16", "resnet18", "densenet121", "vit")

foreach ($bb in $backbones) {
    Write-Host "`nTraining $bb..." -ForegroundColor Yellow
    python train_image.py --backbone $bb --config configs/cifar10.yaml
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: $bb training failed!" -ForegroundColor Red
    } else {
        Write-Host "$bb training complete." -ForegroundColor Green
    }
}

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "All CIFAR-10 experiments complete!" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
