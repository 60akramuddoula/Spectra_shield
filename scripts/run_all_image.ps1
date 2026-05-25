# SpectraShield — Run all 5 image datasets with all 5 backbones
# Produces results for Table 1 (Classification Accuracy across 5 datasets)

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "SpectraShield — Full Image Training Suite" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "Datasets: LFW, MNIST, AT&T, CIFAR-10, MedMNIST" -ForegroundColor Yellow
Write-Host "Models:   AlexNet, VGG-16, ResNet-18, DenseNet-121, ViT" -ForegroundColor Yellow

$datasets = @("lfw", "mnist", "att", "cifar10", "medmnist")
$backbones = @("alexnet", "vgg16", "resnet18", "densenet121", "vit")
$total = $datasets.Count * $backbones.Count
$count = 0

foreach ($ds in $datasets) {
    Write-Host "`n============================================" -ForegroundColor Cyan
    Write-Host "DATASET: $($ds.ToUpper())" -ForegroundColor Green
    Write-Host "============================================" -ForegroundColor Cyan

    foreach ($bb in $backbones) {
        $count++
        Write-Host "`n[$count/$total] Training $bb on $ds..." -ForegroundColor Yellow
        python train_image.py --backbone $bb --dataset $ds --config "configs/$ds.yaml"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "WARNING: $bb on $ds failed" -ForegroundColor Red
        } else {
            Write-Host "DONE: $bb on $ds" -ForegroundColor Green
        }
    }
}

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "All image training complete! ($total runs)" -ForegroundColor Cyan
Write-Host "Results saved to: results/checkpoints/<dataset>/<backbone>/" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan
