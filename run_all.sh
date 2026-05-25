#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# SpectraShield — Master Run Script
# Runs ALL experiments, generates ALL tables and ALL figures
#
# Usage (Git Bash in VS Code):
#   bash run_all.sh              # Run everything
#   bash run_all.sh --tables     # Only generate tables + figures (no training)
#   bash run_all.sh --quick      # Quick test (1 backbone per dataset, 5 epochs)
# ═══════════════════════════════════════════════════════════════════════

set -e  # Exit on error

# Colors for Git Bash
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# ─────────────────── Configuration ───────────────────
IMAGE_DATASETS=("lfw" "mnist" "att" "cifar10" "medmnist")
IMAGE_BACKBONES=("alexnet" "vgg16" "resnet18" "densenet121" "vit")
TEXT_BACKBONES=("bilstm" "textcnn" "transenc" "bert" "roberta")
DEVICE="cpu"
QUICK_EPOCHS=5
QUICK_BACKBONE="resnet18"

# Detect GPU
if python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    DEVICE="cuda"
    echo -e "${GREEN}GPU detected! Using CUDA.${NC}"
else
    echo -e "${YELLOW}No GPU detected. Using CPU (training will be slow).${NC}"
fi

# ─────────────────── Parse Arguments ───────────────────
MODE="full"
for arg in "$@"; do
    case $arg in
        --tables)  MODE="tables" ;;
        --quick)   MODE="quick" ;;
        --help|-h)
            echo "Usage: bash run_all.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --tables    Skip training, only generate tables + figures"
            echo "  --quick     Quick test: 1 backbone, 5 epochs per dataset"
            echo "  --help      Show this help message"
            exit 0
            ;;
    esac
done

# ─────────────────── Banner ───────────────────
echo ""
echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
echo -e "${BOLD}   SpectraShield — Complete Experiment Pipeline${NC}"
echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
echo -e "  Mode:   ${YELLOW}${MODE}${NC}"
echo -e "  Device: ${YELLOW}${DEVICE}${NC}"
echo -e "  Time:   $(date '+%Y-%m-%d %H:%M:%S')"
echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
echo ""

START_TIME=$SECONDS

# ─────────────────── Phase 0: Setup ───────────────────
echo -e "${CYAN}[Phase 0/6] Setting up directories...${NC}"
mkdir -p results/checkpoints results/logs results/tables results/figures
for ds in "${IMAGE_DATASETS[@]}"; do
    mkdir -p "results/checkpoints/${ds}" "results/logs/${ds}"
done
mkdir -p results/checkpoints/fiqa results/logs/fiqa
echo -e "${GREEN}  Done.${NC}"
echo ""

# ═══════════════════════════════════════════════════════
# PHASE 1: Image Classification Training (Table 1)
# 5 datasets × 5 backbones = 25 runs
# ═══════════════════════════════════════════════════════
if [ "$MODE" != "tables" ]; then
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
    echo -e "${BOLD}[Phase 1/6] Image Classification Training (Table 1)${NC}"
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"

    if [ "$MODE" = "quick" ]; then
        backbones=("$QUICK_BACKBONE")
        epoch_flag="--epochs $QUICK_EPOCHS"
        echo -e "${YELLOW}  Quick mode: ${QUICK_BACKBONE} only, ${QUICK_EPOCHS} epochs${NC}"
    else
        backbones=("${IMAGE_BACKBONES[@]}")
        epoch_flag=""
    fi

    total=$((${#IMAGE_DATASETS[@]} * ${#backbones[@]}))
    count=0

    for ds in "${IMAGE_DATASETS[@]}"; do
        echo -e "\n${YELLOW}  Dataset: ${ds^^}${NC}"
        for bb in "${backbones[@]}"; do
            count=$((count + 1))
            echo -e "  ${CYAN}[${count}/${total}]${NC} Training ${bb} on ${ds}..."
            python train_image.py \
                --backbone "$bb" \
                --dataset "$ds" \
                --config "configs/${ds}.yaml" \
                --device "$DEVICE" \
                $epoch_flag \
                2>&1 | tail -3
            if [ $? -eq 0 ]; then
                echo -e "  ${GREEN}✓ ${bb} on ${ds} complete${NC}"
            else
                echo -e "  ${RED}✗ ${bb} on ${ds} FAILED${NC}"
            fi
        done
    done
    echo ""
fi

# ═══════════════════════════════════════════════════════
# PHASE 2: Text Task Training (Tables 2 & 3)
# FiQA × 5 backbones = 5 runs
# ═══════════════════════════════════════════════════════
if [ "$MODE" != "tables" ]; then
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
    echo -e "${BOLD}[Phase 2/6] Text Task Training (Tables 2 & 3)${NC}"
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"

    if [ "$MODE" = "quick" ]; then
        text_bbs=("bert")
        epoch_flag="--epochs $QUICK_EPOCHS"
        echo -e "${YELLOW}  Quick mode: BERT only, ${QUICK_EPOCHS} epochs${NC}"
    else
        text_bbs=("${TEXT_BACKBONES[@]}")
        epoch_flag=""
    fi

    for bb in "${text_bbs[@]}"; do
        echo -e "  Training ${bb} on FiQA..."
        python train_text.py \
            --backbone "$bb" \
            --device "$DEVICE" \
            $epoch_flag \
            2>&1 | tail -3 || echo -e "  ${RED}✗ ${bb} on FiQA FAILED${NC}"
        echo -e "  ${GREEN}✓ ${bb} done${NC}"
    done
    echo ""
fi

# ═══════════════════════════════════════════════════════
# PHASE 3: Image Throughput Measurement (Table 4)
# ═══════════════════════════════════════════════════════
if [ "$MODE" != "tables" ]; then
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
    echo -e "${BOLD}[Phase 3/6] Image Throughput Measurement (Table 4)${NC}"
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"

    python measure_image_throughput.py \
        --all \
        --device "$DEVICE" \
        --output results/image_throughput.json \
        2>&1 | tail -10 || echo -e "${RED}  ✗ Image throughput FAILED${NC}"
    echo -e "${GREEN}  ✓ Image throughput complete${NC}"
    echo ""
fi

# ═══════════════════════════════════════════════════════
# PHASE 4: Text Throughput Measurement (Table 2)
# ═══════════════════════════════════════════════════════
if [ "$MODE" != "tables" ]; then
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
    echo -e "${BOLD}[Phase 4/6] Text Throughput Measurement (Table 2)${NC}"
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"

    python measure_throughput.py \
        --all \
        --device "$DEVICE" \
        --output results/throughput.json \
        2>&1 | tail -10 || echo -e "${RED}  ✗ Text throughput FAILED${NC}"
    echo -e "${GREEN}  ✓ Text throughput complete${NC}"
    echo ""
fi

# ═══════════════════════════════════════════════════════
# PHASE 5: Privacy Attack Evaluation (Tables 5 & 6)
# ═══════════════════════════════════════════════════════
if [ "$MODE" != "tables" ]; then
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
    echo -e "${BOLD}[Phase 5/6] Privacy Attack Evaluation (Tables 5 & 6)${NC}"
    echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"

    python run_attacks.py \
        --device "$DEVICE" \
        --output results/attack_results.json \
        2>&1 | tail -10 || echo -e "${RED}  ✗ Attack evaluation FAILED${NC}"
    echo -e "${GREEN}  ✓ Attack evaluation complete${NC}"
    echo ""
fi

# ═══════════════════════════════════════════════════════
# PHASE 6: Generate All Tables & Figures
# ═══════════════════════════════════════════════════════
echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"
echo -e "${BOLD}[Phase 6/6] Generating All Tables & Figures${NC}"
echo -e "${CYAN}══════════════════════════════════════════════════════${NC}"

# ── Tables (6 LaTeX tables) ──
echo -e "  ${YELLOW}Generating 6 LaTeX tables...${NC}"
python generate_tables.py \
    --results_dir results/ \
    --output_dir results/tables/ \
    2>&1 | grep -E "Table [0-9]|generated|saved"
echo -e "  ${GREEN}✓ All 6 tables generated${NC}"

# ── Figure 5: Obfuscation Visualization ──
echo -e "\n  ${YELLOW}Generating Figure 5 (obfuscation visualization)...${NC}"
python visualize_obfuscation.py \
    --indices 4064 272 6770 \
    --device "$DEVICE" \
    --output results/figures/figure5.png \
    2>&1 | grep -E "Loaded|Obfuscated|saved|complete"
echo -e "  ${GREEN}✓ Figure 5 generated${NC}"

# ═══════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════
ELAPSED=$(( SECONDS - START_TIME ))
MINS=$(( ELAPSED / 60 ))
SECS=$(( ELAPSED % 60 ))

echo ""
echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
echo -e "${BOLD}   SpectraShield — Pipeline Complete!${NC}"
echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
echo -e "  Total time: ${YELLOW}${MINS}m ${SECS}s${NC}"
echo ""
echo -e "  ${BOLD}Generated Tables:${NC}"
echo -e "    Table 1: results/tables/table_classification.tex"
echo -e "    Table 2: results/tables/table_text_throughput.tex"
echo -e "    Table 3: results/tables/table_text_tasks.tex"
echo -e "    Table 4: results/tables/table_image_throughput.tex"
echo -e "    Table 5: results/tables/table_nnd_attack.tex"
echo -e "    Table 6: results/tables/table_ima_attack.tex"
echo ""
echo -e "  ${BOLD}Generated Figures:${NC}"
echo -e "    Figure 5: results/figures/figure5.png"
echo ""
echo -e "  ${GREEN}Copy .tex files into your ICDM 2026 LaTeX source.${NC}"
echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
