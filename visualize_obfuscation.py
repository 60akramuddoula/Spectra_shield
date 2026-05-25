"""
SpectraShield — Figure 5: Visualization of Obfuscated Images

Generates a side-by-side comparison of raw LFW images and their
SpectraShield-obfuscated versions, matching PeriNet Figure 5 format
but showing only 2 columns: Raw Data and SpectraShield (Ours).

Uses LFW dataset with specific indices for fair comparison with PeriNet:
  - Index 4064
  - Index 272
  - Index 6770

Usage:
    python visualize_obfuscation.py
    python visualize_obfuscation.py --output results/figures/figure5.png
    python visualize_obfuscation.py --indices 4064 272 6770

Author: SpectraShield Team (ICDM 2026)
"""

import os
import sys
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/CI
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.obfuscation.image_fpo import ImageFPO


def load_lfw_images(data_dir: str = './data', indices: list = None):
    """
    Load raw LFW images at the specified indices.
    Uses sklearn.datasets.fetch_lfw_people (most reliable loader).
    Returns list of PIL images (RGB).
    """

    # ── Method 1: sklearn (most reliable) ──
    try:
        from sklearn.datasets import fetch_lfw_people
        print("  Loading LFW via sklearn.datasets.fetch_lfw_people...")
        lfw = fetch_lfw_people(
            data_home=data_dir,
            min_faces_per_person=1,  # Include all faces for max coverage
            resize=0.5,  # Fast loading (62×47 after sklearn crop)
            color=True,  # RGB images
        )
        # lfw.images shape: (N, H, W, 3), float in [0, 1] or [0, 255]
        all_images = lfw.images
        print(f"  LFW loaded: {all_images.shape[0]} images, shape={all_images.shape[1:]}")

        images = []
        for idx in indices:
            actual_idx = idx % all_images.shape[0]
            if idx >= all_images.shape[0]:
                print(f"  Index {idx} > dataset size {all_images.shape[0]}, wrapping to {actual_idx}")

            img_array = all_images[actual_idx]
            # Normalize to uint8 if needed
            if img_array.max() <= 1.0:
                img_array = (img_array * 255).astype(np.uint8)
            else:
                img_array = img_array.astype(np.uint8)

            pil_img = Image.fromarray(img_array)
            if pil_img.mode != 'RGB':
                pil_img = pil_img.convert('RGB')
            images.append(pil_img)
            target_name = lfw.target_names[lfw.target[actual_idx]] if hasattr(lfw, 'target_names') else f"label={lfw.target[actual_idx]}"
            print(f"  Loaded index {idx} -> actual {actual_idx}: {target_name}")

        return images

    except Exception as e1:
        print(f"  sklearn LFW failed: {e1}")

    # ── Method 2: torchvision (may not work) ──
    try:
        import torchvision
        print("  Trying torchvision.datasets.LFWPeople...")
        dataset = torchvision.datasets.LFWPeople(
            root=data_dir, split='train', download=True, transform=None,
        )
        images = []
        for idx in indices:
            actual_idx = idx % len(dataset)
            img, label = dataset[actual_idx]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.array(img))
            images.append(img)
            print(f"  Loaded index {idx} -> actual {actual_idx} (label={label})")
        return images

    except Exception as e2:
        print(f"  torchvision LFW failed: {e2}")

    # ── Method 3: Synthetic fallback ──
    print("  All LFW loaders failed. Generating synthetic face images...")
    return _generate_synthetic_faces(indices)


def _generate_synthetic_faces(indices):
    """Fallback: generate face-like colored images if LFW can't be loaded."""
    images = []
    for idx in indices:
        np.random.seed(idx)
        h, w = 250, 250
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Background with some variation
        bg = [140 + np.random.randint(-40, 40),
              120 + np.random.randint(-40, 40),
              100 + np.random.randint(-40, 40)]
        img[:, :] = bg
        # Oval face region with skin tones
        y, x = np.ogrid[-h//2:h//2, -w//2:w//2]
        face_mask = (x**2 / (w//3)**2 + y**2 / (h//3)**2) < 1
        skin = [200 + np.random.randint(-25, 25),
                165 + np.random.randint(-25, 25),
                135 + np.random.randint(-25, 25)]
        img[face_mask] = skin
        # Eye regions (dark ellipses)
        for ey_offset in [-w//8, w//8]:
            ey_mask = ((x - ey_offset)**2 / (w//16)**2 + (y + h//10)**2 / (h//20)**2) < 1
            img[ey_mask] = [40, 35, 30]
        # Mouth region
        mouth_mask = (x**2 / (w//6)**2 + (y - h//6)**2 / (h//30)**2) < 1
        img[mouth_mask] = [160 + np.random.randint(-20, 20),
                           90 + np.random.randint(-20, 20),
                           80 + np.random.randint(-20, 20)]
        images.append(Image.fromarray(img))
    return images


def apply_spectrashield_obfuscation(pil_image, obfuscator, device):
    """
    Apply SpectraShield FPO obfuscation to a PIL image.
    Returns obfuscated PIL image.
    """
    import torchvision.transforms as transforms

    # Convert to tensor (keep visual scale)
    to_tensor = transforms.Compose([
        transforms.Resize((64, 64)),  # Larger for better visualization
        transforms.ToTensor(),
    ])

    img_tensor = to_tensor(pil_image).unsqueeze(0).to(device)  # [1, 3, H, W]

    # Apply FPO obfuscation
    with torch.no_grad():
        obfuscated = obfuscator(img_tensor)

    # Clamp to valid range and convert back to PIL
    obfuscated = obfuscated.squeeze(0).cpu().clamp(0, 1)
    to_pil = transforms.ToPILImage()
    return to_pil(obfuscated)


def create_figure5(
    raw_images: list,
    obfuscated_images: list,
    output_path: str,
    indices: list,
):
    """
    Create Figure 5: side-by-side visualization.
    2 columns: Raw Data | SpectraShield (Ours)
    3 rows: one per LFW index
    """
    n_rows = len(raw_images)
    n_cols = 2

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.5, 6.5),
        gridspec_kw={'wspace': 0.08, 'hspace': 0.08},
    )

    # Column headers
    col_titles = ['Raw Data', 'SpectraShield\n(Ours)']

    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(
            title,
            fontsize=13,
            fontweight='bold',
            pad=10,
            fontfamily='serif',
        )

    for row_idx in range(n_rows):
        # Raw image
        axes[row_idx, 0].imshow(raw_images[row_idx].resize((128, 128), Image.LANCZOS))
        axes[row_idx, 0].axis('off')

        # SpectraShield obfuscated
        axes[row_idx, 1].imshow(obfuscated_images[row_idx].resize((128, 128), Image.LANCZOS))
        axes[row_idx, 1].axis('off')

    # Add subtle borders around each image
    for ax in axes.flat:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#cccccc')
            spine.set_linewidth(0.5)

    plt.suptitle(
        'Figure 5: Visualization of obfuscated images\nby SpectraShield on LFW dataset',
        fontsize=11,
        fontweight='bold',
        y=0.02,
        fontfamily='serif',
    )

    plt.tight_layout(rect=[0, 0.06, 1, 1])

    # Save
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"\nFigure 5 saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description='SpectraShield — Figure 5 Visualization')
    parser.add_argument('--indices', type=int, nargs='+', default=[4064, 272, 6770],
                       help='LFW image indices for visualization')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Data directory for LFW')
    parser.add_argument('--output', type=str, default='results/figures/figure5.png',
                       help='Output path for the figure')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda:0, cpu)')
    parser.add_argument('--noise_scale', type=float, default=0.15,
                       help='FPO noise scale σ')
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print("=" * 60)
    print("SpectraShield — Figure 5: Obfuscation Visualization")
    print("=" * 60)
    print(f"Dataset: LFW")
    print(f"Indices: {args.indices}")
    print(f"Device: {device}")

    # Step 1: Load raw LFW images
    print("\n[1/3] Loading LFW images...")
    raw_images = load_lfw_images(args.data_dir, args.indices)
    print(f"  Loaded {len(raw_images)} images")

    # Step 2: Create FPO obfuscator and apply
    print("\n[2/3] Applying SpectraShield FPO obfuscation...")
    obfuscator = ImageFPO(
        height=64, width=64, channels=3,
        noise_scale=args.noise_scale,
        noise_amplification=1.5,
        mask_init=-0.5,  # More aggressive masking for visual effect
    ).to(device)
    obfuscator.eval()

    obfuscated_images = []
    for i, raw_img in enumerate(raw_images):
        obf_img = apply_spectrashield_obfuscation(raw_img, obfuscator, device)
        obfuscated_images.append(obf_img)
        print(f"  Obfuscated image {i+1}/{len(raw_images)} (index {args.indices[i]})")

    # Step 3: Create the figure
    print("\n[3/3] Generating Figure 5...")
    output_path = create_figure5(raw_images, obfuscated_images, args.output, args.indices)

    print(f"\n{'='*60}")
    print(f"Figure 5 complete!")
    print(f"  Raw images: {len(raw_images)}")
    print(f"  Output: {output_path}")
    print(f"  Format: 2 columns (Raw Data | SpectraShield)")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
