from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "06_论文写作" / "Submission_Figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, fc, ec, fs=8.6, fw="normal", lw=1.35, text_color="#0F172A"):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs, fontweight=fw,
        color=text_color, zorder=4, linespacing=1.26,
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#2D3748", ls="-", lw=1.6):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=13),
        zorder=5,
    )


def main() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Microsoft YaHei"]

    fig, ax = plt.subplots(figsize=(16.2, 9.2), dpi=300)
    ax.set_xlim(0, 16.2)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    # Header
    ax.text(
        8.1, 8.82,
        "RI-SpecAD: Stationarity-Gated Excess-Noise Spectral-Phase Anomaly Detection",
        fontsize=15.0, fontweight="bold", ha="center", va="center", color="#0F172A",
    )
    ax.text(
        8.1, 8.42,
        "LOOO-Pruned 8-d D4-Equivariant Optical Branch + Train-Only ANOVA Self-Scaling + Edge Memory Bank",
        fontsize=10.0, style="italic", ha="center", va="center", color="#475569",
    )

    # ---------------- Stage 1: Input & Hygiene ----------------
    s1 = patches.FancyBboxPatch((0.20, 0.55), 2.45, 7.45, boxstyle="round,pad=0.06,rounding_size=0.18",
                                lw=1.5, ec="#2B5C8F", fc="#F8FAFC", ls="--", zorder=1)
    ax.add_patch(s1)
    ax.text(1.425, 7.70, "1. Input & Hygiene", fontsize=10.8, fontweight="bold", ha="center", color="#2B5C8F")

    draw_box(ax, 0.38, 5.60, 2.09, 1.72,
             "Industrial Surface\nRGB Image\n(256 × 256 × 3)\n\nMVTec-15 / BTAD-3\nClean + 4 Optical Stress",
             "#EFF6FF", "#2563EB", fs=8.6, fw="bold")
    draw_box(ax, 0.38, 2.85, 2.09, 2.20,
             "Strict Isolation Rules\n\n• Zero cross-image\n  test batch statistics\n• σ_base & S_sp fixed\n  from normal train only\n• Identical α_c in bank\n  & inference (no drift)",
             "#F1F5F9", "#475569", fs=8.1)
    draw_box(ax, 0.38, 0.80, 2.09, 1.55,
             "Full-Pipeline Audit\nDiff. Leakage Probe:\n0.000000e+00\nTrain-Test MD5:\n0 Overlap",
             "#ECFDF5", "#059669", fs=8.2, fw="bold")

    # Fork arrows into Dual Branches
    ax.plot([2.47, 2.85], [6.46, 6.46], color="#2D3748", lw=1.6, zorder=5)
    ax.plot([2.85, 2.85], [2.65, 6.50], color="#2D3748", lw=1.6, zorder=5)
    draw_arrow(ax, 2.85, 6.50, 3.15, 6.50, color="#1D4ED8")
    draw_arrow(ax, 2.85, 2.65, 3.15, 2.65, color="#0F766E")

    # ---------------- Stage 2: Parallel Dual Branches ----------------
    s2a = patches.FancyBboxPatch((3.15, 5.30), 5.95, 2.70, boxstyle="round,pad=0.06,rounding_size=0.18",
                                 lw=1.5, ec="#1D4ED8", fc="#F0F7FF", ls="--", zorder=1)
    ax.add_patch(s2a)
    ax.text(3.35, 7.70, "2A. Frozen Spatial Branch (ImageNet-1K)", fontsize=10.5, fontweight="bold", color="#1E40AF")

    draw_box(ax, 3.38, 5.56, 2.60, 1.76,
             "Edge Backbone (Frozen)\n• ResNet18 (2.78M params)\n• MobileNetV3-S (0.93M)\nExtract layer2 (32×32)\n& layer3 (16×16 → 32×32)",
             "#DBEAFE", "#1E40AF", fs=8.4)
    draw_arrow(ax, 5.98, 6.44, 6.35, 6.44, color="#1D4ED8")
    draw_box(ax, 6.35, 5.56, 2.52, 1.76,
             "Local 3×3 Avg-Pool\n& Channel L2-Norm\n\nf_sp ∈ R^(C_sp×32×32)\n(384-d R18 / 72-d MNv3)",
             "#BFDBFE", "#1E3A8A", fs=8.4, fw="bold")

    # Bottom: 8-d Minimal D4-Equivariant Optical Branch
    s2b = patches.FancyBboxPatch((3.15, 0.55), 5.95, 4.45, boxstyle="round,pad=0.06,rounding_size=0.18",
                                 lw=1.5, ec="#0F766E", fc="#F0FDFA", ls="--", zorder=1)
    ax.add_patch(s2b)
    ax.text(3.35, 4.70, "2B. LOOO-Pruned Optical Branch (0 Params)", fontsize=9.8, fontweight="bold", color="#0F766E")

    draw_box(ax, 3.38, 3.00, 2.10, 1.42,
             "Log-Homomorphic R(x,y)\nlog(Y+ε) − G₂₁*log\nSuppresses smooth\nillumination ramps",
             "#CCFBF1", "#0F766E", fs=8.0)
    draw_arrow(ax, 5.48, 3.71, 5.82, 3.71, color="#0F766E")
    draw_arrow(ax, 4.43, 3.00, 4.43, 2.48, color="#0F766E")

    draw_box(ax, 5.82, 3.00, 3.05, 1.42,
             "D4-Invariant Noise Baseline\n• Immerkaer MAD σ_img on R\n• Train normal quantile σ_base\n• Excess σ²_exc = (σ²_img−σ²_base)₊",
             "#CCFBF1", "#0F766E", fs=7.9)
    draw_arrow(ax, 7.35, 3.00, 7.35, 2.48, color="#0F766E")

    draw_box(ax, 3.38, 0.80, 3.05, 1.68,
             "3-Band Annular FFT + EN-PHOT\n• Circular rings: r = 0.09, 0.18, high\n• Excess-noise regularized phase:\n  F⁻¹{ (F / √(|F|²+γσ²_exc)) · W_hi }, γ=4\n(ST & Lap pruned via LOOO ablation)",
             "#99F6E4", "#115E59", fs=7.8)
    draw_arrow(ax, 6.43, 1.64, 6.72, 1.64, color="#0F766E")

    draw_box(ax, 6.72, 0.80, 2.15, 1.68,
             "4-Ch MAD Norm &\n8×8 Mean+Max Pool\nf_opt ∈ R^(8×32×32)\nD4 Err: 7.34×10⁻⁵\n(cos = 1.000000)",
             "#99F6E4", "#0D9488", fs=8.0, fw="bold")

    # Orthogonal routing into Stage 3
    draw_arrow(ax, 8.87, 6.44, 9.72, 6.44, color="#1E40AF")
    ax.plot([8.87, 9.32], [1.64, 1.64], color="#0F766E", lw=1.6, zorder=5)
    ax.plot([9.32, 9.32], [1.64, 6.02], color="#0F766E", lw=1.6, zorder=5)
    draw_arrow(ax, 9.32, 6.02, 9.72, 6.02, color="#0F766E")

    # ---------------- Stage 3: ANOVA Self-Scaling & Bank ----------------
    s3 = patches.FancyBboxPatch((9.52, 2.75), 3.05, 5.25, boxstyle="round,pad=0.06,rounding_size=0.18",
                                lw=1.5, ec="#B45309", fc="#FFFBEB", ls="--", zorder=1)
    ax.add_patch(s3)
    ax.text(11.045, 7.70, "3. Stationarity Gate & Bank", fontsize=10.3, fontweight="bold", ha="center", color="#B45309")

    draw_box(ax, 9.72, 5.45, 2.65, 1.92,
             "Train-Only ANOVA Scaling\nS_sp = 1 − Var_pos(E[f])/Var_tot(f)\nα_c = 0.60 · S²_sp ∈ [0, 0.60]\nSpherical L2 Concat:\nf = Norm([f_sp, √α_c · f_opt])\n(392-d R18 / 80-d MNv3)",
             "#FEF3C7", "#D97706", fs=7.9, fw="bold")
    draw_arrow(ax, 11.045, 5.45, 11.045, 4.95, color="#B45309")

    draw_box(ax, 9.72, 2.95, 2.65, 2.00,
             "Train-Only Memory Bank\n• Clean train patches only\n• Same α_c in bank & test\n• Optional Train RotAug\n• Greedy k-Center Coreset\n  (2,048 prototypes)\n• 3.06 MB R18 / 0.63 MB MNv3",
             "#FDE68A", "#92400E", fs=7.9)

    # ---------------- Stage 4: Edge Scoring & Outputs ----------------
    s4 = patches.FancyBboxPatch((12.90, 2.75), 3.10, 5.25, boxstyle="round,pad=0.06,rounding_size=0.18",
                                lw=1.5, ec="#7C2D12", fc="#FFF7ED", ls="--", zorder=1)
    ax.add_patch(s4)
    ax.text(14.45, 7.70, "4. Edge Inference", fontsize=10.3, fontweight="bold", ha="center", color="#7C2D12")

    draw_arrow(ax, 12.37, 6.40, 13.15, 6.40, color="#B45309")
    draw_arrow(ax, 12.37, 3.95, 13.15, 5.55, color="#92400E")

    draw_box(ax, 13.15, 5.20, 2.60, 2.15,
             "1-NN Patch Distance\n& Gaussian Smooth\n(k=15, σ=4.0)\n→ Anomaly Map A(y)\n→ Image Score max(A)",
             "#FFEDD5", "#C2410C", fs=8.3, fw="bold")
    draw_arrow(ax, 14.45, 5.20, 14.45, 4.65, color="#C2410C")

    draw_box(ax, 13.15, 2.95, 2.60, 1.70,
             "Idle Edge Throughput\n• R18: 19.2 FPS CPU-8T\n• MNv3: 29.8 FPS CPU-8T\n• Single-Core MNv3: 17.1 FPS\n• 3.4–9.6× vs WRN50",
             "#FEE2E2", "#991B1B", fs=7.9, fw="bold")

    # Summary Badge Box bottom-right
    draw_box(ax, 9.52, 0.55, 6.48, 1.95,
             "Verified Results Across 18 Industrial Categories (MVTec-15 + BTAD-3)\n"
             "• Clean Textures-5: +3.13% P-AP (R18) & +2.12% (MNv3) | Overall-18 MNv3 P-AP p = 0.043\n"
             "• Optical Stress: Glare 82.93% (+4.54% vs ST+Lap, p=0.0016), Defocus P-AP p=0.039\n"
             "• Rot90 + RotAug: 94.00% I-AUROC (+14.41% vs Base, p=0.0013) | Y-Scramble p=0.0050",
             "#F8FAFC", "#334155", fs=7.3, fw="normal", lw=1.3)

    out_path = OUT_DIR / "Scheme1_RISpecAD_Architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
