"""Generate all publication-grade RI-SpecAD v4 figures and Elsevier OLE Graphical Abstract (300 DPI + PDF).

Restrained, grayscale-legible academic palette inspired by Optics and Lasers in Engineering:
- Deep steel blue (#2B4C7E) for proposed RI-SpecAD v4
- Muted slate-blue (#5B7FA6) with hatching/markers for secondary v4 variants
- Muted terracotta (#A64438) strictly reserved for primary trained SOTA / refuted counter-examples
- Muted warm taupe (#8C7A6B) for secondary SOTA contrast
- Neutral grays (#1F2937, #64748B, #CBD5E1, #F5F7FA)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
RES_DIR = ROOT / "05_实验结果"
CACHE_DIR = ROOT / "02_清洗后缓存"
OUT_DIR = ROOT / "06_论文写作" / "Submission_Figures_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linewidth": 0.55,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.6,
})

# Restrained grayscale-legible academic palette
C_PRIMARY = "#2B4C7E"    # Deep Steel Blue (proposed RI-SpecAD v4 R18)
C_SECONDARY = "#5B7FA6"  # Muted Slate-Blue (v4 MNv3 / secondary variant)
C_ACCENT = "#A64438"     # Muted Terracotta (SimpleNet / refuted counter-example / v1 error)
C_WARM = "#8C7A6B"       # Muted Warm Taupe (EfficientAD-S / secondary baseline)
C_CHARCOAL = "#1F2937"   # Primary dark text & frames
C_SLATE = "#64748B"      # Spatial-only / reference neutral
C_GRAY = "#CBD5E1"       # Raw uncalibrated / light neutral bar
C_LIGHT_BG = "#F5F7FA"   # Subtle cool-gray fill for diagrams


def _load(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, stem: str, dpi: int = 300, save_pdf: bool = True) -> None:
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(png_path, dpi=dpi, facecolor="white")
    if save_pdf:
        fig.savefig(OUT_DIR / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path.name}", flush=True)


def _draw_box(
    ax, x, y, w, h, title, subtitle="",
    fc="#FFFFFF", ec=C_CHARCOAL, lw=1.0,
    title_fs=8.2, sub_fs=6.7, title_c=C_CHARCOAL, sub_c="#475569", radius=0.015,
    title_y=0.65, sub_y=0.30, sub_ls=1.22,
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transData, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=sub_c, zorder=4, linespacing=sub_ls)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4)


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.1, style="-|>", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=10, linewidth=lw, color=color,
        linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=2,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Graphical Abstract (EXACTLY 2656 x 1062 px @ 300 dpi -> 8.853 x 3.54 in)
# ---------------------------------------------------------------------------
def draw_graphical_abstract(b4: dict, rob4: dict, lat4: dict, mod3: dict, padim3: dict) -> None:
    fig = plt.figure(figsize=(2656 / 300.0, 1062 / 300.0), dpi=300)
    fig.text(
        0.5, 0.945,
        "RI-SpecAD v4: Zero-Constant Hypersphere Equipartition & Physics-Gated Spectral-Phase AD",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_CHARCOAL,
    )
    fig.text(
        0.5, 0.892,
        "Training-free  |  24 Industrial Categories (9,240 Images)  |  Exact D₄ Equivariance (7.34×10⁻⁵)  |  Zero Test Leakage (0.00)",
        ha="center", va="center", fontsize=7.5, color="#475569",
    )

    # Panel 1: Restrained monochrome/steel-blue pipeline schematic
    ax1 = fig.add_axes([0.015, 0.08, 0.365, 0.76])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    bg1 = FancyBboxPatch(
        (0.008, 0.02), 0.984, 0.96, boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=C_LIGHT_BG, edgecolor=C_GRAY, lw=0.9,
    )
    ax1.add_patch(bg1)
    ax1.text(0.5, 0.92, "1. Physics-Gated Dual-Branch Pipeline", ha="center", va="center",
             fontsize=8.5, fontweight="bold", color=C_CHARCOAL)

    _draw_box(ax1, 0.03, 0.40, 0.175, 0.25, "256×256\nRGB", "Single Image", fc="#FFFFFF", ec=C_CHARCOAL, lw=0.9, title_fs=7.1, sub_fs=6.0)
    _draw_box(ax1, 0.24, 0.40, 0.195, 0.25, "P1_Guided\nGate", "Immerkær\n100% Noise", fc="#FFFFFF", ec=C_PRIMARY, lw=1.3, title_fs=6.9, sub_fs=5.9, title_c=C_PRIMARY)
    _draw_box(ax1, 0.48, 0.61, 0.25, 0.22, "Frozen Edge\nBackbone", "R18 / MNv3\n(No Training)", fc="#E8EDF3", ec=C_SLATE, lw=0.9, title_fs=6.7, sub_fs=5.8)
    _draw_box(ax1, 0.48, 0.19, 0.25, 0.24, "8-d Optical\nKernel", "Log-Homo + FFT\n+ EN-PHOT", fc="#FFFFFF", ec=C_PRIMARY, lw=1.3, title_fs=6.7, sub_fs=5.7, title_c=C_PRIMARY)
    _draw_box(ax1, 0.77, 0.375, 0.205, 0.30, "Theory_T1\n+ Mech C", r"$\alpha^*\!=\!\rho^2/(2\!-\!\rho^2)$" + "\n" + r"$\max\!-\!Q_{25}(D)$",
              fc=C_PRIMARY, ec=C_PRIMARY, lw=1.1, title_fs=6.4, sub_fs=5.9, title_c="#FFFFFF", sub_c="#E2E8F0", title_y=0.69, sub_y=0.31, sub_ls=1.32)
    ax1.text(0.5, 0.095, "0 Extra Weights (+0.0 MB)  •  1.13–2.02 s Build", ha="center", va="center",
             fontsize=6.4, color=C_PRIMARY, fontweight="bold")
    _arrow(ax1, 0.209, 0.525, 0.236, 0.525, C_CHARCOAL, 1.0)
    _arrow(ax1, 0.439, 0.58, 0.476, 0.72, C_SLATE, 1.0)
    _arrow(ax1, 0.439, 0.47, 0.476, 0.31, C_PRIMARY, 1.0)
    _arrow(ax1, 0.734, 0.72, 0.766, 0.56, C_PRIMARY, 1.0)
    _arrow(ax1, 0.734, 0.31, 0.766, 0.49, C_PRIMARY, 1.0)

    # Panel 2: CPU-8T Pareto frontier
    ax2 = fig.add_axes([0.432, 0.19, 0.245, 0.58])
    pts = [
        ("v4 MNv3\n(4.3 MB)", lat4["models"]["RI_SpecAD_v4_MobileNetV3"]["cpu_8t"]["clean_full_map"]["fps_median"],
         b4["macro_summary"]["Overall_24"]["RI_SpecAD_v4_MobileNetV3"]["aupro_30"], 4.29, C_SECONDARY, "s", (-6, 12)),
        ("v4 R18\n(13.7 MB)", lat4["models"]["RI_SpecAD_v4_ResNet18"]["cpu_8t"]["clean_full_map"]["fps_median"],
         b4["macro_summary"]["Overall_24"]["RI_SpecAD_v4_ResNet18"]["aupro_30"], 13.72, C_PRIMARY, "o", (-32, 11)),
        ("PaDiM\n(50 MB)", padim3["padim_resnet18_benchmark"]["latency"]["cpu_8t_fps"],
         mod3["dimension1_clean_overall24"]["Overall_24"]["PaDiM_ResNet18"]["aupro_30"], 50.12, C_SLATE, "^", (-34, -10)),
        ("SimpleNet\n(278 MB)", mod3["dimension4_efficiency_and_footprint"]["SimpleNet_WRN50"]["latency"]["cpu_8t_fps"],
         mod3["dimension1_clean_overall24"]["Overall_24"]["SimpleNet_WRN50"]["aupro_30"], 278.16, C_ACCENT, "D", (24, -27)),
        ("EffAD-S\n(31 MB)", mod3["dimension4_efficiency_and_footprint"]["EfficientAD_S"]["latency"]["cpu_8t_fps"],
         mod3["dimension1_clean_overall24"]["Overall_24"]["EfficientAD_S"]["aupro_30"], 30.75, C_WARM, "o", (22, 8)),
    ]
    for label, fps, pro, mb, col, mk, off in pts:
        ax2.scatter(fps, pro, s=45 + np.sqrt(mb) * 14, color=col, marker=mk, alpha=0.9, edgecolors="#1F2937", lw=0.7, zorder=4)
        ax2.annotate(label, (fps, pro), xytext=off, textcoords="offset points", fontsize=6.0,
                     color=C_CHARCOAL if col != C_PRIMARY else C_PRIMARY, fontweight="bold", ha="center")
    ax2.set_xscale("log")
    ax2.set_xlim(3.2, 80)
    ax2.set_ylim(78.5, 92.2)
    ax2.set_xticks([5, 10, 20, 50])
    ax2.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.minorticks_off()
    ax2.set_xlabel("CPU-8T Throughput (FPS, log)", fontsize=7.6, fontweight="bold", color=C_CHARCOAL)
    ax2.set_ylabel("Overall-24 AUPRO@30% (%)", fontsize=7.6, fontweight="bold", color=C_CHARCOAL)
    ax2.set_title("2. Edge CPU Pareto Frontier", fontsize=8.5, color=C_CHARCOAL, pad=10)
    ax2.grid(True, alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: Fixed-threshold FPR rescue
    ax3 = fig.add_axes([0.735, 0.19, 0.245, 0.58])
    rob18 = rob4["robustness_macro_18"]["Overall_18"]
    conds = [("Defocus\nBlur", "defocus_blur"), ("Sensor\nNoise", "sensor_noise"), ("OOD Gauss\n(σ=0.06)", "ood_gauss_006")]
    x = np.arange(len(conds))
    w = 0.34
    fpr_sm = [rob18[ck]["RI_SpecAD_v4_ResNet18"]["fpr_sm_pct"] for _, ck in conds]
    fpr_cal = [rob18[ck]["RI_SpecAD_v4_ResNet18"]["fpr_cal_pct"] for _, ck in conds]
    b1 = ax3.bar(x - w / 2, fpr_sm, w, label="Raw Peak (score_sm)", color=C_GRAY, edgecolor=C_CHARCOAL, lw=0.7)
    b2 = ax3.bar(x + w / 2, fpr_cal, w, label="Mech C (raw32_sub_p25)", color=C_PRIMARY, edgecolor=C_CHARCOAL, lw=0.7)
    for bar, val in zip(b1, fpr_sm):
        ax3.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.1, color="#334155", fontweight="bold")
    for bar, val in zip(b2, fpr_cal):
        ax3.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.1, color=C_PRIMARY, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([c[0] for c in conds], fontsize=7.2)
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("False Positive Rate (%)", fontsize=7.6, fontweight="bold", color=C_CHARCOAL)
    ax3.set_title("3. Fixed-Threshold ($T_c$) FPR Rescue", fontsize=8.5, color=C_CHARCOAL, pad=10)
    ax3.legend(loc="upper left", fontsize=6.1, frameon=False)
    ax3.grid(axis="y", alpha=0.45)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    png_path = OUT_DIR / "Graphical_Abstract.png"
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path.name} (2656x1062)", flush=True)


# ---------------------------------------------------------------------------
# Fig 1: Restrained Monochrome + Steel-Blue Architecture Schematic
# ---------------------------------------------------------------------------
def draw_fig1_architecture() -> None:
    fig = plt.figure(figsize=(10.5, 4.75), dpi=300)
    ax = fig.add_axes([0.008, 0.02, 0.984, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.955, "RI-SpecAD v4: Training-Free Physics-Gated Dual-Branch Architecture",
            ha="center", va="center", fontsize=11.4, fontweight="bold", color=C_CHARCOAL)

    # Subtle monochrome dashed containers
    grp_opt = FancyBboxPatch(
        (0.295, 0.065), 0.264, 0.38, boxstyle="round,pad=0.007,rounding_size=0.02",
        facecolor=C_LIGHT_BG, edgecolor=C_PRIMARY, lw=0.95, ls="--", zorder=1,
    )
    ax.add_patch(grp_opt)
    ax.text(0.427, 0.092, r"Zero-Parameter $D_4$-Equivariant Optical Branch (8-d)", ha="center", va="center",
            fontsize=6.3, color=C_PRIMARY, fontweight="bold")

    grp_tr = FancyBboxPatch(
        (0.578, 0.65), 0.252, 0.265, boxstyle="round,pad=0.007,rounding_size=0.02",
        facecolor=C_LIGHT_BG, edgecolor=C_SLATE, lw=0.9, ls="--", zorder=1,
    )
    ax.add_patch(grp_tr)
    ax.text(0.704, 0.892, "Train-Only Calibration (0 Labels)", ha="center", va="center",
            fontsize=7.4, color=C_CHARCOAL, fontweight="bold")

    # Nodes: white/cool-gray with thin dark or steel-blue borders & crisp mathtext formulas
    _draw_box(ax, 0.015, 0.415, 0.10, 0.22, "Input\n256×256", "RGB [0,1]\nZero Crop",
              fc="#FFFFFF", ec=C_CHARCOAL, lw=1.0, title_fs=8.5, sub_fs=7.3, title_y=0.68, sub_y=0.28)
    _draw_box(ax, 0.138, 0.38, 0.138, 0.29, "Module P1\nGuided Purify",
              r"$\sigma_{\mathrm{pix}} > 1.25\hat{\sigma}_{\mathrm{base}}$" + "\nClean: 0-copy bypass\n5×5 reflect GF",
              fc="#FFFFFF", ec=C_PRIMARY, lw=1.4, title_fs=8.4, sub_fs=7.1, title_c=C_PRIMARY, title_y=0.73, sub_y=0.33, sub_ls=1.30)

    _draw_box(ax, 0.306, 0.555, 0.242, 0.24, "Frozen Edge Backbone",
              "ResNet-18 (384-d) / MNv3-S (72-d)\nlayer2 + layer3, " + r"$L_2$" + "-normalized\n" + r"32×32 spatial grid ($\hat{f}_{\mathrm{sp}}$)",
              fc="#E8EDF3", ec=C_CHARCOAL, lw=1.0, title_fs=8.6, sub_fs=7.2, title_y=0.75, sub_y=0.36, sub_ls=1.30)

    _draw_box(ax, 0.306, 0.255, 0.112, 0.165, "Log-Homo\nReflectance",
              r"$\log(L_p\!+\!\epsilon)-$" + "\n" + r"$G_{21}*\log(L_p\!+\!\epsilon)$",
              fc="#FFFFFF", ec=C_PRIMARY, lw=1.0, title_fs=7.6, sub_fs=6.9, title_c=C_PRIMARY, title_y=0.72, sub_y=0.30, sub_ls=1.22)
    _draw_box(ax, 0.436, 0.255, 0.112, 0.165, "3-Band FFT\n+ EN-PHOT",
              r"$r = 0.09, 0.18, \mathrm{hi}$" + "\n" + r"$\gamma = 4.0,\ \sigma_{\mathrm{ex}}^2$",
              fc="#FFFFFF", ec=C_PRIMARY, lw=1.0, title_fs=7.6, sub_fs=7.1, title_c=C_PRIMARY, title_y=0.72, sub_y=0.30, sub_ls=1.25)
    _draw_box(ax, 0.306, 0.125, 0.242, 0.098,
              r"MAD Norm & 8×8 Pool $\rightarrow\ \hat{f}_{\mathrm{opt}}$ (8-d)", "",
              fc="#FFFFFF", ec=C_SLATE, lw=0.9, title_fs=7.4, title_c=C_CHARCOAL)

    _draw_box(ax, 0.590, 0.675, 0.228, 0.188, "Theory_T1 Gate",
              r"$\rho_c = S_{\mathrm{sp}}\cdot H_{\mathrm{intra}}$" + "\n" + r"$\alpha_c^* = \rho_c^2 / (2 - \rho_c^2)$" + "\nNo empirical constant",
              fc="#FFFFFF", ec=C_PRIMARY, lw=1.4, title_fs=8.5, sub_fs=7.4, title_c=C_PRIMARY, title_y=0.78, sub_y=0.38, sub_ls=1.32)

    _draw_box(ax, 0.590, 0.355, 0.148, 0.245, "Spherical\nFusion",
              r"$\tilde{z}=L_2([\hat{f}_{\mathrm{sp}},\sqrt{\alpha_c^*}\hat{f}_{\mathrm{opt}}])$" + "\nSingle Unit Sphere\n(392-d / 80-d)",
              fc="#E8EDF3", ec=C_PRIMARY, lw=1.2, title_fs=8.3, sub_fs=7.0, title_c=C_PRIMARY, title_y=0.73, sub_y=0.32, sub_ls=1.32)
    _draw_box(ax, 0.760, 0.355, 0.098, 0.245, "Coreset\nBank",
              "Greedy k-center\n2,048 patches\n0.63 / 3.06 MB",
              fc="#FFFFFF", ec=C_CHARCOAL, lw=1.0, title_fs=8.1, sub_fs=6.9, title_y=0.73, sub_y=0.32, sub_ls=1.30)

    _draw_box(ax, 0.878, 0.535, 0.11, 0.22, "score_sm\n+ 256² Map",
              "Ranking & Pixel\nLocalization\n(12.2 ms GPU)",
              fc="#FFFFFF", ec=C_CHARCOAL, lw=1.0, title_fs=8.0, sub_fs=6.9, title_y=0.73, sub_y=0.32, sub_ls=1.30)
    _draw_box(ax, 0.878, 0.22, 0.11, 0.22, "Mech C\nscore_cal",
              r"$\max(D_{32})-$" + "\n" + r"$Q_{25}(D_{32})$" + "\nFixed-$T_c$ Cal.",
              fc=C_PRIMARY, ec=C_PRIMARY, lw=1.2, title_fs=8.0, sub_fs=7.1, title_c="#FFFFFF", sub_c="#E2E8F0", title_y=0.73, sub_y=0.32, sub_ls=1.26)

    _arrow(ax, 0.119, 0.525, 0.134, 0.525, C_CHARCOAL, 1.2)
    _arrow(ax, 0.280, 0.58, 0.302, 0.675, C_CHARCOAL, 1.2)
    _arrow(ax, 0.280, 0.465, 0.302, 0.335, C_PRIMARY, 1.2)
    _arrow(ax, 0.422, 0.337, 0.432, 0.337, C_PRIMARY, 1.0)
    _arrow(ax, 0.492, 0.251, 0.492, 0.227, C_PRIMARY, 1.0)
    _arrow(ax, 0.552, 0.665, 0.586, 0.515, C_CHARCOAL, 1.2)
    _arrow(ax, 0.552, 0.695, 0.586, 0.76, C_SLATE, 1.0, ls="--")
    _arrow(ax, 0.552, 0.174, 0.586, 0.425, C_PRIMARY, 1.2)
    _arrow(ax, 0.664, 0.671, 0.664, 0.604, C_PRIMARY, 1.2, ls="--")
    _arrow(ax, 0.742, 0.478, 0.756, 0.478, C_CHARCOAL, 1.2)
    _arrow(ax, 0.862, 0.525, 0.874, 0.635, C_CHARCOAL, 1.1)
    _arrow(ax, 0.862, 0.43, 0.874, 0.34, C_PRIMARY, 1.1)

    ax.text(
        0.5, 0.025,
        "Strict Intra-Image Inference  |  Zero Cross-Image Batch Statistics  |  Differential Perturbation Probe = 0.00e+00  |  P1 + Mech C Extra Weights = 0.0 MB",
        ha="center", va="center", fontsize=7.5, color="#475569", style="italic",
    )
    _save_fig(fig, "Fig1_RISpecAD_v4_Architecture", dpi=300, save_pdf=True)


# ---------------------------------------------------------------------------
# Fig 2: Hypersphere Equipartition Theory, Dimensional Mismatch & D4 Audit
# ---------------------------------------------------------------------------
def draw_fig2_theory_and_equivariance(b4: dict, p28: dict, inv2: dict, inv4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), dpi=300)
    plt.subplots_adjust(left=0.06, right=0.985, top=0.84, bottom=0.19, wspace=0.30)

    # (a) Theory_T1 curve across 24 categories (markers + restrained tones)
    ax = axes[0]
    rho_grid = np.linspace(0, 1.0, 200)
    w_grid = 0.5 * (rho_grid ** 2) * 100.0
    ax.plot(rho_grid, w_grid, color=C_CHARCOAL, lw=1.6, label=r"$w_c = \frac{1}{2}\rho_c^2$ (Theory_T1)", zorder=2)

    tex = {"carpet", "grid", "leather", "tile", "wood"}
    groups = [
        ("Textures-5", C_PRIMARY, "o"),
        ("MVTec Obj-10", C_SECONDARY, "s"),
        ("BTAD-3", C_WARM, "^"),
        ("MPDD-6", C_ACCENT, "D"),
    ]
    seen = set()
    for ck, rec in b4["per_category"].items():
        ds, cat = ck.split("/")
        tp = rec["train_only_params"]
        rho = tp["S_sp_r18"] * tp["H_intra_r18"]
        alpha = tp["alpha_t1_r18"]
        wc = (alpha / (1.0 + alpha)) * 100.0
        if ds == "mvtec" and cat in tex:
            gname, col, mk = groups[0]
        elif ds == "mvtec":
            gname, col, mk = groups[1]
        elif ds == "btad":
            gname, col, mk = groups[2]
        else:
            gname, col, mk = groups[3]
        lbl = gname if gname not in seen else None
        seen.add(gname)
        ax.scatter(rho, wc, color=col, marker=mk, s=36, edgecolors=C_CHARCOAL, lw=0.45, zorder=4, label=lbl)
        if cat in ("grid", "tile", "screw", "bracket_black"):
            dx, dy = {"grid": (-2, 6), "tile": (-22, 6), "screw": (6, -10), "bracket_black": (6, -2)}[cat]
            ax.annotate(cat, (rho, wc), xytext=(dx, dy), textcoords="offset points", fontsize=6.4, color=C_CHARCOAL)

    ax.set_xlim(0.0, 0.85)
    ax.set_ylim(-1.0, 32.0)
    ax.set_xlabel(r"Effective Stationarity $\rho_c = S_{\mathrm{sp}} \cdot H_{\mathrm{intra}}$")
    ax.set_ylabel("Optical Energy Share $w_c$ (%)")
    ax.set_title("(a) Zero-Constant Equipartition (24 Cats)")
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Dimensional mismatch counter-example
    ax = axes[1]
    r18_24 = p28["part1a_clean24_three_backbones"]["by_backbone"]["resnet18"]["macro_summary"]["Overall_24"]
    items = [
        ("NNMatch\n(Counter)", r18_24["Counter_NNMatch"]["image_auroc"], C_ACCENT, "///"),
        ("VarMatch\n(Counter)", r18_24["Counter_VarMatch"]["image_auroc"], C_GRAY, "///"),
        ("Edge Base\n(α=0)", r18_24["Edge_Base_ref"]["image_auroc"], C_SLATE, ""),
        ("Theory_T1\n(v4, 0-const)", r18_24["Theory_T1"]["image_auroc"], C_PRIMARY, ""),
        ("v3 Emp.\n(0.60 const)", r18_24["v3_emp_060_ref"]["image_auroc"], C_SECONDARY, ""),
    ]
    x = np.arange(len(items))
    bars = ax.bar(x, [i[1] for i in items], width=0.62, color=[i[2] for i in items], edgecolor=C_CHARCOAL, lw=0.7)
    for b, (_, val, _, ht) in zip(bars, items):
        if ht:
            b.set_hatch(ht)
        ax.text(b.get_x() + b.get_width() / 2, val + 0.7, f"{val:.2f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_CHARCOAL)
    ax.set_xticks(x)
    ax.set_xticklabels([i[0] for i in items], fontsize=6.7)
    ax.set_ylim(70, 99.5)
    ax.set_ylabel("Overall-24 I-AUROC (%)")
    ax.set_title("(b) 8-d vs 384-d Mismatch Refutation")
    ax.grid(axis="y", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) D4 equivariance errors (3 clean lines + marker distinction)
    ax = axes[2]
    d4_keys = ["rot_90", "rot_180", "rot_270", "hflip", "hflip_rot90", "hflip_rot180", "hflip_rot270"]
    d4_lbls = ["R90", "R180", "R270", "H", "H+R90", "H+R180", "H+R270"]
    v1_err = [inv2["rotation_equivariance"]["v1_cartesian"]["per_d4"][k]["rel_l2_err"] for k in d4_keys]
    opt_err = [inv4["d4_audit"]["per_d4"][k]["opt_rel_l2_err"] for k in d4_keys]
    p1_err = [inv4["d4_audit"]["per_d4"][k]["p1_guided_rel_l2_err"] for k in d4_keys]
    idx = np.arange(len(d4_keys))
    ax.plot(idx, v1_err, "--o", color=C_ACCENT, lw=1.35, ms=4.5, label="Cartesian v1 (worst 1.35×10⁻¹)")
    ax.plot(idx, opt_err, "-s", color=C_PRIMARY, lw=1.4, ms=4.5, label="v4 Optical (worst 7.34×10⁻⁵)")
    ax.plot(idx, p1_err, "-^", color=C_SECONDARY, lw=1.4, ms=4.5, label="v4 P1_Guided (worst 2.27×10⁻⁷)")
    ax.axhline(1e-8, color=C_SLATE, ls=":", lw=1.0, label="Mech C: exact 0.0 (floor)")
    ax.set_yscale("log")
    ax.set_ylim(5e-9, 1.0)
    ax.set_xticks(idx)
    ax.set_xticklabels(d4_lbls, fontsize=7.0, rotation=20)
    ax.set_ylabel("Relative L₂ Equivariance Error (log)")
    ax.set_title("(c) Exact D₄ Equivariance Audit (n=20)")
    ax.legend(loc="center right", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_GRAY)
    ax.grid(True, which="major", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Theoretical Zero-Constant Gating, Dimensional Mismatch Refutation, and D₄ Equivariance",
                 fontsize=10.8, fontweight="bold", color=C_CHARCOAL, y=0.96)
    _save_fig(fig, "Fig2_Hypersphere_Theory_and_Equivariance", dpi=300, save_pdf=True)


# ---------------------------------------------------------------------------
# Fig 3: Overall-24 Accuracy–Speed–Memory Pareto & Offline Build Efficiency
# ---------------------------------------------------------------------------
def draw_fig3_pareto_efficiency(b4: dict, lat4: dict, mod3: dict, padim3: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.05), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.975, top=0.84, bottom=0.16, wspace=0.28)

    ax = axes[0]
    pts = [
        ("RI-SpecAD v4\nMNv3-S (4.3 MB)", lat4["models"]["RI_SpecAD_v4_MobileNetV3"]["cpu_8t"]["clean_full_map"]["fps_median"],
         b4["macro_summary"]["Overall_24"]["RI_SpecAD_v4_MobileNetV3"]["aupro_30"], 4.29, C_SECONDARY, "s", (-18, -28)),
        ("RI-SpecAD v4\nResNet-18 (13.7 MB)", lat4["models"]["RI_SpecAD_v4_ResNet18"]["cpu_8t"]["clean_full_map"]["fps_median"],
         b4["macro_summary"]["Overall_24"]["RI_SpecAD_v4_ResNet18"]["aupro_30"], 13.72, C_PRIMARY, "o", (-36, 14)),
        ("PaDiM\nR18 (50.1 MB)", padim3["padim_resnet18_benchmark"]["latency"]["cpu_8t_fps"],
         mod3["dimension1_clean_overall24"]["Overall_24"]["PaDiM_ResNet18"]["aupro_30"], 50.12, C_SLATE, "^", (0, 16)),
        ("Heavy v4\nWRN50 (107.1 MB)", lat4["models"]["Heavy_RISpecAD_v4_WRN50"]["cpu_8t"]["clean_full_map"]["fps_median"],
         b4["macro_summary"]["Overall_24"]["Heavy_RISpecAD_v4_WRN50"]["aupro_30"], 107.14, "#3B5B8C", "o", (4, -30)),
        ("SimpleNet\nWRN50 (278.2 MB)", mod3["dimension4_efficiency_and_footprint"]["SimpleNet_WRN50"]["latency"]["cpu_8t_fps"],
         mod3["dimension1_clean_overall24"]["Overall_24"]["SimpleNet_WRN50"]["aupro_30"], 278.16, C_ACCENT, "D", (0, -35)),
        ("EfficientAD-S\nPDN (30.8 MB)", mod3["dimension4_efficiency_and_footprint"]["EfficientAD_S"]["latency"]["cpu_8t_fps"],
         mod3["dimension1_clean_overall24"]["Overall_24"]["EfficientAD_S"]["aupro_30"], 30.75, C_WARM, "o", (30, 10)),
    ]
    for label, fps, pro, mb, col, mk, off in pts:
        ax.scatter(fps, pro, s=75 + np.sqrt(mb) * 20, color=col, marker=mk, alpha=0.88, edgecolors=C_CHARCOAL, lw=0.75, zorder=4)
        ax.annotate(label, (fps, pro), xytext=off, textcoords="offset points", fontsize=6.7,
                    color=C_PRIMARY if "RI-SpecAD v4\nResNet" in label else C_CHARCOAL, fontweight="bold", ha="center")
    ax.axvline(20.0, color="#94A3B8", ls=":", lw=1.0, zorder=1)
    ax.text(20.8, 79.3, "20 FPS\nreal-time line", fontsize=6.4, color="#64748B", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(3.2, 76)
    ax.set_ylim(78.8, 92.2)
    ax.set_xticks([4, 5, 10, 20, 30, 50])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.minorticks_off()
    ax.set_xlabel("Idle CPU-8T Throughput (FPS, log scale)")
    ax.set_ylabel("Overall-24 Clean AUPRO@30% (%)")
    ax.set_title("(a) Accuracy–Throughput–Footprint Pareto")
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    build_items = [
        ("v4 MNv3-S", lat4["models"]["RI_SpecAD_v4_MobileNetV3"]["build"]["build_sec_200imgs"], C_SECONDARY, ""),
        ("v4 R18", lat4["models"]["RI_SpecAD_v4_ResNet18"]["build"]["build_sec_200imgs"], C_PRIMARY, ""),
        ("Heavy v4\nWRN50", lat4["models"]["Heavy_RISpecAD_v4_WRN50"]["build"]["build_sec_200imgs"], C_SLATE, ""),
        ("SimpleNet\n(160 ep)", mod3["dimension4_efficiency_and_footprint"]["SimpleNet_WRN50"]["train_sec_mean_24"], C_ACCENT, "///"),
        ("EfficientAD-S\n(10k steps)", mod3["dimension4_efficiency_and_footprint"]["EfficientAD_S"]["train_sec_mean_24"], C_WARM, "..."),
    ]
    x = np.arange(len(build_items))
    bars = ax.bar(x, [i[1] for i in build_items], width=0.58, color=[i[2] for i in build_items], edgecolor=C_CHARCOAL, lw=0.7)
    for b, (_, val, _, ht) in zip(bars, build_items):
        if ht:
            b.set_hatch(ht)
        ax.text(b.get_x() + b.get_width() / 2, val * 1.18, f"{val:.2f} s" if val < 10 else f"{val:.1f} s",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_CHARCOAL)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 650)
    ax.set_xticks(x)
    ax.set_xticklabels([i[0] for i in build_items], fontsize=7.4)
    ax.set_ylabel("Offline Calibration / Training Time (s/cat, log)")
    ax.set_title("(b) Deployment Speedup: 52×–233× Faster Setup")
    ax.grid(axis="y", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    c8 = lat4["models"]["RI_SpecAD_v4_ResNet18"]["cpu_8t"]
    ax.text(
        0.03, 0.94,
        f"v4 R18 CPU-8T:\nClean: {c8['clean_full_map']['median_ms']:.2f} ms\nNoise (+P1): +{c8['p1_overhead_full_map_ms']:.2f} ms",
        transform=ax.transAxes, fontsize=6.6, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", fc=C_LIGHT_BG, ec=C_GRAY, lw=0.8),
    )

    fig.suptitle("Overall-24 Clean Edge Efficiency Against Modern Anomaly Detection Baselines",
                 fontsize=10.8, fontweight="bold", color=C_CHARCOAL, y=0.96)
    _save_fig(fig, "Fig3_Overall24_Pareto_and_Efficiency", dpi=300, save_pdf=True)


# ---------------------------------------------------------------------------
# Fig 4: 5 Standard Optical Degradations, Unseen OOD Noise & Fixed-Tc Rescue
# ---------------------------------------------------------------------------
def draw_fig4_degradations_ood_drift(rob4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.75), dpi=300)
    plt.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.20, wspace=0.27)
    r18_m = rob4["robustness_macro_18"]["Overall_18"]

    # (a) 5 standard conditions AUPRO@30% vs modern baselines
    ax = axes[0]
    conds_5 = [
        ("Clean", "clean", "RI_SpecAD_v4_ResNet18"),
        ("Specular\nGlare", "specular_glare", "RI_SpecAD_v4_ResNet18"),
        ("Defocus\nBlur", "defocus_blur", "RI_SpecAD_v4_ResNet18"),
        ("Rot90\n(+RotAug)", "inplane_rot90", "RI_SpecAD_v4_ResNet18_RotAug"),
        ("Sensor\nNoise", "sensor_noise", "RI_SpecAD_v4_ResNet18"),
    ]
    x = np.arange(len(conds_5))
    w = 0.25
    v4_pro = [r18_m[ck][mkey]["aupro_30"] for _, ck, mkey in conds_5]
    sn_pro = [r18_m[ck]["Ref_SimpleNet_WRN50"]["aupro_30"] for _, ck, _ in conds_5]
    ef_pro = [r18_m[ck]["Ref_EfficientAD_S"]["aupro_30"] for _, ck, _ in conds_5]

    ax.bar(x - w, v4_pro, w, color=C_PRIMARY, label="RI-SpecAD v4 (R18)", edgecolor=C_CHARCOAL, lw=0.6)
    ax.bar(x, sn_pro, w, color=C_ACCENT, hatch="///", label="SimpleNet (WRN50)", edgecolor=C_CHARCOAL, lw=0.6)
    ax.bar(x + w, ef_pro, w, color=C_GRAY, hatch="...", label="EfficientAD-S", edgecolor=C_CHARCOAL, lw=0.6)
    for i, val in enumerate(v4_pro):
        if i > 0:
            ax.text(x[i] - w, val + 1.4, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8, color=C_PRIMARY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in conds_5], fontsize=6.9)
    ax.set_ylim(20, 102)
    ax.set_ylabel("Overall-18 AUPRO@30% (%)")
    ax.set_title("(a) Standard Stress vs Modern SOTA")
    ax.legend(loc="lower left", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_GRAY)
    ax.grid(axis="y", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Noise + Unseen OOD Noise AUPRO@30%
    ax = axes[1]
    n_conds = [("Sensor Noise\n(σ=0.04)", "sensor_noise"), ("OOD Gauss\n(σ=0.06)*", "ood_gauss_006"), ("OOD Poisson+\nGauss*", "ood_poisson_gauss")]
    xn = np.arange(len(n_conds))
    wn = 0.20
    eb_r18 = [r18_m[ck]["Edge_Base_ResNet18"]["aupro_30"] for _, ck in n_conds]
    v4_r18 = [r18_m[ck]["RI_SpecAD_v4_ResNet18"]["aupro_30"] for _, ck in n_conds]
    eb_mn = [r18_m[ck]["Edge_Base_MobileNetV3"]["aupro_30"] for _, ck in n_conds]
    v4_mn = [r18_m[ck]["RI_SpecAD_v4_MobileNetV3"]["aupro_30"] for _, ck in n_conds]

    ax.bar(xn - 1.5 * wn, eb_r18, wn, color="#94A3B8", label="Edge Base (R18)", edgecolor=C_CHARCOAL, lw=0.6)
    ax.bar(xn - 0.5 * wn, v4_r18, wn, color=C_PRIMARY, label="v4 (R18, 100% P1)", edgecolor=C_CHARCOAL, lw=0.6)
    ax.bar(xn + 0.5 * wn, eb_mn, wn, color="#E2E8F0", hatch="///", label="Edge Base (MNv3)", edgecolor=C_CHARCOAL, lw=0.6)
    ax.bar(xn + 1.5 * wn, v4_mn, wn, color=C_SECONDARY, hatch="///", label="v4 (MNv3, 100% P1)", edgecolor=C_CHARCOAL, lw=0.6)
    for i in range(len(n_conds)):
        dr = v4_r18[i] - eb_r18[i]
        dm = v4_mn[i] - eb_mn[i]
        ax.text(xn[i] - 0.5 * wn, v4_r18[i] + 1.2, f"+{dr:.1f}", ha="center", va="bottom", fontsize=5.8, color=C_PRIMARY, fontweight="bold")
        ax.text(xn[i] + 1.5 * wn, v4_mn[i] + 1.2, f"+{dm:.1f}", ha="center", va="bottom", fontsize=5.8, color=C_CHARCOAL, fontweight="bold")
    ax.set_xticks(xn)
    ax.set_xticklabels([c[0] for c in n_conds], fontsize=6.9)
    ax.set_ylim(30, 82)
    ax.set_ylabel("Overall-18 AUPRO@30% (%)")
    ax.set_title("(b) Zero-Tuning OOD Noise Rescue")
    ax.legend(loc="upper right", fontsize=5.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_GRAY)
    ax.grid(axis="y", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Fixed Clean-p95 threshold Tc FPR drift rescue
    ax = axes[2]
    d_conds = [
        ("Clean", "clean"),
        ("Defocus\nBlur", "defocus_blur"),
        ("Sensor\nNoise", "sensor_noise"),
        ("OOD\nGauss", "ood_gauss_006"),
        ("OOD\nPois+G", "ood_poisson_gauss"),
        ("Specular\nGlare", "specular_glare"),
    ]
    xd = np.arange(len(d_conds))
    wd = 0.36
    fpr_sm = [r18_m[ck]["RI_SpecAD_v4_ResNet18"]["fpr_sm_pct"] for _, ck in d_conds]
    fpr_cal = [r18_m[ck]["RI_SpecAD_v4_ResNet18"]["fpr_cal_pct"] for _, ck in d_conds]
    bs = ax.bar(xd - wd / 2, fpr_sm, wd, color=C_GRAY, edgecolor=C_CHARCOAL, lw=0.65, label="Raw Peak (score_sm)")
    bc = ax.bar(xd + wd / 2, fpr_cal, wd, color=C_PRIMARY, edgecolor=C_CHARCOAL, lw=0.65, label="Mech C (raw32_sub_p25)")
    for b, val in zip(bc, fpr_cal):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=5.7, color=C_PRIMARY, fontweight="bold")
    for i, (b, val) in enumerate(zip(bs, fpr_sm)):
        if i in (1, 2, 3, 4, 5):
            ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=5.7, color=C_CHARCOAL)
    ax.set_xticks(xd)
    ax.set_xticklabels([c[0] for c in d_conds], fontsize=6.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("False Positive Rate at Fixed Tc (%)")
    ax.set_title("(c) Fixed-Threshold (Clean p95) FPR Drift")
    ax.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_GRAY)
    ax.grid(axis="y", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Optical Degradation Robustness, Unseen OOD Noise Generalization, and Fixed-Threshold Calibration",
                 fontsize=10.8, fontweight="bold", color=C_CHARCOAL, y=0.96)
    _save_fig(fig, "Fig4_Degradations_OOD_and_Threshold_Drift", dpi=300, save_pdf=True)


# ---------------------------------------------------------------------------
# Fig 5: LOOO Fault Attribution, Few-Shot Scaling & 200-Perm Y-Scrambling
# ---------------------------------------------------------------------------
def draw_fig5_ablation_fewshot_null(looo: dict, rob4: dict, b4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8), dpi=300)
    plt.subplots_adjust(left=0.095, right=0.98, top=0.83, bottom=0.19, wspace=0.29)

    # (a) LOOO deltas & H2 collapse
    ax = axes[0]
    m_g = looo["macro_summary"]["Overall_18"]["specular_glare"]
    m_n = looo["macro_summary"]["Overall_18"]["sensor_noise"]
    base_g_i, base_n_p = m_g["Full_RI_SpecAD_ResNet18"]["image_auroc"], m_n["Full_RI_SpecAD_ResNet18"]["aupro_30"]
    labels = ["−(ST + Lap)\n(Pruned Core)", "−Structure\nTensor", "−Annular\nFFT", "−PHOT", "−Log-\nHomo", "H2 Dual-Bank\n(CV² Refuted)"]
    keys = ["LOOO_No_ST_and_Lap", "LOOO_No_StructureTensor", "LOOO_No_AnnularFFT", "LOOO_No_PHOT", "LOOO_No_Homomorphic", "H2_DualBank_PWF_CV2"]
    dg = [m_g[k]["image_auroc"] - base_g_i for k in keys]
    dn = [m_n[k]["aupro_30"] - base_n_p for k in keys]
    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, dg, h, color=C_GRAY, hatch="///", edgecolor=C_CHARCOAL, lw=0.6, label="Glare ΔI-AUROC (%)")
    ax.barh(y + h / 2, dn, h, color=C_PRIMARY, edgecolor=C_CHARCOAL, lw=0.6, label="Noise ΔAUPRO (%)")
    ax.axvline(0.0, color=C_CHARCOAL, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlim(-16.0, 5.5)
    ax.set_xlabel("Δ Metric vs Unpruned Full Branch (pp)")
    ax.set_title("(a) LOOO Attribution & H2 Refutation")
    ax.legend(loc="upper left", fontsize=5.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_GRAY)
    ax.grid(axis="x", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Few-shot scaling
    ax = axes[1]
    fs3 = rob4["fewshot_summary_mvtec_3seed"]["MVTec_All_15"]
    shots = np.array([1, 2, 4])
    for mkey, lbl, col, mk, ls in [
        ("Edge_Base_ResNet18", "Edge Base (R18)", C_SLATE, "s", "--"),
        ("RI_SpecAD_v4_ResNet18", "RI-SpecAD v4 (R18)", C_SECONDARY, "o", "-"),
        ("RI_SpecAD_v4_ResNet18_RotAug", "v4 + RotAug (R18)", C_PRIMARY, "^", "-"),
    ]:
        means = [fs3[f"{k}-shot"][mkey]["aupro_30_mean"] for k in shots]
        sds = [fs3[f"{k}-shot"][mkey]["aupro_30_sd"] for k in shots]
        ax.errorbar(shots, means, yerr=sds, fmt=f"{ls}{mk}", color=col, lw=1.55, ms=5.0, capsize=3, label=lbl)

    s42 = rob4["fewshot_4shot_seed42_stage3_aligned"]
    ax.scatter([4.15], [s42["Ref_SimpleNet_WRN50"]["aupro_30"]], color=C_ACCENT, marker="D", s=44, edgecolors=C_CHARCOAL, lw=0.6, zorder=5, label="SimpleNet 4-shot (s42)")
    ax.scatter([4.15], [s42["Ref_EfficientAD_S"]["aupro_30"]], color=C_WARM, marker="X", s=54, edgecolors=C_CHARCOAL, lw=0.6, zorder=5, label="EffAD-S 4-shot (s42)")
    ax.set_xticks([1, 2, 4])
    ax.set_xticklabels(["1-shot", "2-shot", "4-shot"])
    ax.set_xlim(0.7, 4.45)
    ax.set_ylim(72, 90.0)
    ax.set_ylabel("MVTec-15 AUPRO@30% (%)")
    ax.set_title("(b) Few-Shot Scaling (3-Seed Mean ± SD)")
    ax.legend(loc="upper left", fontsize=5.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_GRAY)
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) 200-permutation Y-Scrambling null distributions
    ax = axes[2]
    ys_o24 = b4["y_scrambling_200perm"]["Overall_24_R18_sm"]
    ys_mp = b4["y_scrambling_200perm"]["MPDD_6_R18_sm"]
    xg = np.linspace(40, 100, 300)
    pdf_o24 = (1.0 / (ys_o24["null_sd"] * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xg - ys_o24["null_mean"]) / ys_o24["null_sd"]) ** 2)
    pdf_mp = (1.0 / (ys_mp["null_sd"] * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xg - ys_mp["null_mean"]) / ys_mp["null_sd"]) ** 2)
    ax.fill_between(xg, pdf_o24, color=C_PRIMARY, alpha=0.22, label=f"O24 null ({ys_o24['null_mean']:.2f}±{ys_o24['null_sd']:.2f}%)")
    ax.plot(xg, pdf_o24, color=C_PRIMARY, lw=1.35)
    ax.fill_between(xg, pdf_mp, color=C_SLATE, alpha=0.22, label=f"MPDD null ({ys_mp['null_mean']:.2f}±{ys_mp['null_sd']:.2f}%)")
    ax.plot(xg, pdf_mp, color=C_SLATE, lw=1.35, ls="--")
    ax.axvline(ys_o24["observed_macro_auroc"], color=C_PRIMARY, lw=2.0, ls="--", label=f"O24 obs: {ys_o24['observed_macro_auroc']:.2f}% (p=0.005)")
    ax.axvline(ys_mp["observed_macro_auroc"], color=C_CHARCOAL, lw=1.8, ls=":", label=f"MPDD obs: {ys_mp['observed_macro_auroc']:.2f}% (p=0.005)")
    ax.set_xlim(41, 99)
    ax.set_ylim(0, 0.34)
    ax.set_xlabel("Macro Image-AUROC (%)")
    ax.set_ylabel("Null Density Estimate")
    ax.set_title("(c) 200-Perm Y-Scrambling (p = 0.005)")
    ax.legend(loc="upper center", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_GRAY)
    ax.grid(True, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Causal Operator Pruning, Few-Shot Generalization, and Permutation Null Verification",
                 fontsize=10.8, fontweight="bold", color=C_CHARCOAL, y=0.96)
    _save_fig(fig, "Fig5_LOOO_Ablation_FewShot_and_NullTest", dpi=300, save_pdf=True)


# ---------------------------------------------------------------------------
# Fig 6: Compact 2-Block Side-by-Side Qualitative Heatmaps (3 rows x 8 cols)
# Eliminates portrait full-page orphan / blank Page 10!
# ---------------------------------------------------------------------------
def draw_fig6_qualitative() -> None:
    q1 = np.load(CACHE_DIR / "qualitative_examples_v4.npz", allow_pickle=True)
    q2 = np.load(CACHE_DIR / "qualitative_mpdd_v4.npz", allow_pickle=True)

    left_rows = [
        ("MVTec\ngrid", q1, "mvtec__grid"),
        ("MVTec\ntile", q1, "mvtec__tile"),
        ("MVTec\nmetal_nut", q1, "mvtec__metal_nut"),
    ]
    right_rows = [
        ("BTAD\n01", q1, "btad__01"),
        ("MPDD\nconnector", q2, "mpdd__connector"),
        ("MPDD\ntubes", q2, "mpdd__tubes"),
    ]

    fig = plt.figure(figsize=(11.6, 4.45), dpi=300)
    gs = fig.add_gridspec(
        3, 9,
        width_ratios=[1, 1, 1, 1, 0.85, 1, 1, 1, 1],
        left=0.068, right=0.985, top=0.84, bottom=0.04,
        wspace=0.055, hspace=0.085,
    )
    col_titles = ["RGB (256²)", "GT Mask", "Edge Base", "RI-SpecAD v4"]

    for r_idx in range(3):
        # Hide spacer column
        sp_ax = fig.add_subplot(gs[r_idx, 4])
        sp_ax.axis("off")

        for block_idx, (row_list, c_off) in enumerate([(left_rows, 0), (right_rows, 5)]):
            rlbl, bundle, key = row_list[r_idx]
            rgb = np.clip(bundle[f"{key}__rgb"], 0.0, 1.0)
            gt = bundle[f"{key}__gt"]
            mb = bundle[f"{key}__map_base_r18"]
            mv = bundle[f"{key}__map_rispecad_v4"]
            vmin = min(float(np.percentile(mb, 5)), float(np.percentile(mv, 5)))
            vmax = max(float(np.percentile(mb, 99.5)), float(np.percentile(mv, 99.5))) + 1e-6

            axs = [fig.add_subplot(gs[r_idx, c_off + j]) for j in range(4)]
            axs[0].imshow(rgb)
            axs[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
            axs[2].imshow(rgb)
            axs[2].imshow(mb, cmap="inferno", alpha=0.58, vmin=vmin, vmax=vmax)
            axs[3].imshow(rgb)
            axs[3].imshow(mv, cmap="inferno", alpha=0.58, vmin=vmin, vmax=vmax)

            for ax in axs:
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#94A3B8")
                    sp.set_linewidth(0.6)

            if block_idx == 0:
                axs[0].set_ylabel(rlbl, fontsize=7.6, fontweight="bold", color=C_CHARCOAL,
                                  rotation=0, ha="right", va="center", labelpad=8)
            else:
                axs[0].set_ylabel(rlbl, fontsize=7.4, fontweight="bold", color=C_CHARCOAL,
                                  rotation=0, ha="right", va="center", labelpad=5)
            if r_idx == 0:
                for ax, ct in zip(axs, col_titles):
                    ax.set_title(ct, fontsize=7.6, fontweight="bold", color=C_CHARCOAL, pad=5)

    fig.suptitle(
        "Qualitative Defect Localization Across MVTec AD, BTAD, and MPDD (Shared Per-Row Intensity Bounds)",
        fontsize=10.6, fontweight="bold", color=C_CHARCOAL, y=0.955,
    )
    _save_fig(fig, "Fig6_Qualitative_Optical_Heatmaps_v4", dpi=300, save_pdf=False)


def main() -> None:
    b4 = _load("full_benchmark_v4_overall24.json")
    rob4 = _load("robustness_ood_fewshot_latency_v4.json")
    lat4 = _load("latency_audit_v4_clean.json")
    mod3 = _load("modern_baselines_comparison_v3.json")
    padim3 = _load("stage3_autopsy_and_padim_v3.json")
    looo = _load("prevalidation_looo_and_hypotheses.json")
    p28 = _load("pilot_v4_zero_constant_gate_and_btad01.json")
    inv2 = _load("invariance_and_leakage_audit.json")
    inv4 = _load("invariance_and_leakage_audit_v4.json")

    draw_graphical_abstract(b4, rob4, lat4, mod3, padim3)
    draw_fig1_architecture()
    draw_fig2_theory_and_equivariance(b4, p28, inv2, inv4)
    draw_fig3_pareto_efficiency(b4, lat4, mod3, padim3)
    draw_fig4_degradations_ood_drift(rob4)
    draw_fig5_ablation_fewshot_null(looo, rob4, b4)
    draw_fig6_qualitative()
    print(f"\nAll 7 restrained-palette v4 figures written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
