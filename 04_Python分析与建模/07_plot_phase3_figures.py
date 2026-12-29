from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def exact_auroc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sorted_s = y_score[order]
    i, n = 0, len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "05_实验结果"
CACHE_FULL_V2_DIR = ROOT / "02_清洗后缓存" / "full_bench_v2_cat_cache"
QUAL_NPZ = ROOT / "02_清洗后缓存" / "qualitative_examples_v2.npz"
FIG_DIR = ROOT / "06_论文写作" / "Submission_Figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Microsoft YaHei"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "axes.labelcolor": "#0F172A",
        "axes.titlecolor": "#0F172A",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------
# Fig 1: D4 Equivariance Audit + Multi-Benchmark Overview (3 Panels)
# ------------------------------------------------------------------
def plot_fig1(audit: dict, full: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.35, 1.35]})

    # Panel A: Full 7 non-identity D4 Equivariance Error
    ax = axes[0]
    d4_keys = ["rot_90", "rot_180", "rot_270", "hflip", "hflip_rot90", "hflip_rot180", "hflip_rot270"]
    d4_lbls = ["90°", "180°", "270°", "Flip", "F+90°", "F+180°", "F+270°"]
    v1_errs = [audit["rotation_equivariance"]["v1_cartesian"]["per_d4"][k]["rel_l2_err"] for k in d4_keys]
    v2_errs = [audit["rotation_equivariance"]["ri_specad_v2_enphot"]["per_d4"][k]["rel_l2_err"] for k in d4_keys]

    x = np.arange(len(d4_keys))
    w = 0.38
    b1 = ax.bar(x - w / 2, v1_errs, w, label="Pilot v1 (Cartesian)", color="#D95F02", edgecolor="#7C2D12", lw=0.7)
    b2 = ax.bar(x + w / 2, v2_errs, w, label="RI-SpecAD v2 (8-d)", color="#1B9E77", edgecolor="#065F46", lw=0.7)
    ax.set_yscale("log")
    ax.set_ylim(5e-6, 1.8)
    ax.set_xticks(x)
    ax.set_xticklabels(d4_lbls, fontsize=7.8, rotation=20)
    ax.set_ylabel("Relative L2 Equivariance Error (Log)", fontsize=9.2)
    ax.set_title("A. Full D4 Equivariance Audit (20 screw imgs)", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, which="both")
    for idx_k in (0, 2, 3):
        val = v1_errs[idx_k]
        ax.text(b1[idx_k].get_x() + b1[idx_k].get_width() / 2, val * 1.25, f"{val:.3f}",
                ha="center", va="bottom", fontsize=6.6, color="#9A3412", fontweight="bold")
        val2 = v2_errs[idx_k]
        ax.text(b2[idx_k].get_x() + b2[idx_k].get_width() / 2, val2 * 1.35, f"{val2:.1e}",
                ha="center", va="bottom", fontsize=6.4, color="#065F46", fontweight="bold", rotation=90)

    leak = audit["differential_leakage_probe"]
    ax.text(
        0.5, 0.96,
        f"Worst D4 Error: {audit['rotation_equivariance']['ri_specad_v2_enphot']['worst_rel_l2_err']:.2e} (cos = 1.000)\n"
        f"Full-Pipeline Leakage Probe = {leak['max_diff_other_test_scores']:.1e}",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#10B981", lw=0.9),
    )
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)

    # Panel B & C: 6 key models across I-AUROC, Pixel-AP, AUPRO@30%
    models_plot = [
        ("Heavy_PatchCore_WRN50", "WRN50\nBase"),
        ("PaDiM_ResNet18", "PaDiM\nR18"),
        ("Edge_Base_ResNet18", "Base\nR18"),
        ("RI_SpecAD_v2_ResNet18", "RI-SpecAD\nv2 (R18)"),
        ("RI_SpecAD_v2_MobileNetV3", "RI-SpecAD\nv2 (MNv3)"),
        ("Heavy_RISpecAD_v2_WRN50", "RI-SpecAD\nv2 (WRN50)"),
    ]
    metric_cfg = [
        ("image_auroc", "I-AUROC (%)", "#2B5C8F"),
        ("pixel_ap", "Pixel-AP (%)", "#E66101"),
        ("aupro_30", "AUPRO@30% (%)", "#1B9E77"),
    ]

    for ax_sub, grp_key, title_str in [
        (axes[1], "MVTec_Textures_5", "B. MVTec Textures-5 (Surface Subset)"),
        (axes[2], "Overall_18", "C. Overall-18 (MVTec-15 + BTAD-3)"),
    ]:
        xm = np.arange(len(models_plot))
        wm = 0.26
        for m_i, (met_key, met_lbl, col) in enumerate(metric_cfg):
            vals = [full["macro_summary"][grp_key][mk][met_key] for mk, _ in models_plot]
            bars = ax_sub.bar(xm + (m_i - 1) * wm, vals, wm, label=met_lbl, color=col, alpha=0.92)
            for idx_b in (2, 3, 5):
                ax_sub.text(
                    bars[idx_b].get_x() + bars[idx_b].get_width() / 2,
                    vals[idx_b] + 1.1,
                    f"{vals[idx_b]:.1f}",
                    ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                    color="#065F46" if idx_b in (3, 5) else "#475569", rotation=90,
                )
        ax_sub.set_ylim(28, 114)
        ax_sub.set_xticks(xm)
        ax_sub.set_xticklabels([lbl for _, lbl in models_plot], fontsize=7.6)
        ax_sub.set_ylabel("Score (%)", fontsize=9.2)
        ax_sub.set_title(title_str, fontsize=10.2, fontweight="bold")
        ax_sub.grid(axis="y", alpha=0.25)
        ax_sub.legend(fontsize=7.6, loc="upper left", ncol=3, frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "Fig1_Equivariance_and_Benchmark_Overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


# ------------------------------------------------------------------
# Fig 2: Accuracy vs Speed & Footprint Pareto Frontier
# ------------------------------------------------------------------
def plot_fig2(full: dict, rob: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.7), dpi=300)
    lat = rob["idle_latency_benchmark"]

    specs = [
        ("Heavy_PatchCore_WRN50", "WRN50 Base", "#64748B", "s"),
        ("Heavy_RISpecAD_v2_WRN50", "RI-SpecAD v2 (WRN50)", "#475569", "D"),
        ("PaDiM_ResNet18", "PaDiM (R18)", "#A855F7", "^"),
        ("Edge_Base_ResNet18", "Edge Base (R18)", "#2B5C8F", "o"),
        ("Ablation_With_ST_Lap_ResNet18", "With ST+Lap (R18)", "#F59E0B", "P"),
        ("RI_SpecAD_v2_ResNet18", "RI-SpecAD v2 (R18)", "#1B9E77", "*"),
        ("Edge_Base_MobileNetV3", "Edge Base (MNv3)", "#0284C7", "o"),
        ("RI_SpecAD_v2_MobileNetV3", "RI-SpecAD v2 (MNv3)", "#059669", "*"),
    ]

    offsets_a = {
        "Heavy_PatchCore_WRN50": (12, -26),
        "Heavy_RISpecAD_v2_WRN50": (-20, 24),
        "PaDiM_ResNet18": (16, 4),
        "Edge_Base_ResNet18": (16, 4),
        "Ablation_With_ST_Lap_ResNet18": (32, 22),
        "RI_SpecAD_v2_ResNet18": (-108, 24),
        "Edge_Base_MobileNetV3": (-115, 18),
        "RI_SpecAD_v2_MobileNetV3": (-115, -24),
    }
    offsets_b = {
        "Heavy_PatchCore_WRN50": (-8, -34),
        "Heavy_RISpecAD_v2_WRN50": (14, 14),
        "PaDiM_ResNet18": (16, 4),
        "Edge_Base_ResNet18": (18, -14),
        "Ablation_With_ST_Lap_ResNet18": (22, 18),
        "RI_SpecAD_v2_ResNet18": (24, -14),
        "Edge_Base_MobileNetV3": (-122, -20),
        "RI_SpecAD_v2_MobileNetV3": (12, 10),
    }

    # Panel A: CPU-8T FPS vs MVTec-15 I-AUROC
    ax = axes[0]
    for mk, lbl, col, mark in specs:
        x_val = lat[mk]["cpu_8t_fps"]
        y_val = full["macro_summary"]["MVTec_All_15"][mk]["image_auroc"]
        mb = lat[mk]["bank_mb"]
        sz = 90 + mb * 12.0
        msize = sz * 1.65 if mark == "*" else sz
        ax.scatter(x_val, y_val, s=msize, c=col, marker=mark, edgecolors="#0F172A", linewidths=0.9, alpha=0.92, zorder=4)
        dx, dy = offsets_a[mk]
        ax.annotate(
            f"{lbl}\n({x_val:.1f} FPS, {y_val:.2f}%, {mb:.2f}MB)",
            xy=(x_val, y_val), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if "RI-SpecAD" in lbl else "normal",
            color="#065F46" if "RI-SpecAD" in lbl else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
            zorder=5,
        )

    pts_a = [(lat[m]["cpu_8t_fps"], full["macro_summary"]["MVTec_All_15"][m]["image_auroc"]) for m, *_ in specs]
    pareto_x, pareto_y = [], []
    best_y = -1.0
    for px, py in sorted(pts_a, key=lambda t: -t[0]):
        if py > best_y:
            pareto_x.append(px)
            pareto_y.append(py)
            best_y = py
    ax.plot(pareto_x, pareto_y, ls="--", color="#10B981", lw=1.4, alpha=0.85, label="Pareto Frontier", zorder=2)
    ax.set_xlim(0, 56)
    ax.set_ylim(86.2, 97.2)
    ax.set_xlabel("Idle CPU-8T Throughput (FPS, Higher is Better)", fontsize=9.3)
    ax.set_ylabel("MVTec-15 Mean Image-AUROC (%)", fontsize=9.3)
    ax.set_title("A. Multi-Core Edge Accuracy vs. Speed & Bank Size", fontsize=10.3, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="lower right")

    # Panel B: CPU-1T Single-Core Proxy FPS vs MVTec Textures-5 Pixel-AP
    ax = axes[1]
    for mk, lbl, col, mark in specs:
        x_val = lat[mk]["cpu_1t_fps"]
        y_val = full["macro_summary"]["MVTec_Textures_5"][mk]["pixel_ap"]
        mb = lat[mk]["bank_mb"]
        sz = 90 + mb * 12.0
        msize = sz * 1.65 if mark == "*" else sz
        ax.scatter(x_val, y_val, s=msize, c=col, marker=mark, edgecolors="#0F172A", linewidths=0.9, alpha=0.92, zorder=4)
        dx, dy = offsets_b[mk]
        ax.annotate(
            f"{lbl}\n({x_val:.1f} FPS, {y_val:.2f}%)",
            xy=(x_val, y_val), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if "RI-SpecAD" in lbl else "normal",
            color="#065F46" if "RI-SpecAD" in lbl else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
            zorder=5,
        )

    pts_b = [(lat[m]["cpu_1t_fps"], full["macro_summary"]["MVTec_Textures_5"][m]["pixel_ap"]) for m, *_ in specs]
    px_b, py_b = [], []
    best_y = -1.0
    for px, py in sorted(pts_b, key=lambda t: -t[0]):
        if py > best_y:
            px_b.append(px)
            py_b.append(py)
            best_y = py
    ax.plot(px_b, py_b, ls="--", color="#10B981", lw=1.4, alpha=0.85, label="Pareto Frontier", zorder=2)
    ax.set_xlim(-1.5, 40)
    ax.set_ylim(36.0, 58.0)
    ax.set_xlabel("Idle Single-Core CPU-1T Throughput (FPS)", fontsize=9.3)
    ax.set_ylabel("MVTec Textures-5 Mean Pixel-AP (%)", fontsize=9.3)
    ax.set_title("B. Single-Core Edge Texture Localization vs. Speed", fontsize=10.3, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.3, loc="lower right")

    plt.tight_layout()
    out = FIG_DIR / "Fig2_Accuracy_vs_Speed_Pareto.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


# ------------------------------------------------------------------
# Fig 3: Train-Only alpha_c Profile + Per-Cat Pixel-AP Gain + 200-Perm Y-Scrambling
# ------------------------------------------------------------------
def plot_fig3(full: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.5), dpi=300, gridspec_kw={"width_ratios": [0.78, 1.32, 1.05]})

    textures = ["mvtec/carpet", "mvtec/grid", "mvtec/leather", "mvtec/tile", "mvtec/wood"]
    objects = [
        "mvtec/bottle", "mvtec/cable", "mvtec/capsule", "mvtec/hazelnut", "mvtec/metal_nut",
        "mvtec/pill", "mvtec/screw", "mvtec/toothbrush", "mvtec/transistor", "mvtec/zipper",
    ]
    btads = ["btad/01", "btad/02", "btad/03"]
    ordered = textures + objects + btads

    alphas, deltas, sig_flags, labels_y = [], [], [], []
    for k in ordered:
        pc = full["per_category"][k]
        alphas.append(pc["train_only_params"]["alpha_r18"])
        d = pc["metrics"]["RI_SpecAD_v2_ResNet18"]["pixel_ap"] - pc["metrics"]["Edge_Base_ResNet18"]["pixel_ap"]
        p_val = pc["paired_bootstrap"]["RI_SpecAD_v2_ResNet18_vs_Edge_Base_ResNet18"]["delta_pixel_ap"]["p_two_sided"]
        deltas.append(d)
        sig_flags.append(p_val < 0.05)
        labels_y.append(k.replace("mvtec/", "MVTec: ").replace("btad/", "BTAD: "))

    y = np.arange(len(ordered))[::-1]

    # Panel A: Train-Only ANOVA Self-Gated alpha_c
    ax = axes[0]
    a_cols = ["#0D9488" if k in textures else ("#D97706" if "screw" in k else "#64748B") for k in ordered]
    ax.barh(y, alphas, color=a_cols, height=0.68, edgecolor="#1E293B", lw=0.5, alpha=0.9)
    for yi, al in zip(y, alphas):
        ax.text(al + 0.012, yi, f"{al:.3f}", va="center", ha="left", fontsize=7.2, color="#0F172A")
    ax.axhline(len(ordered) - len(textures) - 0.5, color="#64748B", ls="--", lw=1.0)
    ax.axhline(len(btads) - 0.5, color="#64748B", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_y, fontsize=8.2)
    ax.set_xlim(0.0, 0.47)
    ax.set_xlabel("Train-Only Weight  α_c = 0.60·S²_sp", fontsize=9.2)
    ax.set_title("A. Unsupervised ANOVA Self-Scaling", fontsize=10.2, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Per-category Pixel-AP delta (RI_SpecAD_v2 vs Edge_Base R18)
    ax = axes[1]
    colors = ["#1B9E77" if d >= 0 else "#D95F02" for d in deltas]
    ax.barh(y, deltas, color=colors, height=0.68, edgecolor="#1E293B", lw=0.6, alpha=0.9)
    ax.axvline(0.0, color="#334155", lw=1.1)
    ax.axhline(len(ordered) - len(textures) - 0.5, color="#64748B", ls="--", lw=1.0)
    ax.axhline(len(btads) - 0.5, color="#64748B", ls="--", lw=1.0)
    for yi, d, sig in zip(y, deltas, sig_flags):
        star = "*" if sig else ""
        ha = "left" if d >= 0 else "right"
        offset = 0.18 if d >= 0 else -0.18
        ax.text(d + offset, yi, f"{d:+.2f}%{star}", va="center", ha=ha, fontsize=7.5,
                fontweight="bold" if sig else "normal", color="#065F46" if d >= 0 else "#9A3412")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(-4.4, 13.8)
    ax.set_xlabel("Pixel-AP Gain: RI-SpecAD v2 (R18) − Edge Base (%)", fontsize=9.2)
    ax.set_title("B. Per-Category Pixel-AP Gain (* p < 0.05)", fontsize=10.2, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.text(13.5, len(ordered) - 4.0, "Textures-5\n(5/5 Wins)", ha="right", va="center", fontsize=7.8, fontweight="bold",
            color="#065F46", bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981"))
    ax.text(13.5, 8.0, "Objects-10\n(Auto-Damped)", ha="right", va="center", fontsize=7.8,
            color="#475569", bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8"))
    ax.text(13.5, 1.0, "BTAD-3\n(Industrial)", ha="right", va="center", fontsize=7.8,
            color="#475569", bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8"))

    # Panel C: Exact 200-permutation Y-scrambling distribution (R18)
    ax = axes[2]
    mv_cats = [
        "carpet", "grid", "leather", "tile", "wood",
        "bottle", "cable", "capsule", "hazelnut", "metal_nut",
        "pill", "screw", "toothbrush", "transistor", "zipper",
    ]
    y_arrays, s_arrays = [], []
    for c in mv_cats:
        d_cat = json.loads((CACHE_FULL_V2_DIR / f"mvtec__{c}.json").read_text(encoding="utf-8"))
        y_arrays.append(np.asarray(d_cat["y_true"], dtype=np.int64))
        s_arrays.append(np.asarray(d_cat["ri_r18_img_scores"], dtype=np.float64))

    rng = np.random.default_rng(42)
    perm_macros = np.empty(200, dtype=np.float64)
    for p_i in range(200):
        perm_macros[p_i] = np.mean([exact_auroc_np(rng.permutation(ya), sa) * 100.0 for ya, sa in zip(y_arrays, s_arrays)])

    ys_r18 = full["y_scrambling_200perm"]["MVTec_All_15_ResNet18"]
    ys_mb = full["y_scrambling_200perm"]["MVTec_All_15_MobileNetV3"]
    obs_val = ys_r18["observed_macro_auroc"]
    ax.hist(perm_macros, bins=16, color="#94A3B8", edgecolor="#334155", alpha=0.85, label="200 Label Permutations (Null)")
    ax.axvline(perm_macros.mean(), color="#475569", ls=":", lw=1.4, label=f"Null Mean ({ys_r18['null_mean']:.2f} ± {ys_r18['null_sd']:.2f}%)")
    ax.axvline(obs_val, color="#DC2626", ls="--", lw=2.2, label=f"Observed R18 ({obs_val:.2f}%)")

    w_v1 = full["wilcoxon_tests"]["Overall_18"]["RI_SpecAD_v2_ResNet18_vs_Pilot_v1_Cartesian_ResNet18"]["aupro_30"]
    w_mb = full["wilcoxon_tests"]["Overall_18"]["RI_SpecAD_v2_MobileNetV3_vs_Edge_Base_MobileNetV3"]["pixel_ap"]
    ax.text(
        0.51, 0.65,
        f"Permutation Audit (N = 200):\n"
        f"• R18: {ys_r18['n_null_ge_obs']}/200 ≥ obs, p={ys_r18['p_perm']:.4f}\n"
        f"• MNv3: {ys_mb['n_null_ge_obs']}/200 ≥ obs, p={ys_mb['p_perm']:.4f}\n"
        f"• Null Max = {ys_r18['null_max']:.2f}%\n\n"
        f"Wilcoxon Overall-18:\n"
        f"• R18 vs v1 PRO: {w_v1['mean_diff']:+.2f}%, p={w_v1['p_value']:.4f}\n"
        f"• MNv3 vs Base AP: {w_mb['mean_diff']:+.2f}%, p={w_mb['p_value']:.4f}",
        transform=ax.transAxes, ha="left", va="center", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFF5F5", ec="#EF4444", lw=0.9),
    )
    ax.set_xlim(43, 102)
    ax.set_ylim(0, 42)
    ax.set_xlabel("MVTec-15 Macro Image-AUROC (%)", fontsize=9.2)
    ax.set_ylabel("Permutation Frequency", fontsize=9.2)
    ax.set_title("C. Y-Scrambling Null & Wilcoxon Audit", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "Fig3_PerCategory_Delta_and_YScrambling.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


# ------------------------------------------------------------------
# Fig 4: LOOO Operator Fault Attribution + Mapping/Gamma Sensitivity
# ------------------------------------------------------------------
def plot_fig4(looo: dict, sens: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.6), dpi=300)

    # Panel A: LOOO Fault Attribution (Deltas vs Full_RI_SpecAD across Clean, Glare, Noise on Overall_18)
    ax = axes[0]
    looo_ops = [
        ("LOOO_No_Homomorphic", "−Homo"),
        ("LOOO_No_AnnularFFT", "−Annular FFT"),
        ("LOOO_No_PHOT", "−PHOT"),
        ("LOOO_No_StructureTensor", "−Struct. Tensor"),
        ("LOOO_No_ST_and_Lap", "−(ST + Lap)"),
    ]
    cond_cfg = [
        ("clean", "Clean ΔI-AUROC (%)", "#2B5C8F"),
        ("specular_glare", "Glare ΔI-AUROC (%)", "#D97706"),
        ("sensor_noise", "Noise ΔAUPRO (%)", "#1B9E77"),
    ]
    x = np.arange(len(looo_ops))
    w = 0.25
    for c_i, (ck, clbl, col) in enumerate(cond_cfg):
        met = "aupro_30" if ck == "sensor_noise" else "image_auroc"
        vals = [looo["looo_deltas_vs_full_ri"]["Overall_18"][ck][ok][met] for ok, _ in looo_ops]
        bars = ax.bar(x + (c_i - 1) * w, vals, w, label=clbl, color=col, alpha=0.92, edgecolor="#1E293B", lw=0.5)
        for bar, val in zip(bars, vals):
            y_txt = val + 0.14 if val >= 0 else val - 0.16
            va = "bottom" if val >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{val:+.2f}",
                    ha="center", va=va, fontsize=6.6, fontweight="bold",
                    color="#065F46" if val >= 0 else "#9A3412", rotation=90)

    ax.axhline(0.0, color="#0F172A", lw=1.0)
    ax.set_ylim(-8.3, 4.4)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in looo_ops], fontsize=8.3)
    ax.set_ylabel("Change When Operator Removed (Overall-18, %)", fontsize=9.2)
    ax.set_title("A. Leave-One-Operator-Out (LOOO) Fault Attribution", fontsize=10.3, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.7, loc="lower right", frameon=True)
    ax.text(
        0.02, 0.96,
        "Positive Δ = removing operator HELPS → ST+Lap causes glare/noise drop\n"
        "Negative Δ = removing operator HURTS → Homo & PHOT are essential",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#94A3B8"),
    )

    # Panel B: Transparent Mapping (Fixed vs Linear 0.50*S_sp vs Quad 0.60*S_sp^2) & Gamma Sensitivity
    ax = axes[1]
    cand_models = [
        ("Edge_Base_ResNet18", "Edge\nBase"),
        ("Minimal_Fixed_ENPHOT_g4", "Fixed\n0.25 (γ=4)"),
        ("Minimal_Adapt_Lin050_ENPHOT_g4", "Lin 0.50\n(γ=4)"),
        ("Minimal_Adapt_Lin050_ENPHOT_g16", "Lin 0.50\n(γ=16)"),
        ("Minimal_Adapt_SpStat_StdPHOT", "Quad 0.60\n(Std, γ=0)"),
        ("Minimal_Adapt_SpStat_ENPHOT_g4", "Quad 0.60*\n(γ=4, Locked)"),
        ("Minimal_Adapt_SpStat_ENPHOT_g16", "Quad 0.60\n(γ=16)"),
    ]
    xc = np.arange(len(cand_models))
    cl_i = [sens["macro_summary"]["Overall_18"]["clean"][m]["image_auroc"] for m, _ in cand_models]
    gl_i = [sens["macro_summary"]["Overall_18"]["specular_glare"][m]["image_auroc"] for m, _ in cand_models]
    ns_i = [sens["macro_summary"]["Overall_18"]["sensor_noise"][m]["image_auroc"] for m, _ in cand_models]

    ax.plot(xc, cl_i, "-o", color="#2B5C8F", lw=2.0, ms=6.0, label="Clean I-AUROC (%)")
    ax.plot(xc, gl_i, "-s", color="#D97706", lw=2.0, ms=6.0, label="Specular Glare I-AUROC (%)")
    ax.plot(xc, ns_i, "-^", color="#1B9E77", lw=2.0, ms=6.0, label="Sensor Noise I-AUROC (%)")

    # Highlight locked config
    ax.axvspan(5 - 0.35, 5 + 0.35, color="#ECFDF5", alpha=0.9, zorder=0)
    ax.axvline(5, color="#059669", ls=":", lw=1.4, zorder=1)
    for idx_v, (yv1, yv2, yv3) in enumerate(zip(cl_i, gl_i, ns_i)):
        if idx_v in (0, 2, 5):
            ax.text(idx_v, yv1 + 0.65, f"{yv1:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1E3A8A")
            ax.text(idx_v, yv2 + 0.65, f"{yv2:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#9A3412")
            ax.text(idx_v, yv3 - 0.85, f"{yv3:.2f}", ha="center", va="top", fontsize=7.1, fontweight="bold", color="#065F46")

    ax.set_ylim(74.0, 98.2)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in cand_models], fontsize=7.5)
    ax.set_ylabel("Overall-18 Mean Image-AUROC (%)", fontsize=9.2)
    ax.set_title("B. Stationarity Mapping & EN-PHOT γ Sensitivity (No ST+Lap)", fontsize=10.3, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "Fig4_Modular_Ablation_and_Alpha_Sweep.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


# ------------------------------------------------------------------
# Fig 5: Few-Shot Scaling (1, 2, 4, Full) + Optical Stress Test (3 Panels)
# ------------------------------------------------------------------
def plot_fig5(full: dict, rob: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.3), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.0, 1.40]})

    k_labels = ["1-shot", "2-shot", "4-shot"]
    xk = np.arange(len(k_labels))
    fs_models = [
        ("Edge_Base_ResNet18", "Edge Base (R18)", "#64748B", "--s"),
        ("RI_SpecAD_v2_ResNet18", "RI-SpecAD v2 (R18)", "#2B5C8F", "-o"),
        ("Edge_Base_ResNet18_RotAug", "Edge Base + RotAug", "#F59E0B", "--^"),
        ("RI_SpecAD_v2_ResNet18_RotAug", "RI-SpecAD v2 + RotAug", "#1B9E77", "-D"),
    ]

    for ax_sub, met_prefix, ylabel_str, title_str in [
        (axes[0], "pixel_ap", "MVTec-15 Pixel-AP (%)", "A. Few-Shot Localization Scaling (Pixel-AP)"),
        (axes[1], "aupro_30", "MVTec-15 AUPRO@30% (%)", "B. Few-Shot Region Overlap (AUPRO@30%)"),
    ]:
        for mk, lbl, col, fmt in fs_models:
            means, sds = [], []
            for kl in k_labels:
                rec = rob["fewshot_summary"]["MVTec_All_15"][kl][mk]
                means.append(rec[f"{met_prefix}_mean"])
                sds.append(rec[f"{met_prefix}_sd"])
            ax_sub.errorbar(xk, means, yerr=sds, fmt=fmt, color=col, lw=1.9, ms=5.5, capsize=3.5, label=lbl)

        full_ref = full["macro_summary"]["MVTec_All_15"]["RI_SpecAD_v2_ResNet18"][met_prefix]
        ax_sub.axhline(full_ref, color="#065F46", ls=":", lw=1.4, label=f"Full-Shot v2 ({full_ref:.2f}%)")
        ax_sub.set_xticks(xk)
        ax_sub.set_xticklabels(k_labels, fontsize=9.0)
        ax_sub.set_xlim(-0.25, 2.25)
        ax_sub.set_ylabel(ylabel_str, fontsize=9.3)
        ax_sub.set_title(title_str, fontsize=10.2, fontweight="bold")
        ax_sub.grid(True, alpha=0.25)
        ax_sub.legend(fontsize=7.3, loc="lower right", frameon=True)

    # Panel C: Optical Degradation Stress Test (Overall-18 I-AUROC)
    ax = axes[2]
    conds = ["clean", "inplane_rot90", "defocus_blur", "sensor_noise", "specular_glare"]
    c_lbls = ["Clean", "Rot90", "Defocus\nBlur", "Sensor\nNoise", "Specular\nGlare"]
    rmodels = [
        ("Edge_Base_ResNet18", "Edge Base R18", "#2B5C8F"),
        ("Ablation_With_ST_Lap_ResNet18", "With ST+Lap R18", "#D97706"),
        ("RI_SpecAD_v2_ResNet18", "RI-SpecAD v2 R18", "#0EA5E9"),
        ("RI_SpecAD_v2_ResNet18_RotAug", "RI-SpecAD v2 + RotAug", "#1B9E77"),
    ]
    xc = np.arange(len(conds))
    wc = 0.20
    for m_i, (mk, lbl, col) in enumerate(rmodels):
        vals = [rob["robustness_macro"]["Overall_18"][c][mk]["image_auroc"] for c in conds]
        bars = ax.bar(xc + (m_i - 1.5) * wc, vals, wc, label=lbl, color=col, alpha=0.92)
        if mk in ("Edge_Base_ResNet18", "Ablation_With_ST_Lap_ResNet18", "RI_SpecAD_v2_ResNet18", "RI_SpecAD_v2_ResNet18_RotAug"):
            check_idx = [1] if mk == "RI_SpecAD_v2_ResNet18_RotAug" else ([1, 4] if mk == "Edge_Base_ResNet18" else [4])
            for bi in check_idx:
                ax.text(bars[bi].get_x() + bars[bi].get_width() / 2, vals[bi] + 0.7, f"{vals[bi]:.1f}",
                        ha="center", va="bottom", fontsize=6.6, fontweight="bold",
                        color="#0F172A", rotation=90)

    rot_v2 = rob["robustness_macro"]["Overall_18"]["inplane_rot90"]["RI_SpecAD_v2_ResNet18_RotAug"]["image_auroc"]
    ax.annotate(
        "+14.41% vs Base\n(p = 0.0013)",
        xy=(1 + 1.5 * wc, rot_v2 + 3.8),
        xytext=(2.15, 96.8),
        fontsize=7.8, fontweight="bold", color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#10B981", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981"),
    )
    ax.set_ylim(68, 108)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=8.5)
    ax.set_ylabel("Overall-18 Mean Image-AUROC (%)", fontsize=9.3)
    ax.set_title("C. Optical Stress Test (Clean Bank, 18 Categories)", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper right", ncol=2, frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "Fig5_FewShot_and_Optical_Robustness.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


# ------------------------------------------------------------------
# Fig 6: Qualitative Anomaly Heatmaps & Optical Feature Visualization
# ------------------------------------------------------------------
def plot_fig6() -> None:
    z = np.load(QUAL_NPZ)
    keys = [str(k) for k in z["keys"]]
    pretty = {
        "mvtec__grid": "MVTec: grid\n(contamination)",
        "mvtec__tile": "MVTec: tile\n(oil stain)",
        "mvtec__metal_nut": "MVTec: metal_nut\n(scratch)",
        "mvtec__screw": "MVTec: screw\n(scratch_neck)",
        "btad__01": "BTAD: 01\n(defect ko)",
        "btad__02": "BTAD: 02\n(defect ko)",
    }
    col_titles = [
        "Input RGB",
        "Ground Truth",
        "Homomorphic R(x,y)",
        "EN-PHOT Map",
        "Edge Base (R18)",
        "RI-SpecAD v2 (R18)",
    ]

    fig, axes = plt.subplots(len(keys), 6, figsize=(13.6, 13.2), dpi=300)
    for r_i, k in enumerate(keys):
        rgb = np.clip(z[f"{k}__rgb"], 0.0, 1.0)
        gt = z[f"{k}__gt"]
        refl = z[f"{k}__homo_refl"]
        ephot = z[f"{k}__en_phot_map"]
        m_base = z[f"{k}__map_base_r18"]
        m_ri = z[f"{k}__map_rispecad_v2"]

        vmin_s = float(min(np.percentile(m_base, 2), np.percentile(m_ri, 2)))
        vmax_s = float(max(np.percentile(m_base, 99.6), np.percentile(m_ri, 99.6))) + 1e-6

        ax_r = axes[r_i]
        ax_r[0].imshow(rgb)
        ax_r[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        ax_r[2].imshow(refl, cmap="RdBu_r", vmin=np.percentile(refl, 2), vmax=np.percentile(refl, 98))
        ax_r[3].imshow(ephot, cmap="viridis", vmin=np.percentile(ephot, 2), vmax=np.percentile(ephot, 99))
        ax_r[4].imshow(m_base, cmap="inferno", vmin=vmin_s, vmax=vmax_s)
        ax_r[4].contour(gt, levels=[0.5], colors="#22D3EE", linewidths=0.9)
        ax_r[5].imshow(m_ri, cmap="inferno", vmin=vmin_s, vmax=vmax_s)
        ax_r[5].contour(gt, levels=[0.5], colors="#22D3EE", linewidths=0.9)

        ax_r[0].set_ylabel(pretty.get(k, k), fontsize=8.8, fontweight="bold", rotation=0, labelpad=48, va="center")
        for c_i in range(6):
            ax_r[c_i].set_xticks([])
            ax_r[c_i].set_yticks([])
            if r_i == 0:
                ax_r[c_i].set_title(col_titles[c_i], fontsize=9.8, fontweight="bold", pad=6)

    fig.suptitle(
        "Qualitative Optical Decomposition & Defect Localization (Cyan Contour = Ground Truth)",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0.06, 0.0, 1.0, 0.982], h_pad=0.6, w_pad=0.5)
    out = FIG_DIR / "Fig6_Qualitative_Optical_Heatmaps.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}", flush=True)


def main() -> None:
    set_pub_style()
    audit = load_json("invariance_and_leakage_audit.json")
    full = load_json("full_benchmark_v2_mvtec15_btad3.json")
    looo = load_json("prevalidation_looo_and_hypotheses.json")
    sens = load_json("sensitivity_alpha_mapping.json")
    rob = load_json("robustness_fewshot_latency_v2.json")

    plot_fig1(audit, full)
    plot_fig2(full, rob)
    plot_fig3(full)
    plot_fig4(looo, sens)
    plot_fig5(full, rob)
    plot_fig6()
    print("\n[DONE] All 6 upgraded Phase 3 300-DPI figures generated successfully.")


if __name__ == "__main__":
    main()
