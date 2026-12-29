from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    build_image_histograms,
    combine_spatial_optical,
    compute_aupro_30,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_freq_v1_cartesian,
    extract_optical_freq_v2_ri,
    fit_predict_padim,
    load_ad_category,
    paired_bootstrap_ad,
    sample_patches_and_coreset,
    score_images,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "full_bench_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill", "screw", "toothbrush", "transistor", "zipper"]
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)] + [("btad", c) for c in BTAD_CATS]

SEEDS = [42, 100, 2026]
ALPHA_FREQ = 0.25

MODELS_ORDER = [
    "Heavy_PatchCore_WRN50",
    "Heavy_RISpecAD_WRN50",
    "PaDiM_ResNet18",
    "Edge_Base_ResNet18",
    "Pilot_v1_Cartesian_ResNet18",
    "RI_SpecAD_ResNet18",
    "Edge_Base_MobileNetV3",
    "RI_SpecAD_MobileNetV3",
]

BOOT_PAIRS = [
    ("Edge_Base_ResNet18", "RI_SpecAD_ResNet18"),
    ("Pilot_v1_Cartesian_ResNet18", "RI_SpecAD_ResNet18"),
    ("Edge_Base_MobileNetV3", "RI_SpecAD_MobileNetV3"),
    ("Heavy_PatchCore_WRN50", "Heavy_RISpecAD_WRN50"),
]


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


def eval_patchcore_variant(
    tr_f_cpu: torch.Tensor,
    te_f_cpu: torch.Tensor,
    masks: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    seed: int = 42,
    need_hist: bool = True,
) -> dict:
    bank = sample_patches_and_coreset(tr_f_cpu, target_n=2048, seed=seed, device=device)
    bank_mb = float(bank.numel() * 4 / 1048576.0)
    img_s, maps = score_images(te_f_cpu, bank, device)
    i_auc = exact_auroc_np(labels, img_s) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    res = {
        "image_auroc": round(i_auc, 2),
        "pixel_auroc": round(p_auc * 100.0, 2),
        "pixel_ap": round(p_ap * 100.0, 2),
        "aupro_30": round(aupro, 2),
        "bank_mb": round(bank_mb, 3),
        "_img_s": img_s,
    }
    if need_hist:
        ph, nh = build_image_histograms(masks, maps)
        res["_pos_h"] = ph
        res["_neg_h"] = nh
    del bank, maps
    return res


def process_one_category(dataset: str, cat: str, backbones: dict, device: torch.device) -> dict:
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks = mk.numpy()

    # Evaluate WRN50 variants first and free immediately to keep host RAM < 8 GB on large categories (e.g. btad/03)
    opt_v2_tr = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), tr, device)
    opt_v2_te = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), te, device)
    sp_wrn_tr = batched_extract(backbones["wide_resnet50"], tr, device)
    sp_wrn_te = batched_extract(backbones["wide_resnet50"], te, device)

    metrics = {}
    outputs = {}
    out_hw = eval_patchcore_variant(sp_wrn_tr, sp_wrn_te, masks, lb, device, seed=42, need_hist=True)
    metrics["Heavy_PatchCore_WRN50"] = {k: v for k, v in out_hw.items() if not k.startswith("_")}
    outputs["Heavy_PatchCore_WRN50"] = out_hw

    hw_ri_tr = combine_spatial_optical(sp_wrn_tr, opt_v2_tr, ALPHA_FREQ)
    hw_ri_te = combine_spatial_optical(sp_wrn_te, opt_v2_te, ALPHA_FREQ)
    out_hri = eval_patchcore_variant(hw_ri_tr, hw_ri_te, masks, lb, device, seed=42, need_hist=True)
    metrics["Heavy_RISpecAD_WRN50"] = {k: v for k, v in out_hri.items() if not k.startswith("_")}
    outputs["Heavy_RISpecAD_WRN50"] = out_hri
    del sp_wrn_tr, sp_wrn_te, hw_ri_tr, hw_ri_te

    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    sp_r18_te = batched_extract(backbones["resnet18"], te, device)
    sp_mb_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    sp_mb_te = batched_extract(backbones["mobilenet_v3"], te, device)
    opt_v1_tr = batched_extract(lambda x: extract_optical_freq_v1_cartesian(x, (32, 32)), tr, device)
    opt_v1_te = batched_extract(lambda x: extract_optical_freq_v1_cartesian(x, (32, 32)), te, device)

    model_feats = {
        "Edge_Base_ResNet18": (sp_r18_tr, sp_r18_te),
        "Pilot_v1_Cartesian_ResNet18": (
            combine_spatial_optical(sp_r18_tr, opt_v1_tr, ALPHA_FREQ),
            combine_spatial_optical(sp_r18_te, opt_v1_te, ALPHA_FREQ),
        ),
        "RI_SpecAD_ResNet18": (
            combine_spatial_optical(sp_r18_tr, opt_v2_tr, ALPHA_FREQ),
            combine_spatial_optical(sp_r18_te, opt_v2_te, ALPHA_FREQ),
        ),
        "Edge_Base_MobileNetV3": (sp_mb_tr, sp_mb_te),
        "RI_SpecAD_MobileNetV3": (
            combine_spatial_optical(sp_mb_tr, opt_v2_tr, ALPHA_FREQ),
            combine_spatial_optical(sp_mb_te, opt_v2_te, ALPHA_FREQ),
        ),
    }

    for m_name in MODELS_ORDER:
        if m_name in metrics:
            continue
        if m_name == "PaDiM_ResNet18":
            img_s, maps = fit_predict_padim(sp_r18_tr, sp_r18_te, device, d_sub=100, ridge=0.01, seed=42)
            i_auc = exact_auroc_np(lb, img_s) * 100.0
            p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
            aupro = compute_aupro_30(masks, maps, device) * 100.0
            metrics[m_name] = {
                "image_auroc": round(i_auc, 2),
                "pixel_auroc": round(p_auc * 100.0, 2),
                "pixel_ap": round(p_ap * 100.0, 2),
                "aupro_30": round(aupro, 2),
                "bank_mb": round(float(32 * 32 * (100 + 100 * 100) * 4 / 1048576.0), 3),
            }
            del maps
            continue

        tr_f, te_f = model_feats[m_name]
        need_hist = any(m_name in pair for pair in BOOT_PAIRS)
        out = eval_patchcore_variant(tr_f, te_f, masks, lb, device, seed=42, need_hist=need_hist)
        metrics[m_name] = {k: v for k, v in out.items() if not k.startswith("_")}
        if need_hist:
            outputs[m_name] = out

    # 3-seed Coreset stability for Edge_Base_ResNet18 vs RI_SpecAD_ResNet18
    seed_stability = {}
    for m_stab in ["Edge_Base_ResNet18", "RI_SpecAD_ResNet18"]:
        tr_f, te_f = model_feats[m_stab]
        runs = []
        for sd in SEEDS:
            if sd == 42:
                r = metrics[m_stab]
                runs.append([r["image_auroc"], r["pixel_auroc"], r["pixel_ap"], r["aupro_30"]])
            else:
                o = eval_patchcore_variant(tr_f, te_f, masks, lb, device, seed=sd, need_hist=False)
                runs.append([o["image_auroc"], o["pixel_auroc"], o["pixel_ap"], o["aupro_30"]])
        arr = np.array(runs, dtype=np.float64)
        seed_stability[m_stab] = {
            "image_auroc_mean": round(float(arr[:, 0].mean()), 2),
            "image_auroc_sd": round(float(arr[:, 0].std(ddof=1)), 2),
            "pixel_ap_mean": round(float(arr[:, 2].mean()), 2),
            "pixel_ap_sd": round(float(arr[:, 2].std(ddof=1)), 2),
            "aupro_30_mean": round(float(arr[:, 3].mean()), 2),
            "aupro_30_sd": round(float(arr[:, 3].std(ddof=1)), 2),
        }

    # Per-category 2,000-resample paired cluster bootstrap
    boots = {}
    for base_m, prop_m in BOOT_PAIRS:
        boots[f"{prop_m}_vs_{base_m}"] = paired_bootstrap_ad(
            lb,
            outputs[base_m]["_img_s"],
            outputs[prop_m]["_img_s"],
            outputs[base_m]["_pos_h"],
            outputs[base_m]["_neg_h"],
            outputs[prop_m]["_pos_h"],
            outputs[prop_m]["_neg_h"],
            n_boot=2000,
            seed=42,
        )

    rec = {
        "dataset": dataset,
        "category": cat,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_anom": int(lb.sum()),
        "metrics": metrics,
        "seed_stability": seed_stability,
        "paired_bootstrap": boots,
        "y_true": lb.tolist(),
        "ri_r18_img_scores": [round(float(v), 6) for v in outputs["RI_SpecAD_ResNet18"]["_img_s"]],
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    r_base = metrics["Edge_Base_ResNet18"]
    r_ri = metrics["RI_SpecAD_ResNet18"]
    print(
        f"  [{cat_key:16s}] Base(R18) I/P-AP/PRO={r_base['image_auroc']:5.2f}/{r_base['pixel_ap']:5.2f}/{r_base['aupro_30']:5.2f} "
        f"-> RI-SpecAD={r_ri['image_auroc']:5.2f}/{r_ri['pixel_ap']:5.2f}/{r_ri['aupro_30']:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks, model_feats, outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Phase 2 Full Benchmark (MVTec-15 + BTAD-3) on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    backbones = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    per_cat = {}
    for ds, cat in ALL_ITEMS:
        per_cat[f"{ds}/{cat}"] = process_one_category(ds, cat, backbones, device)

    # Macro summaries across subgroups
    groups = {
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "MVTec_All_15": [f"mvtec/{c}" for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
    }

    macro_summary = {}
    for g_name, keys in groups.items():
        macro_summary[g_name] = {}
        for m_name in MODELS_ORDER:
            macro_summary[g_name][m_name] = {
                "image_auroc": round(float(np.mean([per_cat[k]["metrics"][m_name]["image_auroc"] for k in keys])), 2),
                "pixel_auroc": round(float(np.mean([per_cat[k]["metrics"][m_name]["pixel_auroc"] for k in keys])), 2),
                "pixel_ap": round(float(np.mean([per_cat[k]["metrics"][m_name]["pixel_ap"] for k in keys])), 2),
                "aupro_30": round(float(np.mean([per_cat[k]["metrics"][m_name]["aupro_30"] for k in keys])), 2),
                "bank_mb": round(float(np.mean([per_cat[k]["metrics"][m_name]["bank_mb"] for k in keys])), 2),
            }

    # 3-seed stability macro across MVTec-15 & Overall-18
    stability_macro = {}
    for g_name in ["MVTec_All_15", "BTAD_All_3", "Overall_18"]:
        keys = groups[g_name]
        stability_macro[g_name] = {}
        for m_stab in ["Edge_Base_ResNet18", "RI_SpecAD_ResNet18"]:
            stability_macro[g_name][m_stab] = {
                met: round(float(np.mean([per_cat[k]["seed_stability"][m_stab][met] for k in keys])), 2)
                for met in ["image_auroc_mean", "image_auroc_sd", "pixel_ap_mean", "pixel_ap_sd", "aupro_30_mean", "aupro_30_sd"]
            }

    # Paired Wilcoxon signed-rank across all 18 categories
    wilcoxon_tests = {}
    all_keys = groups["Overall_18"]
    for base_m in ["Edge_Base_ResNet18", "Pilot_v1_Cartesian_ResNet18"]:
        comp_key = f"RI_SpecAD_ResNet18_vs_{base_m}"
        wilcoxon_tests[comp_key] = {}
        for met in ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]:
            a = np.array([per_cat[k]["metrics"][base_m][met] for k in all_keys], dtype=np.float64)
            b = np.array([per_cat[k]["metrics"]["RI_SpecAD_ResNet18"][met] for k in all_keys], dtype=np.float64)
            diff = b - a
            nonzero = diff[diff != 0.0]
            if len(nonzero) > 0:
                stat, p_val = wilcoxon(nonzero, alternative="two-sided")
            else:
                stat, p_val = 0.0, 1.0
            wilcoxon_tests[comp_key][met] = {
                "mean_diff": round(float(diff.mean()), 3),
                "wins_losses_ties": [int((diff > 0).sum()), int((diff < 0).sum()), int((diff == 0).sum())],
                "wilcoxon_stat": float(stat),
                "p_two_sided": round(float(p_val), 5),
            }

    # 200-permutation Y-scrambling on MVTec-15 (RI_SpecAD_ResNet18)
    rng = np.random.default_rng(42)
    mv_keys = groups["MVTec_All_15"]
    obs_macro_iauc = macro_summary["MVTec_All_15"]["RI_SpecAD_ResNet18"]["image_auroc"]
    perm_macros = np.empty(200, dtype=np.float64)
    y_arrays = [np.asarray(per_cat[k]["y_true"], dtype=np.int64) for k in mv_keys]
    s_arrays = [np.asarray(per_cat[k]["ri_r18_img_scores"], dtype=np.float64) for k in mv_keys]
    for p_i in range(200):
        cat_aucs = [exact_auroc_np(rng.permutation(y_a), s_a) * 100.0 for y_a, s_a in zip(y_arrays, s_arrays)]
        perm_macros[p_i] = float(np.mean(cat_aucs))
    n_ge = int((perm_macros >= obs_macro_iauc).sum())
    y_scrambling = {
        "n_perms": 200,
        "observed_mvtec15_image_auroc": obs_macro_iauc,
        "null_mean": round(float(perm_macros.mean()), 2),
        "null_sd": round(float(perm_macros.std(ddof=1)), 2),
        "null_max": round(float(perm_macros.max()), 2),
        "count_ge_observed": n_ge,
        "empirical_p": round((n_ge + 1) / 201.0, 4),
    }

    # Strip large raw score arrays before saving final compact JSON
    per_cat_clean = {}
    for k, v in per_cat.items():
        per_cat_clean[k] = {kk: vv for kk, vv in v.items() if kk not in ("y_true", "ri_r18_img_scores")}

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "alpha_freq": ALPHA_FREQ,
        "models": MODELS_ORDER,
        "macro_summary": macro_summary,
        "seed_stability_macro": stability_macro,
        "wilcoxon_18cat": wilcoxon_tests,
        "y_scrambling_mvtec15": y_scrambling,
        "per_category": per_cat_clean,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = RESULTS_DIR / "full_benchmark_mvtec15_btad3.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Macro Summary (Overall 18 Categories) ===")
    for m in MODELS_ORDER:
        r = macro_summary["Overall_18"][m]
        print(f"  {m:30s} | I-AUC={r['image_auroc']:6.2f}% | P-AUC={r['pixel_auroc']:6.2f}% | P-AP={r['pixel_ap']:6.2f}% | AUPRO={r['aupro_30']:6.2f}% | Bank={r['bank_mb']}MB")
    print("Wilcoxon RI_SpecAD vs Edge_Base_R18:", wilcoxon_tests["RI_SpecAD_ResNet18_vs_Edge_Base_ResNet18"])
    print("Y-scrambling:", y_scrambling)
    print(f"[DONE] Saved {out_path} (Peak VRAM={out['peak_vram_mb']} MB, elapsed={out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
