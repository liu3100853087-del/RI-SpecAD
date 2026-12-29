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
    compute_adaptive_alpha,
    compute_aupro_30,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_freq_v1_cartesian,
    extract_optical_freq_v2_ri,
    extract_optical_minimal_enphot,
    fit_predict_padim,
    load_ad_category,
    paired_bootstrap_ad,
    sample_patches_and_coreset,
    score_images,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "full_bench_v2_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)] + [("btad", c) for c in BTAD_CATS]

SEEDS = [42, 100, 2026]
ALPHA_LEGACY = 0.25
GAMMA_ENPHOT = 4.0

MODELS_ORDER = [
    "Heavy_PatchCore_WRN50",
    "Heavy_RISpecAD_v2_WRN50",
    "PaDiM_ResNet18",
    "Edge_Base_ResNet18",
    "Pilot_v1_Cartesian_ResNet18",
    "Ablation_With_ST_Lap_ResNet18",
    "RI_SpecAD_v2_ResNet18",
    "Edge_Base_MobileNetV3",
    "RI_SpecAD_v2_MobileNetV3",
]

BOOT_PAIRS = [
    ("Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18"),
    ("Pilot_v1_Cartesian_ResNet18", "RI_SpecAD_v2_ResNet18"),
    ("Ablation_With_ST_Lap_ResNet18", "RI_SpecAD_v2_ResNet18"),
    ("Edge_Base_MobileNetV3", "RI_SpecAD_v2_MobileNetV3"),
    ("Heavy_PatchCore_WRN50", "Heavy_RISpecAD_v2_WRN50"),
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
        "bank_mb": round(bank_mb, 4),
        "_img_s": img_s,
    }
    if need_hist:
        ph, nh = build_image_histograms(masks, maps)
        res["_pos_h"] = ph
        res["_neg_h"] = nh
    del bank, maps
    return res


def safe_wilcoxon(vals_b: list[float], vals_a: list[float]) -> dict:
    diff = np.array(vals_b, dtype=np.float64) - np.array(vals_a, dtype=np.float64)
    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    losses = int(np.sum(diff < -1e-9))
    if np.allclose(diff, 0.0):
        p = 1.0
    else:
        try:
            _, p = wilcoxon(vals_b, vals_a, zero_method="wilcox", alternative="two-sided")
            p = float(p)
        except Exception:
            p = 1.0
    return {
        "mean_diff": round(float(diff.mean()), 3),
        "p_value": round(p, 5),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def y_scrambling_test(per_cat: dict, cat_keys: list[str], score_field: str, n_perm: int = 200, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    real_aucs = [exact_auroc_np(np.array(per_cat[k]["y_true"]), np.array(per_cat[k][score_field])) * 100.0 for k in cat_keys]
    obs_macro = float(np.mean(real_aucs))
    null_macros = []
    for _ in range(n_perm):
        perm_aucs = []
        for k in cat_keys:
            y = np.array(per_cat[k]["y_true"])
            s = np.array(per_cat[k][score_field])
            perm_aucs.append(exact_auroc_np(rng.permutation(y), s) * 100.0)
        null_macros.append(float(np.mean(perm_aucs)))
    null_arr = np.array(null_macros, dtype=np.float64)
    n_ge = int(np.sum(null_arr >= obs_macro))
    p_perm = float((n_ge + 1.0) / (n_perm + 1.0))
    return {
        "n_permutations": n_perm,
        "observed_macro_auroc": round(obs_macro, 2),
        "null_mean": round(float(null_arr.mean()), 2),
        "null_sd": round(float(null_arr.std(ddof=1)), 2),
        "null_max": round(float(null_arr.max()), 2),
        "n_null_ge_obs": n_ge,
        "p_perm": round(p_perm, 5),
    }


def process_one_category(dataset: str, cat: str, backbones: dict, device: torch.device) -> dict:
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks = mk.numpy()

    # Train-only noise baseline & official 8-d EN-PHOT optical grid
    sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
    opt_v2_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr, device,
    )
    opt_v2_te = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        te, device,
    )

    metrics = {}
    outputs = {}

    # 1 & 2. Evaluate WRN50 first and release immediately (memory safety on btad/03)
    sp_wrn_tr = batched_extract(backbones["wide_resnet50"], tr, device)
    sp_wrn_te = batched_extract(backbones["wide_resnet50"], te, device)
    s_sp_wrn, alpha_wrn = compute_adaptive_alpha(sp_wrn_tr, mode="quad_060")

    out_hw = eval_patchcore_variant(sp_wrn_tr, sp_wrn_te, masks, lb, device, seed=42, need_hist=True)
    metrics["Heavy_PatchCore_WRN50"] = {k: v for k, v in out_hw.items() if not k.startswith("_")}
    outputs["Heavy_PatchCore_WRN50"] = out_hw

    hw_ri_tr = combine_spatial_optical(sp_wrn_tr, opt_v2_tr, alpha_wrn)
    hw_ri_te = combine_spatial_optical(sp_wrn_te, opt_v2_te, alpha_wrn)
    out_hri = eval_patchcore_variant(hw_ri_tr, hw_ri_te, masks, lb, device, seed=42, need_hist=True)
    metrics["Heavy_RISpecAD_v2_WRN50"] = {k: v for k, v in out_hri.items() if not k.startswith("_")}
    outputs["Heavy_RISpecAD_v2_WRN50"] = out_hri
    del sp_wrn_tr, sp_wrn_te, hw_ri_tr, hw_ri_te

    # 3-9. Extract ResNet18, MobileNetV3, Pilot v1, and Legacy ST+Lap
    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    sp_r18_te = batched_extract(backbones["resnet18"], te, device)
    s_sp_r18, alpha_r18 = compute_adaptive_alpha(sp_r18_tr, mode="quad_060")

    sp_mb_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    sp_mb_te = batched_extract(backbones["mobilenet_v3"], te, device)
    s_sp_mb, alpha_mb = compute_adaptive_alpha(sp_mb_tr, mode="quad_060")

    opt_v1_tr = batched_extract(lambda x: extract_optical_freq_v1_cartesian(x, (32, 32)), tr, device)
    opt_v1_te = batched_extract(lambda x: extract_optical_freq_v1_cartesian(x, (32, 32)), te, device)
    opt_stlap_tr = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), tr, device)
    opt_stlap_te = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), te, device)

    model_feats = {
        "Edge_Base_ResNet18": (sp_r18_tr, sp_r18_te),
        "Pilot_v1_Cartesian_ResNet18": (
            combine_spatial_optical(sp_r18_tr, opt_v1_tr, ALPHA_LEGACY),
            combine_spatial_optical(sp_r18_te, opt_v1_te, ALPHA_LEGACY),
        ),
        "Ablation_With_ST_Lap_ResNet18": (
            combine_spatial_optical(sp_r18_tr, opt_stlap_tr, ALPHA_LEGACY),
            combine_spatial_optical(sp_r18_te, opt_stlap_te, ALPHA_LEGACY),
        ),
        "RI_SpecAD_v2_ResNet18": (
            combine_spatial_optical(sp_r18_tr, opt_v2_tr, alpha_r18),
            combine_spatial_optical(sp_r18_te, opt_v2_te, alpha_r18),
        ),
        "Edge_Base_MobileNetV3": (sp_mb_tr, sp_mb_te),
        "RI_SpecAD_v2_MobileNetV3": (
            combine_spatial_optical(sp_mb_tr, opt_v2_tr, alpha_mb),
            combine_spatial_optical(sp_mb_te, opt_v2_te, alpha_mb),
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
                "bank_mb": round(float(32 * 32 * (100 + 100 * 100) * 4 / 1048576.0), 4),
            }
            del maps
            continue

        tr_f, te_f = model_feats[m_name]
        need_hist = any(m_name in pair for pair in BOOT_PAIRS)
        out = eval_patchcore_variant(tr_f, te_f, masks, lb, device, seed=42, need_hist=need_hist)
        metrics[m_name] = {k: v for k, v in out.items() if not k.startswith("_")}
        if need_hist:
            outputs[m_name] = out

    # 3-Seed Coreset Stability across ALL 4 Edge Models
    seed_stability = {}
    for m_stab in ["Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18", "Edge_Base_MobileNetV3", "RI_SpecAD_v2_MobileNetV3"]:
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
        "train_only_params": {
            "sigma_base_c": round(sigma_base_c, 6),
            "S_sp_r18": round(s_sp_r18, 5),
            "alpha_r18": round(alpha_r18, 5),
            "S_sp_mb": round(s_sp_mb, 5),
            "alpha_mb": round(alpha_mb, 5),
            "S_sp_wrn": round(s_sp_wrn, 5),
            "alpha_wrn": round(alpha_wrn, 5),
        },
        "metrics": metrics,
        "seed_stability": seed_stability,
        "paired_bootstrap": boots,
        "y_true": lb.tolist(),
        "ri_r18_img_scores": [round(float(v), 6) for v in outputs["RI_SpecAD_v2_ResNet18"]["_img_s"]],
        "ri_mb_img_scores": [round(float(v), 6) for v in outputs["RI_SpecAD_v2_MobileNetV3"]["_img_s"]],
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    rb = metrics["Edge_Base_ResNet18"]
    r2 = metrics["RI_SpecAD_v2_ResNet18"]
    mb_b = metrics["Edge_Base_MobileNetV3"]
    mb_2 = metrics["RI_SpecAD_v2_MobileNetV3"]
    print(
        f"  [{cat_key:15s}] a_r18={alpha_r18:.3f} | R18 Base->v2 I/AP={rb['image_auroc']:5.2f}/{rb['pixel_ap']:5.2f}->"
        f"{r2['image_auroc']:5.2f}/{r2['pixel_ap']:5.2f} | MNv3={mb_b['image_auroc']:5.2f}/{mb_b['pixel_ap']:5.2f}->"
        f"{mb_2['image_auroc']:5.2f}/{mb_2['pixel_ap']:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks, opt_v2_tr, opt_v2_te, opt_v1_tr, opt_v1_te, opt_stlap_tr, opt_stlap_te
    del sp_r18_tr, sp_r18_te, sp_mb_tr, sp_mb_te, model_feats, outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Upgraded Phase 2 Full Benchmark v2 (MVTec-15 + BTAD-3) on {device}", flush=True)

    backbones = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    per_cat = {}
    for ds, cat in ALL_ITEMS:
        per_cat[f"{ds}/{cat}"] = process_one_category(ds, cat, backbones, device)

    del backbones
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    groups = {
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "MVTec_All_15": [f"mvtec/{c}" for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
    }
    metrics_keys = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]

    macro = {}
    for g_name, keys in groups.items():
        macro[g_name] = {}
        for m_name in MODELS_ORDER:
            macro[g_name][m_name] = {
                met: round(float(np.mean([per_cat[ck]["metrics"][m_name][met] for ck in keys])), 2)
                for met in metrics_keys
            }
            macro[g_name][m_name]["bank_mb"] = round(
                float(np.mean([per_cat[ck]["metrics"][m_name]["bank_mb"] for ck in keys])), 4
            )

    # 3-seed stability macro
    seed_stab_macro = {}
    for g_name, keys in groups.items():
        seed_stab_macro[g_name] = {}
        for m_stab in ["Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18", "Edge_Base_MobileNetV3", "RI_SpecAD_v2_MobileNetV3"]:
            seed_stab_macro[g_name][m_stab] = {
                sk: round(float(np.mean([per_cat[ck]["seed_stability"][m_stab][sk] for ck in keys])), 3)
                for sk in [
                    "image_auroc_mean", "image_auroc_sd",
                    "pixel_ap_mean", "pixel_ap_sd",
                    "aupro_30_mean", "aupro_30_sd",
                ]
            }

    # Paired Wilcoxon tests on Overall-18, MVTec-15, Textures-5
    wilcoxon_tests = {}
    for g_name in ["Overall_18", "MVTec_All_15", "MVTec_Textures_5"]:
        keys = groups[g_name]
        wilcoxon_tests[g_name] = {}
        for base_m, prop_m in BOOT_PAIRS:
            wilcoxon_tests[g_name][f"{prop_m}_vs_{base_m}"] = {
                met: safe_wilcoxon(
                    [per_cat[ck]["metrics"][prop_m][met] for ck in keys],
                    [per_cat[ck]["metrics"][base_m][met] for ck in keys],
                )
                for met in metrics_keys
            }

    # 200-perm Y-scrambling null calibration for BOTH ResNet18 and MobileNetV3
    y_scram = {
        "MVTec_All_15_ResNet18": y_scrambling_test(per_cat, groups["MVTec_All_15"], "ri_r18_img_scores", n_perm=200, seed=42),
        "Overall_18_ResNet18": y_scrambling_test(per_cat, groups["Overall_18"], "ri_r18_img_scores", n_perm=200, seed=42),
        "MVTec_All_15_MobileNetV3": y_scrambling_test(per_cat, groups["MVTec_All_15"], "ri_mb_img_scores", n_perm=200, seed=42),
        "Overall_18_MobileNetV3": y_scrambling_test(per_cat, groups["Overall_18"], "ri_mb_img_scores", n_perm=200, seed=42),
    }

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "method_spec": "8-d Minimal EN-PHOT (Log-Homo + 3-Band Annular FFT + EN-PHOT gamma=4.0) + alpha_c = 0.60 * S_sp^2",
        "models": MODELS_ORDER,
        "macro_summary": macro,
        "seed_stability_macro": seed_stab_macro,
        "wilcoxon_tests": wilcoxon_tests,
        "y_scrambling_200perm": y_scram,
        "per_category": per_cat,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = RESULTS_DIR / "full_benchmark_v2_mvtec15_btad3.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (Peak VRAM={out['peak_vram_mb']} MB, elapsed={out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
