from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    combine_spatial_optical,
    compute_adaptive_alpha,
    compute_aupro_30,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_minimal_enphot,
    load_ad_category,
    sample_patches_and_coreset,
    score_images,
)


def _load_apply_deg():
    p05 = THIS_DIR / "05_run_optical_robustness_and_latency.py"
    spec = importlib.util.spec_from_file_location("phase2_mod05", str(p05))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.apply_optical_degradation


apply_optical_degradation = _load_apply_deg()

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "sensitivity_gamma_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"
REF_V2_JSON = RESULTS_DIR / "robustness_fewshot_latency_v2.json"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
MVTEC_ALL = MVTEC_TEXTURES + MVTEC_OBJECTS
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in MVTEC_ALL] + [("btad", c) for c in BTAD_CATS]

CONDITIONS = ["clean", "specular_glare", "sensor_noise"]
GAMMA_SPECS = [
    ("gamma_0_std", "standard", 0.0),
    ("gamma_1", "en_phot", 1.0),
    ("gamma_2", "en_phot", 2.0),
    ("gamma_4", "en_phot", 4.0),
    ("gamma_8", "en_phot", 8.0),
    ("gamma_16", "en_phot", 16.0),
]
MET_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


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


@torch.no_grad()
def score_and_metrics(
    te_f: torch.Tensor,
    bank: torch.Tensor,
    masks: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
) -> dict:
    img_s, maps = score_images(te_f, bank, device)
    i_auc = exact_auroc_np(labels, img_s) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    del maps
    return {
        "image_auroc": round(i_auc, 2),
        "pixel_auroc": round(p_auc * 100.0, 2),
        "pixel_ap": round(p_ap * 100.0, 2),
        "aupro_30": round(aupro, 2),
    }


def process_category(dataset: str, cat: str, bb: BackboneExtractor, device: torch.device) -> dict:
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks_clean = mk.numpy()

    sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
    sp_tr = batched_extract(bb, tr, device)
    s_sp_c, alpha_c = compute_adaptive_alpha(sp_tr, mode="quad_060")

    te_by_cond, masks_by_cond, sp_te_by_cond = {}, {}, {}
    for cond in CONDITIONS:
        te_c, mk_c = apply_optical_degradation(te, masks_clean, cond, device)
        te_by_cond[cond] = te_c
        masks_by_cond[cond] = mk_c
        sp_te_by_cond[cond] = batched_extract(bb, te_c, device)

    gamma_res = {}
    for g_key, pmode, g_val in GAMMA_SPECS:
        opt_tr = batched_extract(
            lambda x, pm=pmode, gv=g_val: extract_optical_minimal_enphot(
                x, sigma_base=sigma_base_c, gamma=gv, phot_mode=pm, grid_hw=(32, 32)
            ),
            tr, device,
        )
        bank = sample_patches_and_coreset(
            combine_spatial_optical(sp_tr, opt_tr, alpha_c), target_n=2048, seed=42, device=device
        )
        del opt_tr

        cond_metrics = {}
        for cond in CONDITIONS:
            opt_te = batched_extract(
                lambda x, pm=pmode, gv=g_val: extract_optical_minimal_enphot(
                    x, sigma_base=sigma_base_c, gamma=gv, phot_mode=pm, grid_hw=(32, 32)
                ),
                te_by_cond[cond], device,
            )
            comb_te = combine_spatial_optical(sp_te_by_cond[cond], opt_te, alpha_c)
            cond_metrics[cond] = score_and_metrics(comb_te, bank, masks_by_cond[cond], lb, device)
            del opt_te, comb_te
        gamma_res[g_key] = cond_metrics
        del bank

    del tr, te, mk, masks_clean, sp_tr, te_by_cond, masks_by_cond, sp_te_by_cond
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rec = {
        "dataset": dataset,
        "category": cat,
        "train_only_params": {
            "sigma_base_c": round(sigma_base_c, 6),
            "S_sp_r18": round(s_sp_c, 5),
            "alpha_r18": round(alpha_c, 5),
        },
        "gammas": gamma_res,
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    g0_ns = gamma_res["gamma_0_std"]["sensor_noise"]["image_auroc"]
    g4_cl = gamma_res["gamma_4"]["clean"]["image_auroc"]
    g4_gl = gamma_res["gamma_4"]["specular_glare"]["image_auroc"]
    g4_ns = gamma_res["gamma_4"]["sensor_noise"]["image_auroc"]
    print(
        f"  [{cat_key:15s}] a_c={alpha_c:.3f} sig={sigma_base_c:.4f} | "
        f"Clean(g4)={g4_cl:5.2f}% | Glare(g4)={g4_gl:5.2f}% | Noise(g0->g4)={g0_ns:5.2f}->{g4_ns:5.2f}% ({rec['elapsed_sec']}s)",
        flush=True,
    )
    return rec


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return not np.isfinite(obj)
    if isinstance(obj, dict):
        return any(check_nan_inf(v) for v in obj.values())
    if isinstance(obj, list):
        return any(check_nan_inf(v) for v in obj)
    return False


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[INFO] Device: {device} | IMG_SIZE={IMG_SIZE}", flush=True)

    bb = BackboneExtractor("resnet18", device)
    per_cat = {}
    for ds, cat in ALL_ITEMS:
        per_cat[f"{ds}/{cat}"] = process_category(ds, cat, bb, device)

    del bb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    groups = {
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
        "MVTec_All_15": [f"mvtec/{c}" for c in MVTEC_ALL],
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
    }
    gamma_keys = [g[0] for g in GAMMA_SPECS]

    macro_summary = {}
    for grp_name, keys in groups.items():
        macro_summary[grp_name] = {}
        for cond in CONDITIONS:
            macro_summary[grp_name][cond] = {}
            for gk in gamma_keys:
                macro_summary[grp_name][cond][gk] = {
                    met: round(float(np.mean([per_cat[ck]["gammas"][gk][cond][met] for ck in keys])), 2)
                    for met in MET_KEYS
                }

    # Plateau flatness on [2, 4, 8] and [1, 2, 4, 8, 16]
    plateau_flatness = {}
    bands = {
        "plateau_2_4_8": ["gamma_2", "gamma_4", "gamma_8"],
        "full_enphot_1_to_16": ["gamma_1", "gamma_2", "gamma_4", "gamma_8", "gamma_16"],
    }
    for grp_name in ["Overall_18", "MVTec_All_15"]:
        plateau_flatness[grp_name] = {}
        for band_name, g_subset in bands.items():
            plateau_flatness[grp_name][band_name] = {}
            for cond in CONDITIONS:
                plateau_flatness[grp_name][band_name][cond] = {}
                for met in MET_KEYS:
                    vals = np.array([macro_summary[grp_name][cond][gk][met] for gk in g_subset], dtype=np.float64)
                    plateau_flatness[grp_name][band_name][cond][met] = {
                        "min": round(float(vals.min()), 2),
                        "max": round(float(vals.max()), 2),
                        "range": round(float(vals.max() - vals.min()), 2),
                        "std": round(float(vals.std(ddof=0)), 3),
                    }

    # Paired Wilcoxon vs gamma_4
    wilcoxon_vs_gamma4 = {}
    for grp_name in ["Overall_18", "MVTec_All_15"]:
        keys = groups[grp_name]
        wilcoxon_vs_gamma4[grp_name] = {}
        for cond in CONDITIONS:
            wilcoxon_vs_gamma4[grp_name][cond] = {}
            for gk in ["gamma_0_std", "gamma_1", "gamma_2", "gamma_8", "gamma_16"]:
                wilcoxon_vs_gamma4[grp_name][cond][f"{gk}_vs_gamma_4"] = {
                    met: safe_wilcoxon(
                        [per_cat[ck]["gammas"][gk][cond][met] for ck in keys],
                        [per_cat[ck]["gammas"]["gamma_4"][cond][met] for ck in keys],
                    )
                    for met in MET_KEYS
                }

    # Parity check vs robustness_fewshot_latency_v2.json
    parity_check = {"ref_file": str(REF_V2_JSON), "checked": False}
    if REF_V2_JSON.exists():
        ref = json.loads(REF_V2_JSON.read_text(encoding="utf-8"))
        ref_rob = ref.get("per_category_robustness", {})
        max_diff = 0.0
        worst_case = None
        n_checked = 0
        for ck, rec in per_cat.items():
            if ck not in ref_rob:
                continue
            for cond in CONDITIONS:
                for met in MET_KEYS:
                    v_new = float(rec["gammas"]["gamma_4"][cond][met])
                    v_ref = float(ref_rob[ck]["conditions"][cond]["RI_SpecAD_v2_ResNet18"][met])
                    d = abs(v_new - v_ref)
                    n_checked += 1
                    if d > max_diff:
                        max_diff = d
                        worst_case = {"cat": ck, "cond": cond, "metric": met, "new": v_new, "ref": v_ref, "diff": round(d, 4)}
        parity_check = {
            "ref_file": str(REF_V2_JSON),
            "checked": True,
            "num_comparisons": n_checked,
            "max_abs_diff": round(max_diff, 4),
            "worst_case": worst_case,
            "passed_tol_0_10": bool(max_diff <= 0.10),
        }

    out = {
        "experiment": "EN-PHOT_gamma_sensitivity_audit",
        "backbone": "resnet18",
        "alpha_mode": "quad_060",
        "img_size": IMG_SIZE,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "conditions": CONDITIONS,
        "gamma_specs": [{"key": k, "phot_mode": pm, "gamma": gv} for k, pm, gv in GAMMA_SPECS],
        "macro_summary": macro_summary,
        "plateau_flatness": plateau_flatness,
        "wilcoxon_vs_gamma4": wilcoxon_vs_gamma4,
        "parity_check_vs_v2_ref": parity_check,
        "has_nan_or_inf": False,
        "per_category": per_cat,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out["has_nan_or_inf"] = check_nan_inf(out)

    out_path = RESULTS_DIR / "sensitivity_gamma_enphot.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} | has_nan_or_inf={out['has_nan_or_inf']} | Peak VRAM={out['peak_vram_mb']} MB | elapsed={out['elapsed_sec']}s", flush=True)
    if parity_check.get("checked"):
        print(f"[PARITY] max_abs_diff={parity_check['max_abs_diff']} across {parity_check['num_comparisons']} checks | passed={parity_check['passed_tol_0_10']}", flush=True)


if __name__ == "__main__":
    main()
