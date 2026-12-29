from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    combine_spatial_optical,
    compute_adaptive_alpha_details,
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
RESULTS_DIR = ROOT / "05_实验结果"
ROB_V3_JSON = RESULTS_DIR / "robustness_fewshot_latency_v3.json"
OUT_JSON = RESULTS_DIR / "diagnostic_4item_audit_v3.json"

MVTEC_CATS = [
    "carpet", "grid", "leather", "tile", "wood",
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
CONDS_AUDIT = ["clean", "specular_glare", "defocus_blur", "sensor_noise"]
GAMMA_ENPHOT = 4.0
ALPHA_V3_MODE = "coh_h2_060"


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return bool(np.isnan(obj) or np.isinf(obj))
    if isinstance(obj, dict):
        return any(check_nan_inf(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(check_nan_inf(v) for v in obj)
    return False


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def coreset_with_indices(
    feat_grid: torch.Tensor,
    target_n: int = 2048,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    max_pool: int = 24000,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Exact mirror of ri_specad.sample_patches_and_coreset returning (bank, flat_idx, selected_idx)."""
    n_img, c_dim, gh, gw = feat_grid.shape
    n_tot = n_img * gh * gw
    if n_tot <= max_pool:
        flat_idx = None
        pool = feat_grid.permute(0, 2, 3, 1).reshape(n_tot, c_dim).to(device)
    else:
        g_cpu = torch.Generator(device="cpu").manual_seed(seed)
        flat_idx = torch.randperm(n_tot, generator=g_cpu)[:max_pool]
        b_idx = flat_idx // (gh * gw)
        rem = flat_idx % (gh * gw)
        y_idx = rem // gw
        x_idx = rem % gw
        src = feat_grid if feat_grid.device.type == "cpu" else feat_grid.cpu()
        pool = src[b_idx, :, y_idx, x_idx].to(device)

    m = pool.shape[0]
    if m <= target_n:
        sel = torch.arange(m, device=device, dtype=torch.long)
        return pool, flat_idx, sel

    g = torch.Generator(device=pool.device).manual_seed(seed)
    p_dim = min(64, pool.shape[1])
    proj = torch.randn(pool.shape[1], p_dim, generator=g, device=pool.device) / np.sqrt(p_dim)
    p_proj = pool @ proj
    idx0 = int(torch.randint(0, m, (1,), generator=g, device=pool.device).item())
    selected = [idx0]
    min_dist = torch.cdist(p_proj, p_proj[idx0:idx0 + 1]).squeeze(1)
    for _ in range(target_n - 1):
        nxt = int(torch.argmax(min_dist).item())
        selected.append(nxt)
        d_new = torch.cdist(p_proj, p_proj[nxt:nxt + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d_new)
    sel_t = torch.tensor(selected, device=pool.device, dtype=torch.long)
    return pool[sel_t], flat_idx, sel_t.cpu()


@torch.no_grad()
def gather_locked_coreset(
    feat_grid: torch.Tensor,
    flat_idx: torch.Tensor | None,
    selected_idx: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    n_img, c_dim, gh, gw = feat_grid.shape
    if flat_idx is None:
        pool = feat_grid.permute(0, 2, 3, 1).reshape(n_img * gh * gw, c_dim).to(device)
    else:
        b_idx = flat_idx // (gh * gw)
        rem = flat_idx % (gh * gw)
        y_idx = rem // gw
        x_idx = rem % gw
        src = feat_grid if feat_grid.device.type == "cpu" else feat_grid.cpu()
        pool = src[b_idx, :, y_idx, x_idx].to(device)
    return pool[selected_idx.to(device)]


def compute_threshold_metrics(scores: np.ndarray, lb: np.ndarray, thresh: float) -> dict:
    norm_s = scores[lb == 0]
    anom_s = scores[lb == 1]
    fpr = float(np.mean(norm_s > thresh) * 100.0)
    fnr = float(np.mean(anom_s <= thresh) * 100.0)
    iauc = float(exact_auroc_np(lb, scores) * 100.0)
    return {
        "fpr_pct": round(fpr, 2),
        "fnr_pct": round(fnr, 2),
        "image_auroc": round(iauc, 2),
        "norm_mean": round(float(np.mean(norm_s)), 5),
        "anom_mean": round(float(np.mean(anom_s)), 5),
    }


def _score_quantiles(arr: np.ndarray) -> dict:
    return {
        "min": round(float(np.min(arr)), 5),
        "median": round(float(np.median(arr)), 5),
        "p90": round(float(np.percentile(arr, 90.0)), 5),
        "max": round(float(np.max(arr)), 5),
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr)), 5),
    }


def _to_np(arr) -> np.ndarray:
    return arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)


def run_all_diagnostics(device: torch.device) -> dict:
    rob_v3 = json.loads(ROB_V3_JSON.read_text("utf-8"))
    rob_v3_cats = rob_v3["per_category_robustness"]

    bb_r18 = BackboneExtractor("resnet18", device)
    bb_wrn = BackboneExtractor("wide_resnet50", device)

    # -----------------------------------------------------------------------
    # Item 1 (MVTec-15), Item 3 (mvtec/grid), Item 4 (mvtec/pill, capsule)
    # -----------------------------------------------------------------------
    models_tfree = ["Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18", "Heavy_PatchCore_WRN50"]
    per_cat_thresh = {m: {} for m in models_tfree}
    max_parity_diff = 0.0

    grid_audit = {}
    glare_spot_targets = {"mvtec/pill", "mvtec/capsule", "btad/01"}
    glare_spot_audit = {}

    for cat in MVTEC_CATS:
        ck = f"mvtec/{cat}"
        tr, te, mk, lb, sub = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
        lb_np = _to_np(lb)
        mk_np = _to_np(mk)

        sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        opt_v3_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(
                x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
            ),
            tr, device,
        )
        sp_r18_tr = batched_extract(bb_r18, tr, device)
        _, _, a_r18 = compute_adaptive_alpha_details(sp_r18_tr, mode=ALPHA_V3_MODE)
        comb_v3_tr = combine_spatial_optical(sp_r18_tr, opt_v3_tr, a_r18)

        sp_wrn_tr = batched_extract(bb_wrn, tr, device)

        banks = {
            "Edge_Base_ResNet18": sample_patches_and_coreset(sp_r18_tr, target_n=2048, seed=42, device=device),
            "RI_SpecAD_v3_ResNet18": sample_patches_and_coreset(comb_v3_tr, target_n=2048, seed=42, device=device),
            "Heavy_PatchCore_WRN50": sample_patches_and_coreset(sp_wrn_tr, target_n=2048, seed=42, device=device),
        }
        del opt_v3_tr, sp_r18_tr, comb_v3_tr, sp_wrn_tr
        gc.collect()

        # Precompute thresholds from Clean
        clean_norm_means = {}
        thresholds = {}

        if cat == "grid":
            grid_audit = {
                "subtypes_present": sorted(set(sub)),
                "n_normal": int((lb_np == 0).sum()),
                "n_anom": int((lb_np == 1).sum()),
                "models": {m: {} for m in ["Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18"]},
            }

        for cond in CONDS_AUDIT:
            te_d, _ = apply_optical_degradation(te, mk_np, cond, device)
            opt_d = batched_extract(
                lambda x: extract_optical_minimal_enphot(
                    x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
                ),
                te_d, device,
            )
            sp_r18_d = batched_extract(bb_r18, te_d, device)
            comb_v3_d = combine_spatial_optical(sp_r18_d, opt_d, a_r18)
            sp_wrn_d = batched_extract(bb_wrn, te_d, device)

            feats_map = {
                "Edge_Base_ResNet18": sp_r18_d,
                "RI_SpecAD_v3_ResNet18": comb_v3_d,
                "Heavy_PatchCore_WRN50": sp_wrn_d,
            }

            for mname in models_tfree:
                img_s, maps = score_images(feats_map[mname], banks[mname], device)
                if cond == "clean":
                    thresholds[mname] = float(np.percentile(img_s[lb_np == 0], 95.0))
                    clean_norm_means[mname] = float(np.mean(img_s[lb_np == 0]))
                met = compute_threshold_metrics(img_s, lb_np, thresholds[mname])
                met["norm_mean_ratio_vs_clean"] = round(met["norm_mean"] / max(1e-12, clean_norm_means[mname]), 3)
                met["locked_Tc_clean_p95"] = round(thresholds[mname], 5)
                per_cat_thresh[mname].setdefault(ck, {})[cond] = met

                ref_iauc = rob_v3_cats[ck]["conditions"][cond][mname]["image_auroc"]
                max_parity_diff = max(max_parity_diff, round(abs(met["image_auroc"] - ref_iauc), 3))

                # Item 3: mvtec/grid paradox inspection
                if cat == "grid" and mname in ("Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18") and cond in ("clean", "sensor_noise"):
                    norm_idx = np.where(lb_np == 0)[0]
                    anom_idx = np.where(lb_np == 1)[0]
                    block = {
                        "normal_quantiles": _score_quantiles(img_s[norm_idx]),
                        "anom_quantiles": _score_quantiles(img_s[anom_idx]),
                        "overall_I_AUROC": round(float(exact_auroc_np(lb_np, img_s) * 100.0), 2),
                    }
                    # Per defect subtype AUROC
                    sub_arr = np.array(sub)
                    sub_aucs = {}
                    for st in sorted(set(sub)):
                        if st == "good":
                            continue
                        st_idx = np.where(sub_arr == st)[0]
                        comb_idx = np.concatenate([norm_idx, st_idx])
                        sub_aucs[st] = {
                            "n_anom": int(len(st_idx)),
                            "I_AUROC": round(float(exact_auroc_np(lb_np[comb_idx], img_s[comb_idx]) * 100.0), 2),
                            "score_median": round(float(np.median(img_s[st_idx])), 5),
                            "score_min": round(float(np.min(img_s[st_idx])), 5),
                            "score_max": round(float(np.max(img_s[st_idx])), 5),
                        }
                    block["per_subtype_AUROC"] = sub_aucs

                    if cond == "clean":
                        def _peak_info(idx_val: int) -> dict:
                            amap = maps[idx_val]
                            flat_p = int(np.argmax(amap))
                            py, px = divmod(flat_p, IMG_SIZE)
                            ed = min(py, IMG_SIZE - 1 - py, px, IMG_SIZE - 1 - px)
                            return {
                                "test_idx": int(idx_val),
                                "subtype": str(sub[idx_val]),
                                "score": round(float(img_s[idx_val]), 5),
                                "peak_yx": [int(py), int(px)],
                                "edge_dist_px": int(ed),
                                "is_border_lt16px": bool(ed < 16),
                            }

                        top5_norm = norm_idx[np.argsort(img_s[norm_idx])[::-1][:5]]
                        bot5_anom = anom_idx[np.argsort(img_s[anom_idx])[:5]]
                        block["top5_highest_normal_clean"] = [_peak_info(int(i)) for i in top5_norm]
                        block["bottom5_lowest_anom_clean"] = [_peak_info(int(i)) for i in bot5_anom]
                    grid_audit["models"][mname][cond] = block

                # Item 4: glare peak-in-hotspot check for pill & capsule
                if ck in glare_spot_targets and cond == "specular_glare" and mname in ("Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18"):
                    glare_spot_audit.setdefault(ck, {})[mname] = _compute_glare_peak_stats(maps, lb_np)

                del maps

            del te_d, opt_d, sp_r18_d, comb_v3_d, sp_wrn_d, feats_map
            gc.collect()

        del banks, tr, te, mk, lb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Also evaluate btad/01 for Item 4 specular_glare hotspot check
    tr_b1, te_b1, mk_b1, lb_b1, _ = load_ad_category("btad", RAW_DIR, "01", IMG_SIZE)
    lb_b1_np = _to_np(lb_b1)
    mk_b1_np = _to_np(mk_b1)
    sigma_b1 = estimate_train_noise_baseline(tr_b1, device, q=0.90, batch_size=16)
    opt_b1_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(
            x, sigma_base=sigma_b1, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
        ),
        tr_b1, device,
    )
    sp_b1_tr = batched_extract(bb_r18, tr_b1, device)
    _, _, a_b1 = compute_adaptive_alpha_details(sp_b1_tr, mode=ALPHA_V3_MODE)
    comb_b1_tr = combine_spatial_optical(sp_b1_tr, opt_b1_tr, a_b1)
    bank_b1_eb = sample_patches_and_coreset(sp_b1_tr, target_n=2048, seed=42, device=device)
    bank_b1_v3 = sample_patches_and_coreset(comb_b1_tr, target_n=2048, seed=42, device=device)
    te_b1_glare, _ = apply_optical_degradation(te_b1, mk_b1_np, "specular_glare", device)
    sp_b1_te = batched_extract(bb_r18, te_b1_glare, device)
    opt_b1_te = batched_extract(
        lambda x: extract_optical_minimal_enphot(
            x, sigma_base=sigma_b1, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
        ),
        te_b1_glare, device,
    )
    comb_b1_te = combine_spatial_optical(sp_b1_te, opt_b1_te, a_b1)
    _, maps_b1_eb = score_images(sp_b1_te, bank_b1_eb, device)
    _, maps_b1_v3 = score_images(comb_b1_te, bank_b1_v3, device)
    glare_spot_audit["btad/01"] = {
        "Edge_Base_ResNet18": _compute_glare_peak_stats(maps_b1_eb, lb_b1_np),
        "RI_SpecAD_v3_ResNet18": _compute_glare_peak_stats(maps_b1_v3, lb_b1_np),
    }
    del tr_b1, te_b1, mk_b1, lb_b1, opt_b1_tr, sp_b1_tr, comb_b1_tr, bank_b1_eb, bank_b1_v3, te_b1_glare, sp_b1_te, opt_b1_te, comb_b1_te, maps_b1_eb, maps_b1_v3
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Macro aggregate for Item 1
    macro_thresh_15 = {m: {} for m in models_tfree}
    for mname in models_tfree:
        for cond in CONDS_AUDIT:
            vals = [per_cat_thresh[mname][f"mvtec/{c}"][cond] for c in MVTEC_CATS]
            macro_thresh_15[mname][cond] = {
                "mean_fpr_pct": round(float(np.mean([v["fpr_pct"] for v in vals])), 2),
                "max_fpr_pct": round(float(np.max([v["fpr_pct"] for v in vals])), 2),
                "cats_fpr_ge_20pct": int(sum(1 for v in vals if v["fpr_pct"] >= 20.0)),
                "cats_fpr_ge_50pct": int(sum(1 for v in vals if v["fpr_pct"] >= 50.0)),
                "mean_fnr_pct": round(float(np.mean([v["fnr_pct"] for v in vals])), 2),
                "mean_image_auroc": round(float(np.mean([v["image_auroc"] for v in vals])), 2),
                "mean_norm_ratio_vs_clean": round(float(np.mean([v["norm_mean_ratio_vs_clean"] for v in vals])), 3),
            }

    # -----------------------------------------------------------------------
    # Item 2: Causal Coreset-Index Ablation on btad/03 and mvtec/pill
    # -----------------------------------------------------------------------
    coreset_ablation = {}
    for ds, cat in [("btad", "03"), ("mvtec", "pill")]:
        ck = f"{ds}/{cat}"
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        lb_np = _to_np(lb)
        mk_np = _to_np(mk)

        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(
                x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
            ),
            tr, device,
        )
        sp_tr = batched_extract(bb_r18, tr, device)
        s_sp, h_intra, alpha_c = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V3_MODE)
        comb_tr = combine_spatial_optical(sp_tr, opt_tr, alpha_c)

        bank_eb, flat_eb, sel_eb = coreset_with_indices(sp_tr, target_n=2048, seed=42, device=device)
        bank_v3_indep = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)
        bank_v3_locked = gather_locked_coreset(comb_tr, flat_eb, sel_eb, device=device)

        cat_res = {
            "n_train": int(len(tr)),
            "n_total_patches": int(sp_tr.shape[0] * sp_tr.shape[2] * sp_tr.shape[3]),
            "S_sp_r18": round(float(s_sp), 5),
            "H_intra_r18": round(float(h_intra), 5),
            "alpha_v3_r18": round(float(alpha_c), 5),
            "conditions": {},
        }

        for cond in ["clean", "sensor_noise"]:
            te_d, mk_d = apply_optical_degradation(te, mk_np, cond, device)
            sp_te = batched_extract(bb_r18, te_d, device)
            opt_te = batched_extract(
                lambda x: extract_optical_minimal_enphot(
                    x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
                ),
                te_d, device,
            )
            comb_te = combine_spatial_optical(sp_te, opt_te, alpha_c)

            cond_map = {}
            for variant, (feat_te, bk) in [
                ("Edge_Base_R18", (sp_te, bank_eb)),
                ("RI_SpecAD_v3_R18_IndepCoreset", (comb_te, bank_v3_indep)),
                ("RI_SpecAD_v3_R18_LockedEBCoreset", (comb_te, bank_v3_locked)),
            ]:
                img_s, maps = score_images(feat_te, bk, device)
                iauc = exact_auroc_np(lb_np, img_s) * 100.0
                pauc, pap = exact_pixel_metrics_gpu(mk_d, maps, device)
                aupro = compute_aupro_30(mk_d, maps, device) * 100.0
                cond_map[variant] = {
                    "image_auroc": round(float(iauc), 2),
                    "pixel_auroc": round(float(pauc * 100.0), 2),
                    "pixel_ap": round(float(pap * 100.0), 2),
                    "aupro_30": round(float(aupro), 2),
                }
                del maps
            cond_map["delta_Indep_vs_EdgeBase_I"] = round(
                cond_map["RI_SpecAD_v3_R18_IndepCoreset"]["image_auroc"] - cond_map["Edge_Base_R18"]["image_auroc"], 2
            )
            cond_map["delta_LockedEB_vs_EdgeBase_I"] = round(
                cond_map["RI_SpecAD_v3_R18_LockedEBCoreset"]["image_auroc"] - cond_map["Edge_Base_R18"]["image_auroc"], 2
            )
            cat_res["conditions"][cond] = cond_map
            del te_d, sp_te, opt_te, comb_te
        coreset_ablation[ck] = cat_res
        del tr, te, mk, lb, opt_tr, sp_tr, comb_tr, bank_eb, bank_v3_indep, bank_v3_locked
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del bb_r18, bb_wrn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    degradation_math_spec = {
        "source": "D:/Optical_Surface_FreqAD/04_Python分析与建模/05_run_optical_robustness_and_latency.py (L82-130)",
        "img_value_range": "[0.0, 1.0] RGB tensor, 256x256",
        "defocus_blur": "2D Gaussian blur: kernel_size=9, sigma=1.5, reflect padding=4, groups=3, clamp[0,1]",
        "inplane_rot90": "Exact 90-deg rotation k_rot=(i % 3) + 1 in {1,2,3} (90/180/270 deg), rotating both image and GT mask",
        "specular_glare": "Per test index i: rng=np.random.default_rng(42+i), theta~U(0,2pi), ramp=1.0+0.35*(cos(theta)*y+sin(theta)*x) on [-1,1]^2; hotspot center (cy,cx)~U(0.25*256, 0.75*256)=U(64,192), spot=0.35*exp(-((y-cy)^2+(x-cx)^2)/(2*38^2)), out=clamp(img*ramp+spot, 0, 1)",
        "sensor_noise": "Per test index i: g=torch.Generator().manual_seed(42+i), out=clamp(img + 0.04*randn_like(img), 0, 1)",
    }

    payload = {
        "experiment": "4-Item Read-Only Diagnostic Audit (Threshold Drift, Coreset Causal Ablation, Grid Paradox, Glare Hotspot Peak)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "max_iauc_parity_diff_vs_v3": round(max_parity_diff, 4),
        "item1_threshold_drift_mvtec15": {
            "definition": "Tc locked at 95th percentile of Clean normal scores (Clean FPR ~5%); evaluated unchanged on optical degradations",
            "simple_efficientad_status": {
                "not_available_without_retrain": True,
                "reason": "Stage 3 scripts intentionally saved scalar metrics/timings/VRAM to JSON and freed model weights/raw score arrays per category to stay safely within 8 GB VRAM.",
            },
            "macro_15_summary": macro_thresh_15,
            "per_category": per_cat_thresh,
        },
        "item2_coreset_causal_ablation": coreset_ablation,
        "item3_mvtec_grid_paradox": grid_audit,
        "item4_degradation_math_and_glare_peaks": {
            "degradation_math_spec": degradation_math_spec,
            "glare_hotspot_peak_audit_normal_test_imgs": glare_spot_audit,
        },
    }
    payload["has_nan_or_inf"] = check_nan_inf(payload)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _compute_glare_peak_stats(maps: np.ndarray, lb_np: np.ndarray) -> dict:
    norm_indices = np.where(lb_np == 0)[0]
    dists = []
    spots_at_peak = []
    details = []
    h, w = maps.shape[1], maps.shape[2]
    for i in norm_indices:
        rng = np.random.default_rng(42 + int(i))
        _ = float(rng.uniform(0.0, 2.0 * np.pi))
        cy = float(rng.uniform(0.25 * h, 0.75 * h))
        cx = float(rng.uniform(0.25 * w, 0.75 * w))
        flat_p = int(np.argmax(maps[i]))
        py, px = divmod(flat_p, w)
        d = float(np.sqrt((py - cy) ** 2 + (px - cx) ** 2))
        spot_val = float(0.35 * np.exp(-((py - cy) ** 2 + (px - cx) ** 2) / (2.0 * 38.0 ** 2)))
        dists.append(d)
        spots_at_peak.append(spot_val)
        details.append({
            "test_idx": int(i),
            "peak_yx": [int(py), int(px)],
            "glare_cyx": [round(cy, 1), round(cx, 1)],
            "dist_px": round(d, 1),
            "spot_intensity_at_peak": round(spot_val, 4),
        })
    dists_np = np.asarray(dists)
    n_tot = len(dists_np)
    fwhm_r = float(np.sqrt(2.0 * np.log(2.0)) * 38.0)  # ~44.74 px (50% peak glare)
    return {
        "n_normal": int(n_tot),
        "within_1sigma_38px_count": int(np.sum(dists_np <= 38.0)),
        "within_1sigma_38px_pct": round(float(np.mean(dists_np <= 38.0) * 100.0), 1),
        "within_fwhm_44_7px_count": int(np.sum(dists_np <= fwhm_r)),
        "within_fwhm_44_7px_pct": round(float(np.mean(dists_np <= fwhm_r) * 100.0), 1),
        "within_1_5sigma_57px_count": int(np.sum(dists_np <= 57.0)),
        "within_1_5sigma_57px_pct": round(float(np.mean(dists_np <= 57.0) * 100.0), 1),
        "mean_dist_px": round(float(np.mean(dists_np)), 1),
        "median_dist_px": round(float(np.median(dists_np)), 1),
        "mean_spot_intensity_at_peak": round(float(np.mean(spots_at_peak)), 4),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__}", flush=True)
    res = run_all_diagnostics(device)
    print(f"\nElapsed: {time.time() - t0:.2f}s | max_parity_diff={res['max_iauc_parity_diff_vs_v3']} | has_nan_or_inf={res['has_nan_or_inf']}", flush=True)

    print("\n--- ITEM 1: Fixed-Tc (Clean p95) Drift Macro-15 ---")
    print(json.dumps(res["item1_threshold_drift_mvtec15"]["macro_15_summary"], indent=2))

    print("\n--- ITEM 2: Coreset Causal Ablation (btad/03 & mvtec/pill) ---")
    print(json.dumps(res["item2_coreset_causal_ablation"], indent=2))

    print("\n--- ITEM 3: mvtec/grid Paradox ---")
    print(json.dumps(res["item3_mvtec_grid_paradox"], indent=2))

    print("\n--- ITEM 4: Degradation Spec & Glare Hotspot Peak Audit ---")
    print(json.dumps(res["item4_degradation_math_and_glare_peaks"], indent=2))


if __name__ == "__main__":
    main()
