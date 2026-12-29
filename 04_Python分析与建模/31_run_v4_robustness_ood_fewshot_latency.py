"""RI-SpecAD v4 Robustness (18-cat 5 standard + 2 OOD noises + Fixed-Tc drift), Few-Shot (1/2/4-shot), Idle Latency & Footprint."""

from __future__ import annotations

import gc
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    _gaussian_kernel2d,
    apply_p1_guided_purify,
    combine_spatial_optical,
    compute_adaptive_alpha_details,
    compute_aupro_30,
    compute_floor_calibrated_score,
    estimate_train_noise_baseline,
    estimate_train_pixel_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_minimal_enphot,
    greedy_coreset_subsample,
    load_ad_category,
    sample_patches_and_coreset,
    score_images,
    score_images_v4,
)


def _load_mod(name: str, filename: str):
    p = THIS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


mod05 = _load_mod("phase2_mod05", "05_run_optical_robustness_and_latency.py")
mod26 = _load_mod("pilot_v4_26", "26_pilot_v4_physics_preprotection.py")
apply_optical_degradation = mod05.apply_optical_degradation
generate_ood_noise = mod26.generate_ood_noise

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_ROB_DIR = ROOT / "02_清洗后缓存" / "robust_v4_cat_cache"
CACHE_FS_DIR = ROOT / "02_清洗后缓存" / "fewshot_v4_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"

REF_ROB_V3_JSON = RESULTS_DIR / "robustness_fewshot_latency_v3.json"
REF_MOD_V3_JSON = RESULTS_DIR / "modern_baselines_comparison_v3.json"
OUT_JSON = RESULTS_DIR / "robustness_ood_fewshot_latency_v4.json"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
MVTEC_ALL = MVTEC_TEXTURES + MVTEC_OBJECTS
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in MVTEC_ALL] + [("btad", c) for c in BTAD_CATS]

CONDITIONS_7 = [
    "clean",
    "specular_glare",
    "defocus_blur",
    "inplane_rot90",
    "sensor_noise",
    "ood_gauss_006",
    "ood_poisson_gauss",
]
STD_CONDITIONS_5 = ["clean", "specular_glare", "defocus_blur", "inplane_rot90", "sensor_noise"]

GAMMA_ENPHOT = 4.0
ALPHA_MODE_V4 = "theory_t1"
K_LIST = [1, 2, 4]
SEEDS = [42, 100, 2026]
MET_KEYS = ["image_auroc_sm", "image_auroc_cal", "pixel_auroc", "pixel_ap", "aupro_30"]
MET_KEYS_DRIFT = MET_KEYS + ["fpr_sm_pct", "fnr_sm_pct", "fpr_cal_pct", "fnr_cal_pct", "p1_trig_pct"]


def _to_np(arr) -> np.ndarray:
    return arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return bool(np.isnan(obj) or np.isinf(obj))
    if isinstance(obj, dict):
        return any(check_nan_inf(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(check_nan_inf(v) for v in obj)
    return False


def _atomic_save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _valid_cache(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return None if check_nan_inf(d) else d
    except Exception:
        return None


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def batched_p1_purify(imgs: torch.Tensor, sigma_base_pix: float, device: torch.device, batch_size: int = 16) -> tuple[torch.Tensor, float]:
    outs = []
    n_trig = 0.0
    for i in range(0, len(imgs), batch_size):
        sub = imgs[i:i + batch_size].to(device)
        pur, rate = apply_p1_guided_purify(sub, sigma_base_pix=sigma_base_pix, gate_mult=1.25)
        outs.append(pur.cpu())
        n_trig += float(rate) * len(sub)
    return torch.cat(outs, dim=0), round(float(n_trig / max(1, len(imgs)) * 100.0), 2)


def eval_scores_v4(
    scores_sm: np.ndarray,
    scores_cal: np.ndarray,
    maps: np.ndarray,
    masks: np.ndarray,
    lb: np.ndarray,
    device: torch.device,
) -> dict:
    iauc_sm = exact_auroc_np(lb, scores_sm) * 100.0
    iauc_cal = exact_auroc_np(lb, scores_cal) * 100.0
    pauc, pap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    return {
        "image_auroc_sm": round(float(iauc_sm), 2),
        "image_auroc_cal": round(float(iauc_cal), 2),
        "pixel_auroc": round(float(pauc * 100.0), 2),
        "pixel_ap": round(float(pap * 100.0), 2),
        "aupro_30": round(float(aupro), 2),
    }


def eval_scores_edge_base(
    scores_sm: np.ndarray,
    d32: np.ndarray,
    maps: np.ndarray,
    masks: np.ndarray,
    lb: np.ndarray,
    device: torch.device,
) -> tuple[dict, np.ndarray]:
    scores_cal = compute_floor_calibrated_score(d32, q=25.0)
    return eval_scores_v4(scores_sm, scores_cal, maps, masks, lb, device), scores_cal


def safe_wilcoxon(a: list[float], b: list[float]) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if np.allclose(a_arr - b_arr, 0.0, atol=1e-9):
        return 1.0
    _, p = wilcoxon(a_arr, b_arr, zero_method="wilcox")
    return float(p)


@torch.no_grad()
def build_rotaug_bank_v4(
    bb: BackboneExtractor,
    tr_imgs: torch.Tensor,
    sigma_c: float,
    alpha_c: float,
    device: torch.device,
    seed: int = 42,
    target_n: int = 2048,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    comb_parts = []
    for k in range(4):
        x_rot = tr_imgs if k == 0 else torch.rot90(tr_imgs, k=k, dims=(-2, -1))
        sp = batched_extract(bb, x_rot, device)
        opt = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            x_rot,
            device,
        )
        comb = combine_spatial_optical(sp, opt, alpha_c)
        patches = comb.permute(0, 2, 3, 1).reshape(-1, comb.shape[1])
        if len(patches) > 6000:
            idx = rng.choice(len(patches), size=6000, replace=False)
            patches = patches[torch.from_numpy(idx)]
        comb_parts.append(patches)
        del x_rot, sp, opt, comb
    pool = torch.cat(comb_parts, dim=0).to(device)
    bank = greedy_coreset_subsample(pool, target_n=target_n, seed=seed)
    del pool, comb_parts
    return bank


# ---------------------------------------------------------------------------
# Section 1: 18-Cat Robustness (5 Standard + 2 OOD Noises) + Fixed-Tc Drift
# ---------------------------------------------------------------------------
def process_rob_category(ds: str, cat: str, backbones: dict[str, BackboneExtractor], device: torch.device) -> dict:
    ck = f"{ds}__{cat}"
    cpath = CACHE_ROB_DIR / f"{ck}.json"
    cached = _valid_cache(cpath)
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
    mk_np = _to_np(mk)
    lb_np = _to_np(lb)

    sigma_base_pix = estimate_train_pixel_noise_baseline(tr, device, q=0.95, batch_size=16)
    sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)

    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    s_sp_r18, h_in_r18, alpha_r18 = compute_adaptive_alpha_details(sp_r18_tr, mode=ALPHA_MODE_V4)
    opt_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr,
        device,
    )
    comb_r18_tr = combine_spatial_optical(sp_r18_tr, opt_tr, alpha_r18)

    bk_eb_r18 = sample_patches_and_coreset(sp_r18_tr, target_n=2048, seed=42, device=device)
    bk_v4_r18 = sample_patches_and_coreset(comb_r18_tr, target_n=2048, seed=42, device=device)
    bk_v4_rot = build_rotaug_bank_v4(backbones["resnet18"], tr, sigma_c, alpha_r18, device, seed=42, target_n=2048)

    sp_mv3_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    s_sp_mv3, h_in_mv3, alpha_mv3 = compute_adaptive_alpha_details(sp_mv3_tr, mode=ALPHA_MODE_V4)
    comb_mv3_tr = combine_spatial_optical(sp_mv3_tr, opt_tr, alpha_mv3)
    bk_eb_mv3 = sample_patches_and_coreset(sp_mv3_tr, target_n=2048, seed=42, device=device)
    bk_v4_mv3 = sample_patches_and_coreset(comb_mv3_tr, target_n=2048, seed=42, device=device)

    raw_scores_store: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    conds_out: dict[str, dict[str, dict]] = {}

    for cond in CONDITIONS_7:
        if cond in STD_CONDITIONS_5:
            te_c, mk_c = apply_optical_degradation(te, mk_np, cond, device)
        else:
            te_c = generate_ood_noise(te, cond)
            mk_c = mk_np

        te_pur, trig_te = batched_p1_purify(te_c, sigma_base_pix, device)
        opt_te_pur = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te_pur,
            device,
        )

        # ResNet-18 features
        sp_te_r18_raw = batched_extract(backbones["resnet18"], te_c, device)
        sp_te_r18_pur = sp_te_r18_raw if trig_te == 0.0 else batched_extract(backbones["resnet18"], te_pur, device)
        comb_te_r18_pur = combine_spatial_optical(sp_te_r18_pur, opt_te_pur, alpha_r18)

        # Edge_Base_ResNet18 (raw unpurified spatial baseline, consistent with v3 Edge_Base)
        eb18_sm, eb18_mp, eb18_d32 = score_images_v4_compat(sp_te_r18_raw, bk_eb_r18, device)
        eb18_metrics, eb18_cal = eval_scores_edge_base(eb18_sm, eb18_d32, eb18_mp, mk_c, lb_np, device)

        # RI_SpecAD_v4_ResNet18
        v4_18_sm, v4_18_cal, v4_18_mp, _ = score_images_v4(comb_te_r18_pur, bk_v4_r18, device, floor_q=25.0)
        v4_18_metrics = eval_scores_v4(v4_18_sm, v4_18_cal, v4_18_mp, mk_c, lb_np, device)

        # RI_SpecAD_v4_ResNet18_RotAug
        v4_rot_sm, v4_rot_cal, v4_rot_mp, _ = score_images_v4(comb_te_r18_pur, bk_v4_rot, device, floor_q=25.0)
        v4_rot_metrics = eval_scores_v4(v4_rot_sm, v4_rot_cal, v4_rot_mp, mk_c, lb_np, device)

        # MobileNetV3 features
        sp_te_mv3_raw = batched_extract(backbones["mobilenet_v3"], te_c, device)
        sp_te_mv3_pur = sp_te_mv3_raw if trig_te == 0.0 else batched_extract(backbones["mobilenet_v3"], te_pur, device)
        comb_te_mv3_pur = combine_spatial_optical(sp_te_mv3_pur, opt_te_pur, alpha_mv3)

        eb_mv3_sm, eb_mv3_mp, eb_mv3_d32 = score_images_v4_compat(sp_te_mv3_raw, bk_eb_mv3, device)
        eb_mv3_metrics, eb_mv3_cal = eval_scores_edge_base(eb_mv3_sm, eb_mv3_d32, eb_mv3_mp, mk_c, lb_np, device)

        v4_mv3_sm, v4_mv3_cal, v4_mv3_mp, _ = score_images_v4(comb_te_mv3_pur, bk_v4_mv3, device, floor_q=25.0)
        v4_mv3_metrics = eval_scores_v4(v4_mv3_sm, v4_mv3_cal, v4_mv3_mp, mk_c, lb_np, device)

        for d, trig in [
            (eb18_metrics, 0.0),
            (v4_18_metrics, trig_te),
            (v4_rot_metrics, trig_te),
            (eb_mv3_metrics, 0.0),
            (v4_mv3_metrics, trig_te),
        ]:
            d["p1_trig_pct"] = trig

        conds_out[cond] = {
            "Edge_Base_ResNet18": eb18_metrics,
            "RI_SpecAD_v4_ResNet18": v4_18_metrics,
            "RI_SpecAD_v4_ResNet18_RotAug": v4_rot_metrics,
            "Edge_Base_MobileNetV3": eb_mv3_metrics,
            "RI_SpecAD_v4_MobileNetV3": v4_mv3_metrics,
        }
        raw_scores_store[cond] = {
            "Edge_Base_ResNet18": (eb18_sm, eb18_cal),
            "RI_SpecAD_v4_ResNet18": (v4_18_sm, v4_18_cal),
            "RI_SpecAD_v4_ResNet18_RotAug": (v4_rot_sm, v4_rot_cal),
            "Edge_Base_MobileNetV3": (eb_mv3_sm, eb_mv3_cal),
            "RI_SpecAD_v4_MobileNetV3": (v4_mv3_sm, v4_mv3_cal),
        }

        del (
            te_c, mk_c, te_pur, opt_te_pur,
            sp_te_r18_raw, sp_te_r18_pur, comb_te_r18_pur,
            eb18_mp, eb18_d32, v4_18_mp, v4_rot_mp,
            sp_te_mv3_raw, sp_te_mv3_pur, comb_te_mv3_pur,
            eb_mv3_mp, eb_mv3_d32, v4_mv3_mp,
        )

    # Lock Clean p95 normal-sample threshold Tc per model and evaluate drift across all 7 conditions
    norm_mask = lb_np == 0
    anom_mask = lb_np == 1
    thresholds_clean_p95: dict[str, dict[str, float]] = {}
    for m_name, (cl_sm, cl_cal) in raw_scores_store["clean"].items():
        tc_sm = float(np.percentile(cl_sm[norm_mask], 95.0))
        tc_cal = float(np.percentile(cl_cal[norm_mask], 95.0))
        thresholds_clean_p95[m_name] = {"tc_sm": round(tc_sm, 6), "tc_cal": round(tc_cal, 6)}
        for cond in CONDITIONS_7:
            sc_sm, sc_cal = raw_scores_store[cond][m_name]
            conds_out[cond][m_name]["fpr_sm_pct"] = round(float((sc_sm[norm_mask] > tc_sm).mean() * 100.0), 2)
            conds_out[cond][m_name]["fnr_sm_pct"] = round(float((sc_sm[anom_mask] <= tc_sm).mean() * 100.0), 2)
            conds_out[cond][m_name]["fpr_cal_pct"] = round(float((sc_cal[norm_mask] > tc_cal).mean() * 100.0), 2)
            conds_out[cond][m_name]["fnr_cal_pct"] = round(float((sc_cal[anom_mask] <= tc_cal).mean() * 100.0), 2)

    rec = {
        "train_only_params": {
            "sigma_base_pix": round(float(sigma_base_pix), 6),
            "sigma_c": round(float(sigma_c), 6),
            "r18_S_sp": round(float(s_sp_r18), 4),
            "r18_H_intra": round(float(h_in_r18), 4),
            "r18_alpha_c": round(float(alpha_r18), 4),
            "mv3_S_sp": round(float(s_sp_mv3), 4),
            "mv3_H_intra": round(float(h_in_mv3), 4),
            "mv3_alpha_c": round(float(alpha_mv3), 4),
        },
        "thresholds_clean_p95": thresholds_clean_p95,
        "conditions": conds_out,
    }
    _atomic_save(cpath, rec)
    dt = time.perf_counter() - t0
    c_v4 = conds_out["clean"]["RI_SpecAD_v4_ResNet18"]
    n_v4 = conds_out["sensor_noise"]["RI_SpecAD_v4_ResNet18"]
    print(
        f"[Rob+OOD] {ds}/{cat:<12s} | Clean I_cal={c_v4['image_auroc_cal']:5.2f} PRO={c_v4['aupro_30']:5.2f} "
        f"| Noise I_cal={n_v4['image_auroc_cal']:5.2f} FPR_cal={n_v4['fpr_cal_pct']:4.1f}% FNR_cal={n_v4['fnr_cal_pct']:4.1f}% "
        f"trig={n_v4['p1_trig_pct']:5.1f}% ({dt:.1f}s)",
        flush=True,
    )

    del tr, te, mk, sp_r18_tr, opt_tr, comb_r18_tr, bk_eb_r18, bk_v4_r18, bk_v4_rot
    del sp_mv3_tr, comb_mv3_tr, bk_eb_mv3, bk_v4_mv3
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def score_images_v4_compat(
    test_feats: torch.Tensor,
    coreset_bank: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wraps score_images_v4 returning (sm_scores, maps_256, d32) for Edge_Base raw comparison."""
    sc_sm, _, mp, d32 = score_images_v4(test_feats, coreset_bank, device, batch_size=batch_size, floor_q=25.0)
    return sc_sm, mp, d32


# ---------------------------------------------------------------------------
# Section 2: Few-Shot MVTec-15 (1/2/4-shot x 3 seeds, aligned with Stage 3 seed=42)
# ---------------------------------------------------------------------------
def process_fewshot_category(cat: str, bb_r18: BackboneExtractor, device: torch.device) -> dict:
    cpath = CACHE_FS_DIR / f"mvtec__{cat}.json"
    cached = _valid_cache(cpath)
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    tr, te, mk, lb, _ = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
    mk_np = _to_np(mk)
    lb_np = _to_np(lb)

    # Pre-extract raw unpurified test spatial features once for Edge_Base
    sp_te_raw = batched_extract(bb_r18, te, device)

    fewshot_res: dict[str, dict] = {}
    for k in K_LIST:
        k_key = f"{k}-shot"
        fewshot_res[k_key] = {
            "Edge_Base_ResNet18": [],
            "RI_SpecAD_v4_ResNet18": [],
            "RI_SpecAD_v4_ResNet18_RotAug": [],
            "seeds": SEEDS,
        }
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            idx = rng.choice(len(tr), size=min(k, len(tr)), replace=False)
            tr_k = tr[idx]

            # Edge_Base (unpurified, matching v2/v3 Edge_Base)
            sp_trk_raw = batched_extract(bb_r18, tr_k, device)
            bk_eb = sample_patches_and_coreset(sp_trk_raw, target_n=min(2048, sp_trk_raw.shape[0] * 1024), seed=sd, device=device)
            eb_sm, eb_mp, eb_d32 = score_images_v4_compat(sp_te_raw, bk_eb, device)
            eb_met, _ = eval_scores_edge_base(eb_sm, eb_d32, eb_mp, mk_np, lb_np, device)
            fewshot_res[k_key]["Edge_Base_ResNet18"].append(eb_met)

            # v4 (P1_Guided baseline + Theory_T1 alpha_c from tr_k)
            sigma_pix_k = estimate_train_pixel_noise_baseline(tr_k, device, q=0.95, batch_size=16)
            sigma_c_k = estimate_train_noise_baseline(tr_k, device, q=0.90, batch_size=16)
            _, _, alpha_k = compute_adaptive_alpha_details(sp_trk_raw, mode=ALPHA_MODE_V4)
            opt_trk = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c_k, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                tr_k,
                device,
            )
            comb_trk = combine_spatial_optical(sp_trk_raw, opt_trk, alpha_k)

            # Purify test set under sigma_pix_k
            te_pur_k, trig_te_k = batched_p1_purify(te, sigma_pix_k, device)
            if trig_te_k == 0.0:
                sp_te_pur_k = sp_te_raw
            else:
                sp_te_pur_k = batched_extract(bb_r18, te_pur_k, device)
            opt_te_pur_k = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c_k, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                te_pur_k,
                device,
            )
            comb_te_pur_k = combine_spatial_optical(sp_te_pur_k, opt_te_pur_k, alpha_k)

            bk_v4 = sample_patches_and_coreset(comb_trk, target_n=min(2048, comb_trk.shape[0] * 1024), seed=sd, device=device)
            v4_sm, v4_cal, v4_mp, _ = score_images_v4(comb_te_pur_k, bk_v4, device, floor_q=25.0)
            v4_met = eval_scores_v4(v4_sm, v4_cal, v4_mp, mk_np, lb_np, device)
            v4_met["p1_trig_pct"] = trig_te_k
            fewshot_res[k_key]["RI_SpecAD_v4_ResNet18"].append(v4_met)

            # v4 RotAug
            bk_rot = build_rotaug_bank_v4(
                bb_r18, tr_k, sigma_c_k, alpha_k, device,
                seed=sd, target_n=min(2048, comb_trk.shape[0] * 4 * 1024),
            )
            rot_sm, rot_cal, rot_mp, _ = score_images_v4(comb_te_pur_k, bk_rot, device, floor_q=25.0)
            rot_met = eval_scores_v4(rot_sm, rot_cal, rot_mp, mk_np, lb_np, device)
            rot_met["p1_trig_pct"] = trig_te_k
            fewshot_res[k_key]["RI_SpecAD_v4_ResNet18_RotAug"].append(rot_met)

            del eb_mp, v4_mp, rot_mp, bk_eb, bk_v4, bk_rot, sp_trk_raw, opt_trk, comb_trk
            del te_pur_k, opt_te_pur_k, comb_te_pur_k
            if trig_te_k != 0.0:
                del sp_te_pur_k

    out = {"fewshot": fewshot_res}
    _atomic_save(cpath, out)
    r4 = fewshot_res["4-shot"]["RI_SpecAD_v4_ResNet18"][0]
    r4_rot = fewshot_res["4-shot"]["RI_SpecAD_v4_ResNet18_RotAug"][0]
    print(
        f"[FewShot] mvtec/{cat:<11s} | 4-shot(s42): v4 I_sm={r4['image_auroc_sm']:5.2f} I_cal={r4['image_auroc_cal']:5.2f} "
        f"PRO={r4['aupro_30']:5.2f} | RotAug I_cal={r4_rot['image_auroc_cal']:5.2f} PRO={r4_rot['aupro_30']:5.2f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    del tr, te, mk, sp_te_raw
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Section 3: Idle Same-Machine Latency (Clean Fast-Path vs Noise Triggered) & Footprint
# ---------------------------------------------------------------------------
def _ckpt_mb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024.0 * 1024.0)


@torch.no_grad()
def _single_image_v4_step(
    x: torch.Tensor,
    bb: BackboneExtractor,
    bank: torch.Tensor,
    gauss_k: torch.Tensor,
    sigma_base_pix: float,
    sigma_c: float,
    alpha_c: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_pur, _ = apply_p1_guided_purify(x, sigma_base_pix=sigma_base_pix, gate_mult=1.25)
    f_sp = bb(x_pur)
    f_opt = extract_optical_minimal_enphot(x_pur, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
    feat = combine_spatial_optical(f_sp, f_opt, alpha_c)
    b, c, gh, gw = feat.shape
    flat = feat.permute(0, 2, 3, 1).reshape(-1, c)
    dists = torch.cdist(flat, bank).min(dim=1).values.view(b, 1, gh, gw)
    # Compute calibrated floor p25 score on 32x32 map + 256x256 smoothed map peak
    dflat = dists.reshape(b, -1)
    k_idx = max(1, min(dflat.shape[1], int(round(0.25 * (dflat.shape[1] - 1))) + 1))
    floor_val = torch.kthvalue(dflat, k_idx, dim=1).values
    cal_score = dflat.max(dim=1).values - floor_val
    up = F.interpolate(dists, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), gauss_k)
    return sm.amax(dim=(1, 2, 3)), cal_score


def measure_idle_latency_and_footprint_v4(device: torch.device) -> dict:
    print("\n=== Section 3: Idle Same-Machine Latency (Clean Fast-Path vs Noise-Triggered) & Footprint ===", flush=True)
    orig_threads = torch.get_num_threads()
    rng_g = torch.Generator(device="cpu").manual_seed(777)
    x_clean_cpu = torch.clamp(0.5 + 0.002 * torch.randn(1, 3, IMG_SIZE, IMG_SIZE, generator=rng_g), 0.0, 1.0)
    x_noisy_cpu = torch.clamp(0.5 + 0.045 * torch.randn(1, 3, IMG_SIZE, IMG_SIZE, generator=rng_g), 0.0, 1.0)
    sigma_base_pix = 0.015  # Clean passes (< 1.25 * 0.015), Noisy triggers P1_Guided (> 1.25 * 0.015)

    specs = [
        ("RI_SpecAD_v4_MobileNetV3", "mobilenet_v3", 80),
        ("RI_SpecAD_v4_ResNet18", "resnet18", 392),
        ("Heavy_RISpecAD_v4_WRN50", "wide_resnet50", 1544),
    ]
    res = {}

    for mname, arch, expected_dim in specs:
        bb_gpu = BackboneExtractor(arch, device)
        params_m = sum(p.numel() for p in bb_gpu.parameters()) / 1e6
        ckpt_mb = _ckpt_mb(bb_gpu)
        bank_gpu = F.normalize(torch.randn(2048, expected_dim, device=device), p=2, dim=1)
        bank_mb = bank_gpu.numel() * 4 / (1024.0 * 1024.0)
        gk_gpu = _gaussian_kernel2d(15, 4.0, device)

        # Verify clean doesn't trigger and noisy triggers 100%
        _, trig_clean = apply_p1_guided_purify(x_clean_cpu.to(device), sigma_base_pix=sigma_base_pix, gate_mult=1.25)
        _, trig_noisy = apply_p1_guided_purify(x_noisy_cpu.to(device), sigma_base_pix=sigma_base_pix, gate_mult=1.25)

        def _bench_gpu(x_in: torch.Tensor) -> float:
            for _ in range(15):
                _single_image_v4_step(x_in, bb_gpu, bank_gpu, gk_gpu, sigma_base_pix, 0.02, 0.25)
            torch.cuda.synchronize()
            ts = []
            for _ in range(60):
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                _single_image_v4_step(x_in, bb_gpu, bank_gpu, gk_gpu, sigma_base_pix, 0.02, 0.25)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t1) * 1000.0)
            return float(np.median(ts))

        gpu_clean_ms = _bench_gpu(x_clean_cpu.to(device))
        gpu_trig_ms = _bench_gpu(x_noisy_cpu.to(device))

        # Offline calibration time check on 200 images (P1 baseline + Theory_T1 + EN-PHOT + Coreset)
        cal_imgs = torch.clamp(0.5 + 0.01 * torch.randn(200, 3, IMG_SIZE, IMG_SIZE, generator=rng_g), 0.0, 1.0)
        torch.cuda.synchronize()
        tb0 = time.perf_counter()
        s_pix = estimate_train_pixel_noise_baseline(cal_imgs, device, q=0.95, batch_size=16)
        cal_pur, _ = batched_p1_purify(cal_imgs, s_pix, device)
        s_c = estimate_train_noise_baseline(cal_pur, device, q=0.90, batch_size=16)
        sp_cal = batched_extract(bb_gpu, cal_pur, device)
        _, _, a_c = compute_adaptive_alpha_details(sp_cal, mode=ALPHA_MODE_V4)
        opt_cal = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=s_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            cal_pur,
            device,
        )
        comb_cal = combine_spatial_optical(sp_cal, opt_cal, a_c)
        _ = sample_patches_and_coreset(comb_cal, target_n=2048, seed=42, device=device)
        torch.cuda.synchronize()
        build_200_sec = time.perf_counter() - tb0

        del bb_gpu, bank_gpu, gk_gpu, cal_imgs, cal_pur, sp_cal, opt_cal, comb_cal
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Pure CPU latency (8T & 1T)
        cpu_dev = torch.device("cpu")
        bb_cpu = BackboneExtractor(arch, cpu_dev)
        bank_cpu = F.normalize(torch.randn(2048, expected_dim, device=cpu_dev), p=2, dim=1)
        gk_cpu = _gaussian_kernel2d(15, 4.0, cpu_dev)

        def _bench_cpu(n_threads: int, x_in: torch.Tensor) -> float:
            torch.set_num_threads(n_threads)
            for _ in range(5):
                _single_image_v4_step(x_in, bb_cpu, bank_cpu, gk_cpu, sigma_base_pix, 0.02, 0.25)
            ts = []
            for _ in range(25):
                t1 = time.perf_counter()
                _single_image_v4_step(x_in, bb_cpu, bank_cpu, gk_cpu, sigma_base_pix, 0.02, 0.25)
                ts.append((time.perf_counter() - t1) * 1000.0)
            return float(np.median(ts))

        cpu_8t_clean_ms = _bench_cpu(8, x_clean_cpu)
        cpu_8t_trig_ms = _bench_cpu(8, x_noisy_cpu)
        cpu_1t_clean_ms = _bench_cpu(1, x_clean_cpu)
        cpu_1t_trig_ms = _bench_cpu(1, x_noisy_cpu)

        del bb_cpu, bank_cpu, gk_cpu
        gc.collect()

        res[mname] = {
            "clean_gate_trig_pct": trig_clean,
            "noisy_gate_trig_pct": trig_noisy,
            "build_sec_200imgs": round(float(build_200_sec), 3),
            "latency": {
                "gpu_clean_ms": round(gpu_clean_ms, 2),
                "gpu_clean_fps": round(1000.0 / gpu_clean_ms, 1),
                "gpu_trig_ms": round(gpu_trig_ms, 2),
                "gpu_trig_fps": round(1000.0 / gpu_trig_ms, 1),
                "cpu_8t_clean_ms": round(cpu_8t_clean_ms, 2),
                "cpu_8t_clean_fps": round(1000.0 / cpu_8t_clean_ms, 2),
                "cpu_8t_trig_ms": round(cpu_8t_trig_ms, 2),
                "cpu_8t_trig_fps": round(1000.0 / cpu_8t_trig_ms, 2),
                "cpu_8t_p1_overhead_ms": round(cpu_8t_trig_ms - cpu_8t_clean_ms, 2),
                "cpu_1t_clean_ms": round(cpu_1t_clean_ms, 2),
                "cpu_1t_clean_fps": round(1000.0 / cpu_1t_clean_ms, 2),
                "cpu_1t_trig_ms": round(cpu_1t_trig_ms, 2),
                "cpu_1t_trig_fps": round(1000.0 / cpu_1t_trig_ms, 2),
                "cpu_1t_p1_overhead_ms": round(cpu_1t_trig_ms - cpu_1t_clean_ms, 2),
            },
            "footprint": {
                "backbone_params_m": round(float(params_m), 3),
                "total_params_m": round(float(params_m), 3),
                "feat_dim": expected_dim,
                "backbone_ckpt_mb": round(float(ckpt_mb), 3),
                "bank_or_head_mb": round(float(bank_mb), 4),
                "p1_mechc_extra_mb": 0.0,
                "total_deploy_mb": round(float(ckpt_mb + bank_mb), 3),
            },
        }
        print(
            f"  [{mname}] CPU-8T clean={cpu_8t_clean_ms:.2f}ms ({1000.0/cpu_8t_clean_ms:.1f} FPS) "
            f"| trig={cpu_8t_trig_ms:.2f}ms (+{cpu_8t_trig_ms - cpu_8t_clean_ms:.2f}ms) "
            f"| CPU-1T clean={cpu_1t_clean_ms:.2f}ms trig={cpu_1t_trig_ms:.2f}ms "
            f"| Deploy={ckpt_mb + bank_mb:.2f} MB",
            flush=True,
        )

    torch.set_num_threads(orig_threads)
    return res


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Mainline v4 Robustness + OOD Noise + Drift + Few-Shot + Latency on {device}", flush=True)

    backbones = {
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    # 1. 18-cat x 7 conditions
    rob_per_cat_v4 = {}
    for ds, cat in ALL_ITEMS:
        rob_per_cat_v4[f"{ds}/{cat}"] = process_rob_category(ds, cat, backbones, device)

    # 2. MVTec-15 1/2/4-shot x 3 seeds
    del backbones["mobilenet_v3"]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fs_per_cat_v4 = {}
    for cat in MVTEC_ALL:
        fs_per_cat_v4[cat] = process_fewshot_category(cat, backbones["resnet18"], device)

    del backbones
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load frozen v3 & Stage 3 baselines read-only for parity & direct comparison
    ref_v3_rob = json.loads(REF_ROB_V3_JSON.read_text(encoding="utf-8"))
    ref_mod_v3 = json.loads(REF_MOD_V3_JSON.read_text(encoding="utf-8"))

    # Verify Edge_Base_ResNet18 parity on standard 5 conditions vs frozen v3
    parity_diffs = []
    for ds, cat in ALL_ITEMS:
        ck = f"{ds}/{cat}"
        for cond in STD_CONDITIONS_5:
            cur_eb = rob_per_cat_v4[ck]["conditions"][cond]["Edge_Base_ResNet18"]
            v3_eb = ref_v3_rob["per_category_robustness"][ck]["conditions"][cond]["Edge_Base_ResNet18"]
            parity_diffs.append(abs(cur_eb["image_auroc_sm"] - v3_eb["image_auroc"]))
            parity_diffs.append(abs(cur_eb["pixel_auroc"] - v3_eb["pixel_auroc"]))
            parity_diffs.append(abs(cur_eb["pixel_ap"] - v3_eb["pixel_ap"]))
            parity_diffs.append(abs(cur_eb["aupro_30"] - v3_eb["aupro_30"]))
    max_eb_parity_diff = round(float(max(parity_diffs)), 4)

    # Aggregate 18-cat Robustness + OOD + Drift macro summaries
    rob_models = [
        "Edge_Base_ResNet18",
        "RI_SpecAD_v4_ResNet18",
        "RI_SpecAD_v4_ResNet18_RotAug",
        "Edge_Base_MobileNetV3",
        "RI_SpecAD_v4_MobileNetV3",
    ]
    groups = {
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "MVTec_All_15": [f"mvtec/{c}" for c in MVTEC_ALL],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
    }

    robust_macro = {}
    for gname, keys in groups.items():
        robust_macro[gname] = {}
        for cond in CONDITIONS_7:
            robust_macro[gname][cond] = {
                m: {
                    met: round(float(np.mean([rob_per_cat_v4[ck]["conditions"][cond][m][met] for ck in keys])), 2)
                    for met in MET_KEYS_DRIFT
                }
                for m in rob_models
            }
            # Attach frozen Stage 3 modern baselines + v3 reference on standard 5 conditions (ranking metrics)
            if cond in STD_CONDITIONS_5:
                v3_r18 = {
                    met_out: round(float(np.mean([
                        ref_v3_rob["per_category_robustness"][ck]["conditions"][cond]["RI_SpecAD_v3_ResNet18"][met_src]
                        for ck in keys
                    ])), 2)
                    for met_out, met_src in [
                        ("image_auroc_sm", "image_auroc"),
                        ("pixel_auroc", "pixel_auroc"),
                        ("pixel_ap", "pixel_ap"),
                        ("aupro_30", "aupro_30"),
                    ]
                }
                robust_macro[gname][cond]["Ref_v3_ResNet18"] = v3_r18
                for mod_key, cat_store_key in [("SimpleNet_WRN50", "per_category_full_simplenet"), ("EfficientAD_S", "per_category_full_efficientad_s")]:
                    cat_store = ref_mod_v3[cat_store_key]
                    robust_macro[gname][cond][f"Ref_{mod_key}"] = {
                        met_out: round(float(np.mean([
                            (cat_store[ck]["clean"] if cond == "clean" else cat_store[ck]["degradations"][cond])[met_src]
                            for ck in keys
                        ])), 2)
                        for met_out, met_src in [
                            ("image_auroc_sm", "image_auroc"),
                            ("pixel_auroc", "pixel_auroc"),
                            ("pixel_ap", "pixel_ap"),
                            ("aupro_30", "aupro_30"),
                        ]
                    }

    # Wilcoxon signed-rank tests on Overall_18 across 7 conditions vs Edge_Base & across 5 std conditions vs Stage 3 baselines
    all_keys = groups["Overall_18"]
    rob_wilcoxon_18 = {}
    for cond in CONDITIONS_7:
        cond_w = {}
        for prop, base in [
            ("RI_SpecAD_v4_ResNet18", "Edge_Base_ResNet18"),
            ("RI_SpecAD_v4_ResNet18_RotAug", "Edge_Base_ResNet18"),
            ("RI_SpecAD_v4_MobileNetV3", "Edge_Base_MobileNetV3"),
        ]:
            cond_w[f"{prop}_vs_{base}"] = {
                met: safe_wilcoxon(
                    [rob_per_cat_v4[ck]["conditions"][cond][prop][met] for ck in all_keys],
                    [rob_per_cat_v4[ck]["conditions"][cond][base][met] for ck in all_keys],
                )
                for met in MET_KEYS
            }
        if cond in STD_CONDITIONS_5:
            # vs frozen v3
            cond_w["RI_SpecAD_v4_ResNet18_vs_Ref_v3_ResNet18"] = {
                met_v4: safe_wilcoxon(
                    [rob_per_cat_v4[ck]["conditions"][cond]["RI_SpecAD_v4_ResNet18"][met_v4] for ck in all_keys],
                    [ref_v3_rob["per_category_robustness"][ck]["conditions"][cond]["RI_SpecAD_v3_ResNet18"][met_v3] for ck in all_keys],
                )
                for met_v4, met_v3 in [
                    ("image_auroc_sm", "image_auroc"),
                    ("image_auroc_cal", "image_auroc"),
                    ("pixel_auroc", "pixel_auroc"),
                    ("pixel_ap", "pixel_ap"),
                    ("aupro_30", "aupro_30"),
                ]
            }
            for mod_key, cat_store_key in [("SimpleNet_WRN50", "per_category_full_simplenet"), ("EfficientAD_S", "per_category_full_efficientad_s")]:
                cat_store = ref_mod_v3[cat_store_key]
                cond_w[f"RI_SpecAD_v4_ResNet18_vs_Ref_{mod_key}"] = {
                    met_v4: safe_wilcoxon(
                        [rob_per_cat_v4[ck]["conditions"][cond]["RI_SpecAD_v4_ResNet18"][met_v4] for ck in all_keys],
                        [(cat_store[ck]["clean"] if cond == "clean" else cat_store[ck]["degradations"][cond])[met_v3] for ck in all_keys],
                    )
                    for met_v4, met_v3 in [
                        ("image_auroc_sm", "image_auroc"),
                        ("image_auroc_cal", "image_auroc"),
                        ("pixel_auroc", "pixel_auroc"),
                        ("pixel_ap", "pixel_ap"),
                        ("aupro_30", "aupro_30"),
                    ]
                }
        rob_wilcoxon_18[cond] = cond_w

    # Few-Shot 3-seed summary (MVTec-15 & Textures-5) + 4-shot seed=42 Stage 3 alignment
    fs_models = ["Edge_Base_ResNet18", "RI_SpecAD_v4_ResNet18", "RI_SpecAD_v4_ResNet18_RotAug"]
    fewshot_summary_3seed = {}
    for grp_lbl, cat_subset in [("MVTec_All_15", MVTEC_ALL), ("MVTec_Textures_5", MVTEC_TEXTURES)]:
        fewshot_summary_3seed[grp_lbl] = {}
        for k_val in K_LIST:
            kk = f"{k_val}-shot"
            fewshot_summary_3seed[grp_lbl][kk] = {}
            for fm in fs_models:
                seed_macros = []
                for s_idx in range(len(SEEDS)):
                    vals = [[fs_per_cat_v4[c]["fewshot"][kk][fm][s_idx][m] for m in MET_KEYS] for c in cat_subset]
                    seed_macros.append(np.mean(vals, axis=0))
                arr = np.array(seed_macros, dtype=np.float64)
                d_s = {f"{m}_mean": round(float(arr[:, i].mean()), 2) for i, m in enumerate(MET_KEYS)}
                for i, m in enumerate(MET_KEYS):
                    d_s[f"{m}_sd"] = round(float(arr[:, i].std(ddof=1)), 2)
                fewshot_summary_3seed[grp_lbl][kk][fm] = d_s

    # Seed=42 4-shot Stage 3 alignment table
    fs_4shot_seed42 = {}
    for fm in fs_models:
        fs_4shot_seed42[fm] = {
            m: round(float(np.mean([fs_per_cat_v4[c]["fewshot"]["4-shot"][fm][0][m] for c in MVTEC_ALL])), 2)
            for m in MET_KEYS
        }
    fs_4shot_seed42["Ref_RI_SpecAD_v3_ResNet18"] = ref_mod_v3["dimension3_fewshot_4shot_mvtec15"]["RI_SpecAD_v3_ResNet18"]
    fs_4shot_seed42["Ref_RI_SpecAD_v3_ResNet18_RotAug"] = ref_mod_v3["dimension3_fewshot_4shot_mvtec15"]["RI_SpecAD_v3_ResNet18_RotAug"]
    fs_4shot_seed42["Ref_SimpleNet_WRN50"] = ref_mod_v3["dimension3_fewshot_4shot_mvtec15"]["SimpleNet_WRN50"]
    fs_4shot_seed42["Ref_EfficientAD_S"] = ref_mod_v3["dimension3_fewshot_4shot_mvtec15"]["EfficientAD_S"]

    fs_4shot_seed42_wilcoxon = {}
    for prop in ["RI_SpecAD_v4_ResNet18", "RI_SpecAD_v4_ResNet18_RotAug"]:
        for ref_key, cat_store_key in [("SimpleNet_WRN50", "per_category_4shot_simplenet"), ("EfficientAD_S", "per_category_4shot_efficientad_s")]:
            c_store = ref_mod_v3[cat_store_key]
            fs_4shot_seed42_wilcoxon[f"{prop}_vs_{ref_key}"] = {
                m_v4: safe_wilcoxon(
                    [fs_per_cat_v4[c]["fewshot"]["4-shot"][prop][0][m_v4] for c in MVTEC_ALL],
                    [c_store[c]["clean"][m_ref] for c in MVTEC_ALL],
                )
                for m_v4, m_ref in [
                    ("image_auroc_sm", "image_auroc"),
                    ("image_auroc_cal", "image_auroc"),
                    ("pixel_auroc", "pixel_auroc"),
                    ("pixel_ap", "pixel_ap"),
                    ("aupro_30", "aupro_30"),
                ]
            }

    idle_latency = measure_idle_latency_and_footprint_v4(device)

    out = {
        "experiment": "Mainline RI-SpecAD v4 Robustness (18-cat 5 Std + 2 OOD Noises + Fixed-Tc Drift), Few-Shot, Idle Latency & Footprint",
        "gate_formula": "Theory_T1: alpha_c* = rho_c^2 / (2 - rho_c^2), rho_c = S_sp * H_intra",
        "purifier": "P1_Guided (5x5 reflect self-guided filter gated by 1.25x train Immerkaer p95)",
        "floor_calibration": "Mech C (raw32_sub_p25)",
        "gamma_enphot": GAMMA_ENPHOT,
        "img_size": IMG_SIZE,
        "edge_base_parity_max_abs_diff_vs_v3": max_eb_parity_diff,
        "robustness_macro_18": robust_macro,
        "robustness_wilcoxon_18": rob_wilcoxon_18,
        "fewshot_summary_mvtec_3seed": fewshot_summary_3seed,
        "fewshot_4shot_seed42_stage3_aligned": fs_4shot_seed42,
        "fewshot_4shot_seed42_wilcoxon": fs_4shot_seed42_wilcoxon,
        "idle_latency_and_footprint_v4": idle_latency,
        "reference_stage3_footprint": {
            "PaDiM_ResNet18": ref_mod_v3["dimension4_efficiency_and_footprint"]["PaDiM_ResNet18"],
            "Heavy_PatchCore_WRN50": ref_mod_v3["dimension4_efficiency_and_footprint"]["Heavy_PatchCore_WRN50"],
            "SimpleNet_WRN50": ref_mod_v3["dimension4_efficiency_and_footprint"]["SimpleNet_WRN50"],
            "EfficientAD_S": ref_mod_v3["dimension4_efficiency_and_footprint"]["EfficientAD_S"],
        },
        "per_category_robustness": rob_per_cat_v4,
        "per_category_fewshot": fs_per_cat_v4,
        "total_runtime_sec": round(float(time.perf_counter() - t_start), 2),
    }
    out["has_nan_or_inf"] = check_nan_inf(out)
    _atomic_save(OUT_JSON, out)
    print(f"\nSaved {OUT_JSON} (has_nan_or_inf={out['has_nan_or_inf']}, total={out['total_runtime_sec']}s, edge_parity_diff={max_eb_parity_diff})", flush=True)


if __name__ == "__main__":
    main()
