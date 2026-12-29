from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import wilcoxon
from torchvision import transforms

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from ri_specad import (
    BackboneExtractor,
    IMAGENET_EXTS,
    IMG_SIZE,
    _find_matching_mask,
    combine_spatial_optical,
    compute_aupro_30,
    compute_spatial_stationarity_index,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_minimal_enphot,
    greedy_coreset_subsample,
    load_ad_category,
    sample_patches_and_coreset,
    score_images,
    set_seed,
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
CACHE_DIR = ROOT / "02_清洗后缓存" / "audit_coh_h2_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"

REF_18_JSON = RESULTS_DIR / "full_benchmark_v2_mvtec15_btad3.json"
REF_MPDD_JSON = RESULTS_DIR / "benchmark_mpdd_v2.json"
REF_ROB_JSON = RESULTS_DIR / "robustness_fewshot_latency_v2.json"
OUT_JSON = RESULTS_DIR / "audit_coh_h2_promotion.json"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
MVTEC_ALL = MVTEC_TEXTURES + MVTEC_OBJECTS
BTAD_CATS = ["01", "02", "03"]
MPDD_CATS = ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"]

ITEMS_18 = [("mvtec", c) for c in MVTEC_ALL] + [("btad", c) for c in BTAD_CATS]
ITEMS_24 = ITEMS_18 + [("mpdd", c) for c in MPDD_CATS]

DEG_CONDITIONS = ["clean", "specular_glare", "defocus_blur", "sensor_noise"]
GAMMA_ENPHOT = 4.0
MET_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]


@torch.no_grad()
def compute_adaptive_alpha_coh_h2(sp_tr_feats: torch.Tensor) -> tuple[float, float, float]:
    """
    Strictly train-only, zero-label, parameter-free, D4-invariant coherence-gated optical weight:
      alpha_c = 0.60 * (S_sp * H_intra)^2
    where H_intra = E_n[||mean_u(f_{n,u})||_2^2] = 1 - V_intra.
    """
    n_img = int(sp_tr_feats.shape[0])
    if n_img < 2:
        return 0.0, 1.0, 0.25
    s_sp = compute_spatial_stationarity_index(sp_tr_feats)
    mu_img = sp_tr_feats.mean(dim=(2, 3))
    h_intra = float(np.clip(float((mu_img ** 2).sum(dim=1).mean().item()), 0.0, 1.0))
    alpha_c = float(0.60 * ((s_sp * h_intra) ** 2))
    return s_sp, h_intra, alpha_c


def load_category_24(dataset: str, cat: str):
    if dataset != "mpdd":
        return load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)

    cdir = RAW_DIR / "mpdd" / cat
    tf_img = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    tf_mask = transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.NEAREST)

    train_dir = cdir / "train"
    train_sub = next((p for p in sorted(train_dir.iterdir()) if p.is_dir()), train_dir)
    train_paths = sorted([p for p in train_sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGENET_EXTS])
    train_imgs = []
    for p in train_paths:
        with Image.open(p) as im:
            train_imgs.append(tf_img(im.convert("RGB")))

    test_imgs, test_masks, test_labels, test_subtypes = [], [], [], []
    gt_dir = cdir / "ground_truth"
    for sub in sorted((cdir / "test").iterdir()):
        if not sub.is_dir():
            continue
        is_good = sub.name.lower() in ("good", "ok")
        is_anom = 0 if is_good else 1
        for p in sorted([q for q in sub.iterdir() if q.is_file() and q.suffix.lower() in IMAGENET_EXTS]):
            with Image.open(p) as im:
                test_imgs.append(tf_img(im.convert("RGB")))
            if is_anom == 0:
                m = torch.zeros((IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
            else:
                mp = _find_matching_mask(gt_dir, sub.name, p.stem)
                if mp is None:
                    raise FileNotFoundError(f"Missing GT mask for mpdd/{cat}/{sub.name}/{p.name}")
                with Image.open(mp) as mim:
                    m_pil = tf_mask(mim.convert("L"))
                    m = (torch.from_numpy(np.array(m_pil)) > 127).to(torch.uint8)
            test_masks.append(m)
            test_labels.append(is_anom)
            test_subtypes.append(sub.name)

    return (
        torch.stack(train_imgs, dim=0),
        torch.stack(test_imgs, dim=0),
        torch.stack(test_masks, dim=0),
        np.array(test_labels, dtype=np.int64),
        test_subtypes,
    )


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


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


def process_category(dataset: str, cat: str, backbones: dict, device: torch.device) -> dict:
    ck = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {ck}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_category_24(dataset, cat)
    masks_clean = mk.numpy()

    sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
    opt_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr, device,
    )

    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    s_sp_r18, h_r18, alpha_r18 = compute_adaptive_alpha_coh_h2(sp_r18_tr)
    bank_r18 = sample_patches_and_coreset(combine_spatial_optical(sp_r18_tr, opt_tr, alpha_r18), target_n=2048, seed=42, device=device)
    del sp_r18_tr

    sp_mb_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    s_sp_mb, h_mb, alpha_mb = compute_adaptive_alpha_coh_h2(sp_mb_tr)
    bank_mb = sample_patches_and_coreset(combine_spatial_optical(sp_mb_tr, opt_tr, alpha_mb), target_n=2048, seed=42, device=device)
    del sp_mb_tr, opt_tr

    conds_to_run = DEG_CONDITIONS if dataset != "mpdd" else ["clean"]
    cond_res = {}
    for cond in conds_to_run:
        te_c, mk_c = apply_optical_degradation(te, masks_clean, cond, device)
        opt_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te_c, device,
        )
        sp_r18_te = batched_extract(backbones["resnet18"], te_c, device)
        sp_mb_te = batched_extract(backbones["mobilenet_v3"], te_c, device)

        cond_res[cond] = {
            "Coh_H2_ResNet18": score_and_metrics(combine_spatial_optical(sp_r18_te, opt_te, alpha_r18), bank_r18, mk_c, lb, device),
            "Coh_H2_MobileNetV3": score_and_metrics(combine_spatial_optical(sp_mb_te, opt_te, alpha_mb), bank_mb, mk_c, lb, device),
        }
        del te_c, opt_te, sp_r18_te, sp_mb_te

    del tr, te, mk, masks_clean, bank_r18, bank_mb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rec = {
        "dataset": dataset,
        "category": cat,
        "train_only_params": {
            "sigma_base_c": round(sigma_base_c, 6),
            "S_sp_r18": round(s_sp_r18, 5),
            "H_intra_r18": round(h_r18, 5),
            "alpha_coh_h2_r18": round(alpha_r18, 5),
            "S_sp_mb": round(s_sp_mb, 5),
            "H_intra_mb": round(h_mb, 5),
            "alpha_coh_h2_mb": round(alpha_mb, 5),
        },
        "conditions": cond_res,
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    cl_r18 = cond_res["clean"]["Coh_H2_ResNet18"]
    cl_mb = cond_res["clean"]["Coh_H2_MobileNetV3"]
    gl_str = f" | GlareR18={cond_res['specular_glare']['Coh_H2_ResNet18']['image_auroc']:5.2f}%" if "specular_glare" in cond_res else ""
    ns_str = f" | NoiseR18={cond_res['sensor_noise']['Coh_H2_ResNet18']['image_auroc']:5.2f}%" if "sensor_noise" in cond_res else ""
    print(
        f"  [{ck:18s}] a_r18={alpha_r18:.3f} (H={h_r18:.3f}) | Clean R18={cl_r18['image_auroc']:6.2f}/{cl_r18['pixel_ap']:5.2f} "
        f"| MNv3={cl_mb['image_auroc']:6.2f}/{cl_mb['pixel_ap']:5.2f}{gl_str}{ns_str} ({rec['elapsed_sec']}s)",
        flush=True,
    )
    return rec


def _apply_d4(t: torch.Tensor, gid: int) -> torch.Tensor:
    if gid == 0:
        return t
    if gid in (1, 2, 3):
        return torch.rot90(t, gid, (-2, -1))
    tf = torch.flip(t, (-1,))
    return tf if gid == 4 else torch.rot90(tf, gid - 4, (-2, -1))


@torch.no_grad()
def run_math_audits_coh_h2(bb_r18: BackboneExtractor, device: torch.device) -> dict:
    # 1. D4 Invariance of H_intra + D4 Equivariance of 8-d EN-PHOT on screw[:20]
    _, te_imgs, _, _, _ = load_ad_category("mvtec", RAW_DIR, "screw", img_size=256)
    sample = te_imgs[:20].to(device)
    sp_base = bb_r18(sample)
    s0, h0, a0 = compute_adaptive_alpha_coh_h2(sp_base)
    opt_base = extract_optical_minimal_enphot(sample, sigma_base=0.01, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))

    max_diff_s_sp_d4 = 0.0
    max_diff_h_intra_d4 = 0.0
    max_diff_alpha_d4 = 0.0
    worst_opt_rel_l2 = 0.0
    worst_opt_cos = 1.0
    d4_names = ["id", "rot_90", "rot_180", "rot_270", "hflip", "hflip_rot90", "hflip_rot180", "hflip_rot270"]
    per_d4 = {}

    for gid in range(1, 8):
        s_g, h_g, a_g = compute_adaptive_alpha_coh_h2(_apply_d4(sp_base, gid))
        max_diff_s_sp_d4 = max(max_diff_s_sp_d4, abs(s_g - s0))
        max_diff_h_intra_d4 = max(max_diff_h_intra_d4, abs(h_g - h0))
        max_diff_alpha_d4 = max(max_diff_alpha_d4, abs(a_g - a0))

        opt_rot_in = extract_optical_minimal_enphot(_apply_d4(sample, gid), sigma_base=0.01, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
        opt_rot_out = _apply_d4(opt_base, gid)
        rel_err = float(torch.linalg.norm(opt_rot_in - opt_rot_out) / (torch.linalg.norm(opt_rot_out) + 1e-12))
        cos_sim = float(torch.sum(opt_rot_in * opt_rot_out, dim=1).mean().item())
        worst_opt_rel_l2 = max(worst_opt_rel_l2, rel_err)
        worst_opt_cos = min(worst_opt_cos, cos_sim)
        per_d4[d4_names[gid]] = {"opt_rel_l2_err": round(rel_err, 8), "opt_cos_sim": round(cos_sim, 8), "alpha_abs_diff": round(abs(a_g - a0), 10)}

    # 2. Full-pipeline differential leakage probe on mvtec/metal_nut
    set_seed(42)
    tr_mn, te_mn, _, _, _ = load_ad_category("mvtec", RAW_DIR, "metal_nut", img_size=256)
    tr_sub = tr_mn[:24]
    te_sub = te_mn[:16].clone()

    def run_once(te_tensor: torch.Tensor):
        sig_b = estimate_train_noise_baseline(tr_sub, device, q=0.90, batch_size=16)
        sp_tr = bb_r18(tr_sub.to(device))
        ssp, hin, alp = compute_adaptive_alpha_coh_h2(sp_tr)
        opt_tr = extract_optical_minimal_enphot(tr_sub.to(device), sigma_base=sig_b, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
        tr_f = combine_spatial_optical(sp_tr, opt_tr, alp)
        all_p = tr_f.permute(0, 2, 3, 1).reshape(-1, tr_f.shape[1])
        bank = greedy_coreset_subsample(all_p, target_n=1024, seed=42)

        sp_te = bb_r18(te_tensor.to(device))
        opt_te = extract_optical_minimal_enphot(te_tensor.to(device), sigma_base=sig_b, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
        te_f = combine_spatial_optical(sp_te, opt_te, alp)
        img_s, maps = score_images(te_f, bank, device)
        return sig_b, ssp, hin, alp, bank.cpu().numpy(), img_s, maps

    sig_a, ssp_a, hin_a, alp_a, bank_a, s_a, m_a = run_once(te_sub)
    te_pert = te_sub.clone()
    te_pert[0] = torch.clamp(1.0 - te_pert[0] * 0.5 + 0.25, 0.0, 1.0)
    sig_b, ssp_b, hin_b, alp_b, bank_b, s_b, m_b = run_once(te_pert)

    leakage = {
        "max_diff_sigma_base": float(abs(sig_b - sig_a)),
        "max_diff_s_sp": float(abs(ssp_b - ssp_a)),
        "max_diff_h_intra": float(abs(hin_b - hin_a)),
        "max_diff_alpha_c": float(abs(alp_b - alp_a)),
        "max_diff_bank": float(np.max(np.abs(bank_b - bank_a))),
        "max_diff_other_test_scores": float(np.max(np.abs(s_b[1:] - s_a[1:]))),
        "max_diff_other_test_maps": float(np.max(np.abs(m_b[1:] - m_a[1:]))),
        "perturbed_sample0_score_delta": round(float(abs(s_b[0] - s_a[0])), 6),
    }
    leakage["passed"] = bool(
        leakage["max_diff_sigma_base"] == 0.0
        and leakage["max_diff_s_sp"] == 0.0
        and leakage["max_diff_h_intra"] == 0.0
        and leakage["max_diff_alpha_c"] == 0.0
        and leakage["max_diff_bank"] == 0.0
        and leakage["max_diff_other_test_scores"] == 0.0
        and leakage["max_diff_other_test_maps"] == 0.0
        and leakage["perturbed_sample0_score_delta"] > 0.0
    )

    return {
        "d4_invariance_and_equivariance": {
            "h_intra_feature_grid_max_abs_diff": round(max_diff_h_intra_d4, 10),
            "s_sp_feature_grid_max_abs_diff": round(max_diff_s_sp_d4, 10),
            "alpha_coh_h2_feature_grid_max_abs_diff": round(max_diff_alpha_d4, 10),
            "opt_worst_rel_l2_err": round(worst_opt_rel_l2, 8),
            "opt_worst_cos_sim": round(worst_opt_cos, 8),
            "passed_d4": bool(max_diff_alpha_d4 < 1e-6 and worst_opt_rel_l2 <= 1e-4),
            "per_d4": per_d4,
        },
        "differential_leakage_probe": leakage,
    }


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

    print(f"Full Promotion Audit for Coh_H2 on {device} (24-cat Clean + 18-cat Degradations + D4/Leakage)", flush=True)
    backbones = {
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    per_cat = {}
    for ds, cat in ITEMS_24:
        per_cat[f"{ds}/{cat}"] = process_category(ds, cat, backbones, device)

    math_audits = run_math_audits_coh_h2(backbones["resnet18"], device)

    del backbones
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load frozen references (read-only)
    ref_18 = json.loads(REF_18_JSON.read_text(encoding="utf-8"))["per_category"]
    ref_mpdd = json.loads(REF_MPDD_JSON.read_text(encoding="utf-8"))["per_category_mpdd"]
    ref_rob = json.loads(REF_ROB_JSON.read_text(encoding="utf-8"))["per_category_robustness"]

    def get_clean_metrics(ck: str, model_key: str) -> dict:
        if model_key.startswith("Coh_H2"):
            return per_cat[ck]["conditions"]["clean"][model_key]
        if ck.startswith("mpdd/"):
            return ref_mpdd[ck]["metrics"][model_key]
        return ref_18[ck]["metrics"][model_key]

    def get_deg_metrics(ck: str, cond: str, model_key: str) -> dict:
        if model_key.startswith("Coh_H2"):
            return per_cat[ck]["conditions"][cond][model_key]
        return ref_rob[ck]["conditions"][cond][model_key]

    clean_groups = {
        "Overall_24": [f"{ds}/{c}" for ds, c in ITEMS_24],
        "Overall_18": [f"{ds}/{c}" for ds, c in ITEMS_18],
        "MVTec_All_15": [f"mvtec/{c}" for c in MVTEC_ALL],
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "MPDD_6": [f"mpdd/{c}" for c in MPDD_CATS],
        "Screw_1": ["mvtec/screw"],
    }
    clean_models = [
        "Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18", "Coh_H2_ResNet18",
        "Edge_Base_MobileNetV3", "RI_SpecAD_v2_MobileNetV3", "Coh_H2_MobileNetV3",
    ]
    clean_macro = {}
    for gn, keys in clean_groups.items():
        clean_macro[gn] = {
            m: {met: round(float(np.mean([get_clean_metrics(ck, m)[met] for ck in keys])), 2) for met in MET_KEYS}
            for m in clean_models
        }

    clean_wilcoxon = {}
    for gn in ["Overall_24", "Overall_18", "MVTec_Textures_5", "MPDD_6"]:
        keys = clean_groups[gn]
        clean_wilcoxon[gn] = {}
        for base_m, prop_m in [
            ("Edge_Base_ResNet18", "Coh_H2_ResNet18"),
            ("RI_SpecAD_v2_ResNet18", "Coh_H2_ResNet18"),
            ("Edge_Base_MobileNetV3", "Coh_H2_MobileNetV3"),
            ("RI_SpecAD_v2_MobileNetV3", "Coh_H2_MobileNetV3"),
        ]:
            clean_wilcoxon[gn][f"{prop_m}_vs_{base_m}"] = {
                met: safe_wilcoxon(
                    [get_clean_metrics(ck, prop_m)[met] for ck in keys],
                    [get_clean_metrics(ck, base_m)[met] for ck in keys],
                )
                for met in MET_KEYS
            }

    deg_groups = {
        "Overall_18": clean_groups["Overall_18"],
        "MVTec_Textures_5": clean_groups["MVTec_Textures_5"],
    }
    deg_macro = {}
    deg_wilcoxon = {}
    for gn, keys in deg_groups.items():
        deg_macro[gn] = {}
        for cond in DEG_CONDITIONS:
            deg_macro[gn][cond] = {
                m: {met: round(float(np.mean([get_deg_metrics(ck, cond, m)[met] for ck in keys])), 2) for met in MET_KEYS}
                for m in clean_models
            }
    for cond in DEG_CONDITIONS:
        keys = deg_groups["Overall_18"]
        deg_wilcoxon[cond] = {}
        for base_m, prop_m in [
            ("Edge_Base_ResNet18", "Coh_H2_ResNet18"),
            ("RI_SpecAD_v2_ResNet18", "Coh_H2_ResNet18"),
            ("Edge_Base_MobileNetV3", "Coh_H2_MobileNetV3"),
            ("RI_SpecAD_v2_MobileNetV3", "Coh_H2_MobileNetV3"),
        ]:
            deg_wilcoxon[cond][f"{prop_m}_vs_{base_m}"] = {
                met: safe_wilcoxon(
                    [get_deg_metrics(ck, cond, prop_m)[met] for ck in keys],
                    [get_deg_metrics(ck, cond, base_m)[met] for ck in keys],
                )
                for met in MET_KEYS
            }

    out = {
        "experiment": "Coh_H2_full_promotion_audit",
        "formula": "alpha_c = 0.60 * (S_sp * H_intra)^2, gamma = 4.0",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "math_audits": math_audits,
        "clean_macro": clean_macro,
        "clean_wilcoxon": clean_wilcoxon,
        "degradation_macro": deg_macro,
        "degradation_wilcoxon_18": deg_wilcoxon,
        "per_category": per_cat,
        "has_nan_or_inf": False,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out["has_nan_or_inf"] = check_nan_inf(out)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} | has_nan_or_inf={out['has_nan_or_inf']} | Peak VRAM={out['peak_vram_mb']} MB | elapsed={out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
