from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    _gaussian_kernel2d,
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


def _load_mod(name: str, filename: str):
    p = THIS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


mod05 = _load_mod("phase2_mod05", "05_run_optical_robustness_and_latency.py")
mod25 = _load_mod("pilot_v4_25", "25_pilot_v4_structural_and_floor.py")

apply_optical_degradation = mod05.apply_optical_degradation
coreset_with_indices = mod25.coreset_with_indices
gather_locked_coreset = mod25.gather_locked_coreset
score_images_with_raw32 = mod25.score_images_with_raw32

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_ROOT = ROOT / "02_清洗后缓存" / "pilot_v4_preprotection_cache"
RESULTS_DIR = ROOT / "05_实验结果"
OUT_JSON = RESULTS_DIR / "pilot_v4_physics_preprotection.json"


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

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
MVTEC_CATS = MVTEC_TEXTURES + MVTEC_OBJECTS
BTAD_CATS = ["01", "02", "03"]
MPDD_CATS = [
    "bracket_black", "bracket_brown", "bracket_white",
    "connector", "metal_plate", "tubes",
]

OVERALL_18 = [("mvtec", c) for c in MVTEC_CATS] + [("btad", c) for c in BTAD_CATS]
P2_CATS_21 = [("mvtec", c) for c in MVTEC_CATS] + [("mpdd", c) for c in MPDD_CATS]
WHITE_SAFETY_CATS = ["mvtec/pill", "mvtec/capsule", "mpdd/bracket_white", "mpdd/metal_plate"]

GAMMA_ENPHOT = 4.0
ALPHA_V3_MODE = "coh_h2_060"
METRICS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]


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


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


def eval_full(img_s: np.ndarray, maps: np.ndarray, masks: np.ndarray, lb: np.ndarray, device: torch.device) -> dict:
    iauc = exact_auroc_np(lb, img_s) * 100.0
    pauc, pap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    return {
        "image_auroc": round(float(iauc), 2),
        "pixel_auroc": round(float(pauc * 100.0), 2),
        "pixel_ap": round(float(pap * 100.0), 2),
        "aupro_30": round(float(aupro), 2),
    }


def raw32_sub_p25_scores(d32: np.ndarray) -> np.ndarray:
    flat = d32.reshape(len(d32), -1)
    return flat.max(axis=1) - np.percentile(flat, 25.0, axis=1)


# ---------------------------------------------------------------------------
# Part 1: Mechanism A Verdict (MPDD-6 Clean + mvtec/screw 3-Seed Audit)
# ---------------------------------------------------------------------------
def run_part1_mech_a_verdict(bb_r18: BackboneExtractor, device: torch.device) -> dict:
    print("\n=== Part 1: Mechanism A Verdict (MPDD-6 Clean + mvtec/screw 3-Seed Audit) ===", flush=True)
    mpdd_per_cat = {}
    for cat in MPDD_CATS:
        ck = f"mpdd/{cat}"
        tr, te, mk, lb, _ = load_ad_category("mpdd", RAW_DIR, cat, IMG_SIZE)
        lb_np, mk_np = _to_np(lb), _to_np(mk)

        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        sp_tr = batched_extract(bb_r18, tr, device)
        _, _, alpha_c = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V3_MODE)
        comb_tr = combine_spatial_optical(sp_tr, opt_tr, alpha_c)

        bank_eb, flat_eb, sel_eb = coreset_with_indices(sp_tr, target_n=2048, seed=42, device=device)
        bank_v3 = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)
        bank_anc = gather_locked_coreset(comb_tr, flat_eb, sel_eb, device=device)

        sp_te = batched_extract(bb_r18, te, device)
        opt_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te, device,
        )
        comb_te = combine_spatial_optical(sp_te, opt_te, alpha_c)

        eb_s, eb_m = score_images(sp_te, bank_eb, device)
        v3_s, v3_m = score_images(comb_te, bank_v3, device)
        an_s, an_m = score_images(comb_te, bank_anc, device)

        mpdd_per_cat[ck] = {
            "alpha_v3_r18": round(float(alpha_c), 5),
            "Edge_Base_R18": eval_full(eb_s, eb_m, mk_np, lb_np, device),
            "RI_SpecAD_v3_Indep": eval_full(v3_s, v3_m, mk_np, lb_np, device),
            "MechA_ManifoldAnchor": eval_full(an_s, an_m, mk_np, lb_np, device),
        }
        print(
            f"  [MPDD {cat:14s}] EB={mpdd_per_cat[ck]['Edge_Base_R18']['image_auroc']:5.2f} | "
            f"v3={mpdd_per_cat[ck]['RI_SpecAD_v3_Indep']['image_auroc']:5.2f} | "
            f"AnchorA={mpdd_per_cat[ck]['MechA_ManifoldAnchor']['image_auroc']:5.2f}",
            flush=True,
        )
        del tr, te, mk, lb, opt_tr, sp_tr, comb_tr, bank_eb, bank_v3, bank_anc, sp_te, opt_te, comb_te, eb_m, v3_m, an_m
        gc.collect()

    mpdd_macro = {
        m: {met: round(float(np.mean([mpdd_per_cat[f"mpdd/{c}"][m][met] for c in MPDD_CATS])), 2) for met in METRICS}
        for m in ["Edge_Base_R18", "RI_SpecAD_v3_Indep", "MechA_ManifoldAnchor"]
    }

    # mvtec/screw 3-seed audit
    tr_s, te_s, mk_s, lb_s, _ = load_ad_category("mvtec", RAW_DIR, "screw", IMG_SIZE)
    lb_snp, mk_snp = _to_np(lb_s), _to_np(mk_s)
    sigma_s = estimate_train_noise_baseline(tr_s, device, q=0.90, batch_size=16)
    opt_str = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_s, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr_s, device,
    )
    sp_str = batched_extract(bb_r18, tr_s, device)
    _, _, alpha_s = compute_adaptive_alpha_details(sp_str, mode=ALPHA_V3_MODE)
    comb_str = combine_spatial_optical(sp_str, opt_str, alpha_s)

    te_sn_d, mk_sn_d = apply_optical_degradation(te_s, mk_snp, "sensor_noise", device)
    sp_ste_c = batched_extract(bb_r18, te_s, device)
    opt_ste_c = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_s, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        te_s, device,
    )
    comb_ste_c = combine_spatial_optical(sp_ste_c, opt_ste_c, alpha_s)

    sp_ste_n = batched_extract(bb_r18, te_sn_d, device)
    opt_ste_n = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_s, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        te_sn_d, device,
    )
    comb_ste_n = combine_spatial_optical(sp_ste_n, opt_ste_n, alpha_s)

    screw_seeds = {}
    for sd in [42, 100, 2026]:
        bk_eb, fl_eb, sl_eb = coreset_with_indices(sp_str, target_n=2048, seed=sd, device=device)
        bk_v3 = sample_patches_and_coreset(comb_str, target_n=2048, seed=sd, device=device)
        bk_anc = gather_locked_coreset(comb_str, fl_eb, sl_eb, device=device)

        sd_res = {}
        for cond_name, (sp_f, cb_f, mk_cur) in [
            ("clean", (sp_ste_c, comb_ste_c, mk_snp)),
            ("sensor_noise", (sp_ste_n, comb_ste_n, mk_sn_d)),
        ]:
            eb_sc, eb_mp = score_images(sp_f, bk_eb, device)
            v3_sc, v3_mp = score_images(cb_f, bk_v3, device)
            an_sc, an_mp = score_images(cb_f, bk_anc, device)
            sd_res[cond_name] = {
                "Edge_Base_R18": eval_full(eb_sc, eb_mp, mk_cur, lb_snp, device),
                "RI_SpecAD_v3_Indep": eval_full(v3_sc, v3_mp, mk_cur, lb_snp, device),
                "MechA_ManifoldAnchor": eval_full(an_sc, an_mp, mk_cur, lb_snp, device),
            }
            del eb_mp, v3_mp, an_mp
        screw_seeds[str(sd)] = sd_res
        print(
            f"  [screw seed={sd:4d}] Clean I: EB={sd_res['clean']['Edge_Base_R18']['image_auroc']:5.2f} "
            f"v3={sd_res['clean']['RI_SpecAD_v3_Indep']['image_auroc']:5.2f} "
            f"Anc={sd_res['clean']['MechA_ManifoldAnchor']['image_auroc']:5.2f}",
            flush=True,
        )
        del bk_eb, bk_v3, bk_anc

    screw_stats = {}
    for cond_name in ["clean", "sensor_noise"]:
        screw_stats[cond_name] = {}
        for m in ["Edge_Base_R18", "RI_SpecAD_v3_Indep", "MechA_ManifoldAnchor"]:
            vals_i = [screw_seeds[str(sd)][cond_name][m]["image_auroc"] for sd in [42, 100, 2026]]
            vals_p = [screw_seeds[str(sd)][cond_name][m]["aupro_30"] for sd in [42, 100, 2026]]
            screw_stats[cond_name][m] = {
                "I_AUROC_mean": round(float(np.mean(vals_i)), 2),
                "I_AUROC_std": round(float(np.std(vals_i)), 2),
                "AUPRO_mean": round(float(np.mean(vals_p)), 2),
                "AUPRO_std": round(float(np.std(vals_p)), 2),
                "per_seed_I_AUROC": vals_i,
            }

    del tr_s, te_s, mk_s, lb_s, opt_str, sp_str, comb_str, te_sn_d, sp_ste_c, opt_ste_c, comb_ste_c, sp_ste_n, opt_ste_n, comb_ste_n
    gc.collect()
    return {
        "mpdd_6_macro": mpdd_macro,
        "mpdd_6_per_category": mpdd_per_cat,
        "screw_3seed_summary": screw_stats,
        "screw_3seed_raw": screw_seeds,
    }


# ---------------------------------------------------------------------------
# Part 2: Module P1 (Excess-Noise Adaptive Edge-Preserving Pre-Purification)
# ---------------------------------------------------------------------------
@torch.no_grad()
def estimate_pixel_noise_sigma(imgs: torch.Tensor) -> torch.Tensor:
    """D4-invariant pixel-domain Immerkaer noise std on [0,1] luminance."""
    gray = 0.299 * imgs[:, 0:1] + 0.587 * imgs[:, 1:2] + 0.114 * imgs[:, 2:3]
    k_imm = torch.tensor(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        device=imgs.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    resp = F.conv2d(gray, k_imm)
    return resp.abs().flatten(1).median(dim=1).values / (0.6745 * 6.0)


@torch.no_grad()
def generate_ood_noise(imgs: torch.Tensor, kind: str) -> torch.Tensor:
    out = torch.empty_like(imgs)
    for i in range(len(imgs)):
        g = torch.Generator().manual_seed(142 + i)
        if kind == "ood_gauss_006":
            noise = 0.06 * torch.randn(imgs[i].shape, generator=g)
            out[i] = torch.clamp(imgs[i] + noise, 0.0, 1.0)
        elif kind == "ood_poisson_gauss":
            np_rng = np.random.default_rng(242 + i)
            lam = np.clip(imgs[i].numpy(), 0.0, 1.0) * 35.0
            shot = torch.from_numpy(np_rng.poisson(lam).astype(np.float32) / 35.0)
            read = 0.025 * torch.randn(imgs[i].shape, generator=g)
            out[i] = torch.clamp(shot + read, 0.0, 1.0)
        else:
            raise ValueError(kind)
    return out


@torch.no_grad()
def _p1_wiener_fft_single(x1: torch.Tensor, sigma_e: float) -> torch.Tensor:
    """x1: [1, 3, H, W], D4-equivariant per-channel 2D Wiener shrinkage."""
    _, _, h, w = x1.shape
    mu = x1.mean(dim=(-2, -1), keepdim=True)
    xc = x1 - mu
    f_spec = torch.fft.rfft2(xc, norm="ortho")
    mag2 = f_spec.real ** 2 + f_spec.imag ** 2
    n_pow = 1.5 * (sigma_e ** 2)
    shrink = torch.clamp((mag2 - n_pow) / (mag2 + 1e-8), min=0.0, max=1.0)
    shrink[..., 0, 0] = 1.0
    rec = torch.fft.irfft2(f_spec * shrink, s=(h, w), norm="ortho") + mu
    return torch.clamp(rec, 0.0, 1.0)


@torch.no_grad()
def _p1_guided_single(x1: torch.Tensor, sigma_e: float) -> torch.Tensor:
    """x1: [1, 3, H, W], 5x5 reflect self-guided filter (r=2)."""
    eps = 2.0 * (sigma_e ** 2)
    box = lambda t: F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    m_i = box(x1)
    m_ii = box(x1 * x1)
    var_i = torch.clamp(m_ii - m_i * m_i, min=0.0)
    a = var_i / (var_i + eps + 1e-8)
    b = (1.0 - a) * m_i
    q = box(a) * x1 + box(b)
    return torch.clamp(q, 0.0, 1.0)


@torch.no_grad()
def _p1_bilateral_single(x1: torch.Tensor, sigma_e: float) -> torch.Tensor:
    """x1: [1, 3, H, W], 5x5 reflect-padded RGB bilateral filter."""
    _, c, h, w = x1.shape
    sigma_r = max(2.0 * sigma_e, 1e-4)
    k = 5
    rad = 2
    dev = x1.device
    coords = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    sp_w = torch.exp(-(yy ** 2 + xx ** 2) / (2.0 * 1.5 ** 2)).reshape(1, 1, k * k, 1)

    xp = F.pad(x1, (rad, rad, rad, rad), mode="reflect")
    patches = F.unfold(xp, kernel_size=k, stride=1).reshape(1, c, k * k, h * w)
    center = x1.reshape(1, c, 1, h * w)
    diff2 = ((patches - center) ** 2).sum(dim=1, keepdim=True) / float(c)
    rg_w = torch.exp(-diff2 / (2.0 * sigma_r ** 2))
    w_tot = sp_w * rg_w
    out = (patches * w_tot).sum(dim=2) / (w_tot.sum(dim=2) + 1e-8)
    return torch.clamp(out.reshape(1, c, h, w), 0.0, 1.0)


@torch.no_grad()
def apply_p1_batch(imgs: torch.Tensor, sigma_base_pix: float, op_name: str, device: torch.device) -> tuple[torch.Tensor, float]:
    """Single-image zero-batch-leakage execution on batch tensor."""
    if op_name == "none":
        return imgs, 0.0
    fn_map = {
        "P1_WienerFFT": _p1_wiener_fft_single,
        "P1_Guided": _p1_guided_single,
        "P1_Bilateral": _p1_bilateral_single,
    }
    fn = fn_map[op_name]
    out = []
    trig = 0
    xb_dev = imgs.to(device)
    sig_all = estimate_pixel_noise_sigma(xb_dev)
    thresh_sq = (1.25 * sigma_base_pix) ** 2
    for i in range(len(xb_dev)):
        s_val = float(sig_all[i].item())
        ex_sq = max(0.0, s_val * s_val - thresh_sq)
        if ex_sq <= 0.0:
            out.append(xb_dev[i:i + 1].cpu())
        else:
            trig += 1
            out.append(fn(xb_dev[i:i + 1], float(np.sqrt(ex_sq))).cpu())
    return torch.cat(out, dim=0), float(trig / max(1, len(imgs)))


def run_part2_p1_noise(bb_r18: BackboneExtractor, device: torch.device) -> dict:
    print("\n=== Part 2: Module P1 Excess-Noise Pre-Purification (Overall_18 + Mech C) ===", flush=True)
    p1_ops = ["none", "P1_WienerFFT", "P1_Guided", "P1_Bilateral"]
    noise_conds = ["clean", "sensor_noise", "ood_gauss_006", "ood_poisson_gauss"]

    # Store per-(op, cond) per-category summary
    records = {op: {cond: {} for cond in noise_conds} for op in p1_ops}
    trigger_rates = {op: {cond: [] for cond in noise_conds} for op in p1_ops if op != "none"}

    for ds, cat in OVERALL_18:
        ck = f"{ds}/{cat}"
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        lb_np, mk_np = _to_np(lb), _to_np(mk)

        # Strictly train-only baselines
        sig_pix_tr = estimate_pixel_noise_sigma(tr.to(device)).cpu().numpy()
        sigma_base_pix = float(np.quantile(sig_pix_tr, 0.95))
        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)

        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        sp_tr = batched_extract(bb_r18, tr, device)
        _, _, alpha_c = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V3_MODE)
        comb_tr = combine_spatial_optical(sp_tr, opt_tr, alpha_c)
        bank_v3 = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)
        del opt_tr, sp_tr, comb_tr

        # Pre-generate degraded test tensors for this category
        te_cond_map = {"clean": te}
        te_sn, _ = apply_optical_degradation(te, mk_np, "sensor_noise", device)
        te_cond_map["sensor_noise"] = te_sn
        te_cond_map["ood_gauss_006"] = generate_ood_noise(te, "ood_gauss_006")
        te_cond_map["ood_poisson_gauss"] = generate_ood_noise(te, "ood_poisson_gauss")

        tc_map = {}
        for cond in noise_conds:
            te_in = te_cond_map[cond]
            none_cache = None
            for op in p1_ops:
                te_pur, trig_r = apply_p1_batch(te_in, sigma_base_pix, op, device)
                if op != "none":
                    trigger_rates[op][cond].append(trig_r)

                if op != "none" and trig_r == 0.0 and none_cache is not None:
                    sc_cal, std_met = none_cache
                else:
                    sp_te = batched_extract(bb_r18, te_pur, device)
                    opt_te = batched_extract(
                        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                        te_pur, device,
                    )
                    comb_te = combine_spatial_optical(sp_te, opt_te, alpha_c)
                    sm_s, maps_sm, d32 = score_images_with_raw32(comb_te, bank_v3, device)
                    sc_cal = raw32_sub_p25_scores(d32)
                    std_met = eval_full(sm_s, maps_sm, mk_np, lb_np, device)
                    if op == "none":
                        none_cache = (sc_cal, std_met)
                    del sp_te, opt_te, comb_te, sm_s, maps_sm, d32

                if cond == "clean":
                    tc_map[op] = float(np.percentile(sc_cal[lb_np == 0], 95.0))
                tc_cur = tc_map[op]
                fpr = float(np.mean(sc_cal[lb_np == 0] > tc_cur) * 100.0)
                fnr = float(np.mean(sc_cal[lb_np == 1] <= tc_cur) * 100.0)
                iauc_cal = float(exact_auroc_np(lb_np, sc_cal) * 100.0)

                records[op][cond][ck] = {
                    "I_AUROC_raw32_p25": round(iauc_cal, 2),
                    "I_AUROC_sm": std_met["image_auroc"],
                    "AUPRO_30": std_met["aupro_30"],
                    "Pixel_AP": std_met["pixel_ap"],
                    "FPR_pct": round(fpr, 2),
                    "FNR_pct": round(fnr, 2),
                }
                del te_pur

        print(
            f"  [P1 {ck:13s} | sb={sigma_base_pix:.4f}] "
            f"Noise04(none/W/G/B) I_cal={records['none']['sensor_noise'][ck]['I_AUROC_raw32_p25']:.1f}/"
            f"{records['P1_WienerFFT']['sensor_noise'][ck]['I_AUROC_raw32_p25']:.1f}/"
            f"{records['P1_Guided']['sensor_noise'][ck]['I_AUROC_raw32_p25']:.1f}/"
            f"{records['P1_Bilateral']['sensor_noise'][ck]['I_AUROC_raw32_p25']:.1f} | "
            f"FNR={records['none']['sensor_noise'][ck]['FNR_pct']:.1f}/"
            f"{records['P1_WienerFFT']['sensor_noise'][ck]['FNR_pct']:.1f}/"
            f"{records['P1_Guided']['sensor_noise'][ck]['FNR_pct']:.1f}/"
            f"{records['P1_Bilateral']['sensor_noise'][ck]['FNR_pct']:.1f}",
            flush=True,
        )
        del tr, te, mk, lb, bank_v3, te_cond_map, te_sn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_o18 = {}
    grid_spotlight = {}
    for op in p1_ops:
        summary_o18[op] = {}
        grid_spotlight[op] = {}
        for cond in noise_conds:
            vals = list(records[op][cond].values())
            summary_o18[op][cond] = {
                "mean_I_AUROC_cal": round(float(np.mean([v["I_AUROC_raw32_p25"] for v in vals])), 2),
                "mean_I_AUROC_sm": round(float(np.mean([v["I_AUROC_sm"] for v in vals])), 2),
                "mean_AUPRO_30": round(float(np.mean([v["AUPRO_30"] for v in vals])), 2),
                "mean_FPR_pct": round(float(np.mean([v["FPR_pct"] for v in vals])), 2),
                "mean_FNR_pct": round(float(np.mean([v["FNR_pct"] for v in vals])), 2),
                **({"mean_trigger_pct": round(float(np.mean(trigger_rates[op][cond]) * 100.0), 1)} if op != "none" else {}),
            }
            grid_spotlight[op][cond] = records[op][cond]["mvtec/grid"]

    return {
        "summary_overall_18": summary_o18,
        "mvtec_grid_spotlight": grid_spotlight,
    }


# ---------------------------------------------------------------------------
# Part 3: Module P2 (Train-Gated Dichromatic Reflection + Illumination Envelope)
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_ood_glare(imgs: torch.Tensor, kind: str) -> torch.Tensor:
    n, _, h, w = imgs.shape
    yy = torch.linspace(-1.0, 1.0, h).view(1, h, 1).expand(1, h, w)
    xx = torch.linspace(-1.0, 1.0, w).view(1, 1, w).expand(1, h, w)
    pix_y = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    pix_x = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    out = torch.empty_like(imgs)
    for i in range(n):
        rng = np.random.default_rng(342 + i)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        u = np.cos(theta) * yy + np.sin(theta) * xx
        if kind == "ood_stripe_glare":
            ramp = 1.0 + 0.20 * u
            offset = float(rng.uniform(-0.45, 0.45))
            d_perp = (-np.sin(theta) * (pix_y - h * 0.5) + np.cos(theta) * (pix_x - w * 0.5)) - offset * (w * 0.5)
            streak = 0.40 * torch.exp(-(d_perp ** 2) / (2.0 * 10.0 ** 2))
            out[i] = torch.clamp(imgs[i] * ramp + streak, 0.0, 1.0)
        elif kind == "ood_sharp_spot15":
            ramp = 1.0 + 0.15 * u
            cy = float(rng.uniform(48.0, 208.0))
            cx = float(rng.uniform(48.0, 208.0))
            spot = 0.50 * torch.exp(-(((pix_y - cy) ** 2 + (pix_x - cx) ** 2) / (2.0 * 15.0 ** 2)))
            out[i] = torch.clamp(imgs[i] * ramp + spot, 0.0, 1.0)
        else:
            raise ValueError(kind)
    return out


@torch.no_grad()
def _coarse_envelope(x: torch.Tensor) -> torch.Tensor:
    """D4-equivariant 16x16 coarse luminance envelope upsampled cleanly to HxW."""
    _, _, h, w = x.shape
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    small = F.avg_pool2d(lum, kernel_size=16, stride=16)
    gk = _gaussian_kernel2d(3, 0.8, x.device)
    sm = F.conv2d(F.pad(small, (1, 1, 1, 1), mode="reflect"), gk)
    return F.interpolate(sm, size=(h, w), mode="bilinear", align_corners=False)


@torch.no_grad()
def estimate_p2_train_baselines(tr: torch.Tensor, device: torch.device) -> dict:
    q98_imin_list, span_list, chroma_list, lum_med_list = [], [], [], []
    for i in range(0, len(tr), 16):
        xb = tr[i:i + 16].to(device)
        imin = xb.min(dim=1, keepdim=True).values.flatten(1)
        imax = xb.max(dim=1, keepdim=True).values.flatten(1)
        l_env = _coarse_envelope(xb).flatten(1)
        q98_imin_list.append(torch.quantile(imin, 0.98, dim=1).cpu().numpy())
        span = torch.quantile(l_env, 0.95, dim=1) - torch.quantile(l_env, 0.05, dim=1)
        span_list.append(span.cpu().numpy())
        chroma_list.append((imax - imin).mean(dim=1).cpu().numpy())
        lum_med_list.append(torch.quantile(l_env, 0.50, dim=1).cpu().numpy())
    return {
        "B_imin98": float(np.quantile(np.concatenate(q98_imin_list), 0.95)),
        "B_span": float(np.quantile(np.concatenate(span_list), 0.95)),
        "B_chroma": float(np.median(np.concatenate(chroma_list))),
        "B_lum_med": float(np.median(np.concatenate(lum_med_list))),
    }


@torch.no_grad()
def _p2_gate_and_maps(x1: torch.Tensor, base: dict) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (gate_scalar, L_env, I_min, S_chroma, w_glare_32)."""
    imin = x1.min(dim=1, keepdim=True).values
    imax = x1.max(dim=1, keepdim=True).values
    chroma = imax - imin
    l_env = _coarse_envelope(x1)
    q98_imin = float(torch.quantile(imin.flatten(), 0.98).item())
    span_env = float((torch.quantile(l_env.flatten(), 0.95) - torch.quantile(l_env.flatten(), 0.05)).item())

    g_span = np.clip((span_env - 1.15 * base["B_span"]) / 0.25, 0.0, 1.0)
    g_high = np.clip((q98_imin - 1.05 * base["B_imin98"]) / 0.15, 0.0, 1.0)
    gate = float(max(g_span, g_high))

    # 32x32 glare weight for score-space debiasing (strictly single image + train baselines)
    imin_32 = F.avg_pool2d(imin, kernel_size=8, stride=8).squeeze(0).squeeze(0)
    lenv_32 = F.avg_pool2d(l_env, kernel_size=8, stride=8).squeeze(0).squeeze(0)
    s_32 = F.avg_pool2d(chroma, kernel_size=8, stride=8).squeeze(0).squeeze(0)

    lenv_med = torch.quantile(lenv_32.flatten(), 0.50)
    ex_abs = torch.clamp((imin_32 - (base["B_imin98"] + 0.03)) / 0.15, 0.0, 1.0)
    ex_env = torch.clamp((lenv_32 - lenv_med - 0.08) / 0.20, 0.0, 1.0)
    if base["B_imin98"] > 0.88:
        raw_ex = torch.maximum(torch.clamp((imin_32 - 0.96) / 0.04, 0.0, 1.0), 0.7 * ex_env)
    else:
        raw_ex = torch.maximum(ex_abs, 0.6 * ex_env)
    chroma_prot = 1.0 - 0.5 * torch.clamp(s_32 / (base["B_chroma"] + 0.10), 0.0, 1.0)
    w_glare_32 = gate * raw_ex * chroma_prot
    return gate, l_env, imin, chroma, w_glare_32


@torch.no_grad()
def _p2_retinex_single(x1: torch.Tensor, base: dict) -> torch.Tensor:
    gate, l_env, _, _, _ = _p2_gate_and_maps(x1, base)
    if gate <= 1e-6:
        return x1
    med_env = torch.quantile(l_env.flatten(), 0.50)
    scale = torch.pow(torch.clamp(med_env / (l_env + 1e-3), 0.25, 3.0), 0.75 * gate)
    scale = torch.clamp(scale, 0.35, 2.2)
    return torch.clamp(x1 * scale, 0.0, 1.0)


@torch.no_grad()
def _p2_dichromatic_single(x1: torch.Tensor, base: dict) -> torch.Tensor:
    gate, l_env, imin, chroma, _ = _p2_gate_and_maps(x1, base)
    if gate <= 1e-6:
        return x1
    gk7 = _gaussian_kernel2d(7, 2.0, x1.device)
    floor_ref = torch.maximum(0.90 * l_env, torch.full_like(l_env, min(0.95, 0.98 * base["B_imin98"])))
    spec_ex = torch.clamp(imin - floor_ref, 0.0, 0.55)
    # Chromaticity guard: gentler subtraction on near-white achromatic surfaces
    chroma_conf = float(np.clip(base["B_chroma"] / (base["B_chroma"] + 0.06), 0.20, 1.0))
    chroma_loc = 1.0 - 0.4 * torch.clamp(chroma / (base["B_chroma"] + 0.12), 0.0, 1.0)
    s_hat = gate * chroma_conf * chroma_loc * F.conv2d(F.pad(spec_ex, (3, 3, 3, 3), mode="reflect"), gk7)
    x_sub = torch.clamp(x1 - s_hat, 0.0, 1.0)
    # Also gently flatten macro ramp on remaining diffuse component
    med_env = torch.quantile(l_env.flatten(), 0.50)
    scale = torch.pow(torch.clamp(med_env / (l_env + 1e-3), 0.35, 2.5), 0.45 * gate)
    return torch.clamp(x_sub * scale, 0.0, 1.0)


@torch.no_grad()
def apply_p2_all_once(imgs: torch.Tensor, base: dict, device: torch.device) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, float]:
    """Single pass computing (w32_orig, imgs_retinex, imgs_dichromatic, trigger_rate)."""
    gk7 = _gaussian_kernel2d(7, 2.0, device)
    chroma_conf = float(np.clip(base["B_chroma"] / (base["B_chroma"] + 0.06), 0.20, 1.0))
    outs_ret, outs_dic, w32_list = [], [], []
    trig = 0
    xb_dev = imgs.to(device)
    for i in range(len(xb_dev)):
        x1 = xb_dev[i:i + 1]
        gate, l_env, imin, chroma, w_32 = _p2_gate_and_maps(x1, base)
        w32_list.append(w_32.cpu().numpy())
        if gate <= 1e-6:
            x1_cpu = x1.cpu()
            outs_ret.append(x1_cpu)
            outs_dic.append(x1_cpu)
        else:
            trig += 1
            med_env = torch.quantile(l_env.flatten(), 0.50)
            scale_r = torch.clamp(torch.pow(torch.clamp(med_env / (l_env + 1e-3), 0.25, 3.0), 0.75 * gate), 0.35, 2.2)
            outs_ret.append(torch.clamp(x1 * scale_r, 0.0, 1.0).cpu())

            floor_ref = torch.maximum(0.90 * l_env, torch.full_like(l_env, min(0.95, 0.98 * base["B_imin98"])))
            spec_ex = torch.clamp(imin - floor_ref, 0.0, 0.55)
            chroma_loc = 1.0 - 0.4 * torch.clamp(chroma / (base["B_chroma"] + 0.12), 0.0, 1.0)
            s_hat = gate * chroma_conf * chroma_loc * F.conv2d(F.pad(spec_ex, (3, 3, 3, 3), mode="reflect"), gk7)
            x_sub = torch.clamp(x1 - s_hat, 0.0, 1.0)
            scale_d = torch.pow(torch.clamp(med_env / (l_env + 1e-3), 0.35, 2.5), 0.45 * gate)
            outs_dic.append(torch.clamp(x_sub * scale_d, 0.0, 1.0).cpu())
    return np.stack(w32_list, axis=0), torch.cat(outs_ret, dim=0), torch.cat(outs_dic, dim=0), float(trig / max(1, len(imgs)))


def debias_d32_scores(d32: np.ndarray, w32: np.ndarray, strength: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Softly debias local glare-induced spikes above single-image floor q25(D)."""
    n = len(d32)
    flat_d = d32.reshape(n, -1)
    q25 = np.percentile(flat_d, 25.0, axis=1).reshape(n, 1, 1)
    excess = np.maximum(d32 - q25, 0.0)
    d32_deb = q25 + excess / (1.0 + strength * w32)
    flat_deb = d32_deb.reshape(n, -1)
    return flat_deb.max(axis=1) - q25.reshape(-1), d32_deb


def run_part3_p2_glare(bb_r18: BackboneExtractor, device: torch.device) -> dict:
    print("\n=== Part 3: Module P2 Glare Pre-Suppression (MVTec-15 + MPDD-6, 21 cats) ===", flush=True)
    glare_conds = ["clean", "specular_glare", "ood_stripe_glare", "ood_sharp_spot15"]
    candidates = [
        "Baseline_MechC_p25",
        "P2_RetinexEnv",
        "P2_DichromaticSpec",
        "P2_ScoreSoftDebias",
        "P2_Joint_Retinex_Debias",
    ]
    records = {m: {cond: {} for cond in glare_conds} for m in candidates}
    trig_logs = {cond: [] for cond in glare_conds}
    hijack_audit = {}

    for ds, cat in P2_CATS_21:
        ck = f"{ds}/{cat}"
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        lb_np, mk_np = _to_np(lb), _to_np(mk)

        p2_base = estimate_p2_train_baselines(tr, device)
        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)

        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        sp_tr = batched_extract(bb_r18, tr, device)
        _, _, alpha_c = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V3_MODE)
        comb_tr = combine_spatial_optical(sp_tr, opt_tr, alpha_c)
        bank_v3 = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)
        del opt_tr, sp_tr, comb_tr

        te_gl, _ = apply_optical_degradation(te, mk_np, "specular_glare", device)
        te_cond_map = {
            "clean": te,
            "specular_glare": te_gl,
            "ood_stripe_glare": generate_ood_glare(te, "ood_stripe_glare"),
            "ood_sharp_spot15": generate_ood_glare(te, "ood_sharp_spot15"),
        }

        tc_map = {}
        for cond in glare_conds:
            te_in = te_cond_map[cond]
            w32_orig, te_ret, te_dic, trig_r = apply_p2_all_once(te_in, p2_base, device)
            trig_logs[cond].append(trig_r)

            def _eval_feats_with_d32(img_tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                sp_f = batched_extract(bb_r18, img_tensor, device)
                opt_f = batched_extract(
                    lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                    img_tensor, device,
                )
                cb_f = combine_spatial_optical(sp_f, opt_f, alpha_c)
                sm_s, maps_sm, d32 = score_images_with_raw32(cb_f, bank_v3, device)
                del sp_f, opt_f, cb_f
                return sm_s, maps_sm, d32

            sm_base, maps_base, d32_base = _eval_feats_with_d32(te_in)
            sc_base = raw32_sub_p25_scores(d32_base)

            if trig_r == 0.0:
                base_aupro = float(compute_aupro_30(mk_np, maps_base, device) * 100.0)
                if cond == "clean":
                    for mname in candidates:
                        tc_map[mname] = float(np.percentile(sc_base[lb_np == 0], 95.0))
                fpr_b = float(np.mean(sc_base[lb_np == 0] > tc_map["Baseline_MechC_p25"]) * 100.0)
                fnr_b = float(np.mean(sc_base[lb_np == 1] <= tc_map["Baseline_MechC_p25"]) * 100.0)
                iauc_b = float(exact_auroc_np(lb_np, sc_base) * 100.0)
                for mname in candidates:
                    tc_m = tc_map[mname]
                    records[mname][cond][ck] = {
                        "I_AUROC_cal": round(iauc_b, 2),
                        "AUPRO_30": round(base_aupro, 2),
                        "FPR_pct": round(float(np.mean(sc_base[lb_np == 0] > tc_m) * 100.0), 2),
                        "FNR_pct": round(float(np.mean(sc_base[lb_np == 1] <= tc_m) * 100.0), 2),
                    }
                del te_ret, te_dic, sm_base, maps_base, d32_base
                continue

            sm_ret, maps_ret, d32_ret = _eval_feats_with_d32(te_ret)
            sm_dic, maps_dic, d32_dic = _eval_feats_with_d32(te_dic)

            sc_ret = raw32_sub_p25_scores(d32_ret)
            sc_dic = raw32_sub_p25_scores(d32_dic)
            sc_sdeb, d32_sdeb = debias_d32_scores(d32_base, w32_orig, strength=2.5)
            sc_jnt, d32_jnt = debias_d32_scores(d32_ret, w32_orig, strength=2.5)

            cand_packs = {
                "Baseline_MechC_p25": (sc_base, maps_base),
                "P2_RetinexEnv": (sc_ret, maps_ret),
                "P2_DichromaticSpec": (sc_dic, maps_dic),
                "P2_ScoreSoftDebias": (sc_sdeb, d32_sdeb),
                "P2_Joint_Retinex_Debias": (sc_jnt, d32_jnt),
            }

            for mname, (sc_vec, map_eval) in cand_packs.items():
                if map_eval.shape[-1] != IMG_SIZE:
                    map_t = torch.from_numpy(map_eval).float().unsqueeze(1).to(device)
                    up = F.interpolate(map_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                    gk15 = _gaussian_kernel2d(15, 4.0, device)
                    map_256 = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), gk15).squeeze(1).cpu().numpy()
                else:
                    map_256 = map_eval

                if cond == "clean":
                    tc_map[mname] = float(np.percentile(sc_vec[lb_np == 0], 95.0))
                tc = tc_map[mname]
                fpr = float(np.mean(sc_vec[lb_np == 0] > tc) * 100.0)
                fnr = float(np.mean(sc_vec[lb_np == 1] <= tc) * 100.0)
                iauc_cal = float(exact_auroc_np(lb_np, sc_vec) * 100.0)
                aupro = float(compute_aupro_30(mk_np, map_256, device) * 100.0)
                records[mname][cond][ck] = {
                    "I_AUROC_cal": round(iauc_cal, 2),
                    "AUPRO_30": round(aupro, 2),
                    "FPR_pct": round(fpr, 2),
                    "FNR_pct": round(fnr, 2),
                }

                if cond == "specular_glare" and ck in ("mvtec/pill", "mvtec/capsule") and mname in ("Baseline_MechC_p25", "P2_RetinexEnv", "P2_Joint_Retinex_Debias"):
                    norm_idx = np.where(lb_np == 0)[0]
                    dists = []
                    for idx_i in norm_idx:
                        rng = np.random.default_rng(42 + int(idx_i))
                        _ = float(rng.uniform(0.0, 2.0 * np.pi))
                        cy = float(rng.uniform(0.25 * IMG_SIZE, 0.75 * IMG_SIZE))
                        cx = float(rng.uniform(0.25 * IMG_SIZE, 0.75 * IMG_SIZE))
                        py, px = divmod(int(np.argmax(map_256[idx_i])), IMG_SIZE)
                        dists.append(float(np.sqrt((py - cy) ** 2 + (px - cx) ** 2)))
                    d_arr = np.asarray(dists)
                    hijack_audit.setdefault(ck, {})[mname] = {
                        "within_1_5sigma_57px_pct": round(float(np.mean(d_arr <= 57.0) * 100.0), 1),
                        "mean_dist_px": round(float(np.mean(d_arr)), 1),
                    }

            del te_ret, te_dic, sm_base, maps_base, d32_base, sm_ret, maps_ret, d32_ret, sm_dic, maps_dic, d32_dic

        print(
            f"  [P2 {ck:18s} | Bi={p2_base['B_imin98']:.2f} Sp={p2_base['B_span']:.2f}] "
            f"Clean(B/R/J)={records['Baseline_MechC_p25']['clean'][ck]['I_AUROC_cal']:.1f}/"
            f"{records['P2_RetinexEnv']['clean'][ck]['I_AUROC_cal']:.1f}/"
            f"{records['P2_Joint_Retinex_Debias']['clean'][ck]['I_AUROC_cal']:.1f} | "
            f"Glare_FPR(B/R/D/S/J)={records['Baseline_MechC_p25']['specular_glare'][ck]['FPR_pct']:.0f}/"
            f"{records['P2_RetinexEnv']['specular_glare'][ck]['FPR_pct']:.0f}/"
            f"{records['P2_DichromaticSpec']['specular_glare'][ck]['FPR_pct']:.0f}/"
            f"{records['P2_ScoreSoftDebias']['specular_glare'][ck]['FPR_pct']:.0f}/"
            f"{records['P2_Joint_Retinex_Debias']['specular_glare'][ck]['FPR_pct']:.0f}% | "
            f"Glare_I={records['Baseline_MechC_p25']['specular_glare'][ck]['I_AUROC_cal']:.1f}->"
            f"{records['P2_Joint_Retinex_Debias']['specular_glare'][ck]['I_AUROC_cal']:.1f}",
            flush=True,
        )
        del tr, te, mk, lb, bank_v3, te_cond_map, te_gl
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _agg_subset(keys: list[str]) -> dict:
        out_m = {}
        for mname in candidates:
            out_m[mname] = {}
            for cond in glare_conds:
                vals = [records[mname][cond][k] for k in keys]
                out_m[mname][cond] = {
                    "mean_I_AUROC_cal": round(float(np.mean([v["I_AUROC_cal"] for v in vals])), 2),
                    "mean_AUPRO_30": round(float(np.mean([v["AUPRO_30"] for v in vals])), 2),
                    "mean_FPR_pct": round(float(np.mean([v["FPR_pct"] for v in vals])), 2),
                    "mean_FNR_pct": round(float(np.mean([v["FNR_pct"] for v in vals])), 2),
                }
        return out_m

    mvtec_keys = [f"mvtec/{c}" for c in MVTEC_CATS]
    mpdd_keys = [f"mpdd/{c}" for c in MPDD_CATS]
    all21_keys = mvtec_keys + mpdd_keys

    white_spotlight = {
        wk: {
            mname: {cond: records[mname][cond][wk] for cond in glare_conds}
            for mname in candidates
        }
        for wk in WHITE_SAFETY_CATS
    }

    return {
        "gate_trigger_rate_mean_pct": {cond: round(float(np.mean(trig_logs[cond]) * 100.0), 1) for cond in glare_conds},
        "summary_mvtec_15": _agg_subset(mvtec_keys),
        "summary_mpdd_6": _agg_subset(mpdd_keys),
        "summary_all_21": _agg_subset(all21_keys),
        "white_part_safety_spotlight": white_spotlight,
        "glare_hotspot_hijack_check": hijack_audit,
    }


# ---------------------------------------------------------------------------
# Part 4: D4 Equivariance Verification & CPU-8T Millisecond Overhead
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_part4_d4_and_cpu_latency() -> dict:
    print("\n=== Part 4: D4 Equivariance & CPU-8T Extra Millisecond Overhead ===", flush=True)
    cpu = torch.device("cpu")
    torch.manual_seed(42)
    x_clean = torch.rand(1, 3, IMG_SIZE, IMG_SIZE, device=cpu)
    # Create image with strong glare + ramp to ensure P2 gate activates on D4 test
    x_glare = generate_ood_glare(x_clean, "ood_sharp_spot15")
    x_noise = torch.clamp(x_clean + 0.05 * torch.randn_like(x_clean), 0.0, 1.0)
    p2_base = {"B_imin98": 0.45, "B_span": 0.15, "B_chroma": 0.18, "B_lum_med": 0.50}

    def _d4_err(fn, x_in: torch.Tensor) -> float:
        y_ref = fn(x_in)
        max_e = 0.0
        for k_rot in range(4):
            for flip in (False, True):
                xt = torch.rot90(x_in, k=k_rot, dims=(-2, -1))
                if flip:
                    xt = torch.flip(xt, dims=(-1,))
                yt = fn(xt)
                if flip:
                    yt = torch.flip(yt, dims=(-1,))
                y_back = torch.rot90(yt, k=(4 - k_rot) % 4, dims=(-2, -1))
                rel = float(torch.linalg.norm(y_back - y_ref) / (torch.linalg.norm(y_ref) + 1e-8))
                max_e = max(max_e, rel)
        return max_e

    d4_errs = {
        "P1_WienerFFT": round(_d4_err(lambda x: _p1_wiener_fft_single(x, 0.05), x_noise), 7),
        "P1_Guided": round(_d4_err(lambda x: _p1_guided_single(x, 0.05), x_noise), 7),
        "P1_Bilateral": round(_d4_err(lambda x: _p1_bilateral_single(x, 0.05), x_noise), 7),
        "P2_RetinexEnv": round(_d4_err(lambda x: _p2_retinex_single(x, p2_base), x_glare), 7),
        "P2_DichromaticSpec": round(_d4_err(lambda x: _p2_dichromatic_single(x, p2_base), x_glare), 7),
        "P2_GateW32": round(_d4_err(lambda x: _p2_gate_and_maps(x, p2_base)[4].unsqueeze(0).unsqueeze(0), x_glare), 7),
    }

    orig_threads = torch.get_num_threads()
    cpu_ms = {}
    try:
        torch.set_num_threads(8)

        def _bench(fn, x_in):
            for _ in range(5):
                _ = fn(x_in)
            t0 = time.perf_counter()
            for _ in range(50):
                _ = fn(x_in)
            return round((time.perf_counter() - t0) * 1000.0 / 50.0, 2)

        d32_dummy = np.random.rand(1, 32, 32).astype(np.float32)
        cpu_ms = {
            "P1_Immerkaer_check_only_CleanFastPath_ms": _bench(lambda x: estimate_pixel_noise_sigma(x), x_clean),
            "P1_WienerFFT_triggered_ms": _bench(lambda x: _p1_wiener_fft_single(x, 0.05), x_noise),
            "P1_Guided_triggered_ms": _bench(lambda x: _p1_guided_single(x, 0.05), x_noise),
            "P1_Bilateral_triggered_ms": _bench(lambda x: _p1_bilateral_single(x, 0.05), x_noise),
            "P2_GateAndW32_check_only_CleanFastPath_ms": _bench(lambda x: _p2_gate_and_maps(x, p2_base), x_clean),
            "P2_RetinexEnv_triggered_ms": _bench(lambda x: _p2_retinex_single(x, p2_base), x_glare),
            "P2_DichromaticSpec_triggered_ms": _bench(lambda x: _p2_dichromatic_single(x, p2_base), x_glare),
            "MechC_raw32_sub_p25_overhead_ms": round(_bench(lambda x: raw32_sub_p25_scores(d32_dummy), x_clean), 3),
        }
    finally:
        torch.set_num_threads(orig_threads)

    print("  D4 max_rel_L2:", json.dumps(d4_errs), flush=True)
    print("  CPU-8T extra ms:", json.dumps(cpu_ms), flush=True)
    return {"d4_max_rel_l2": d4_errs, "cpu_8t_extra_ms": cpu_ms}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__}", flush=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    p1_c, p2_c, p3_c, p4_c = (CACHE_ROOT / f"part{k}.json" for k in (1, 2, 3, 4))
    part1 = _valid_cache(p1_c)
    part2 = _valid_cache(p2_c)
    part3 = _valid_cache(p3_c)
    part4 = _valid_cache(p4_c)

    if part1 is None or part2 is None or part3 is None:
        bb_r18 = BackboneExtractor("resnet18", device)
        if part1 is None:
            part1 = run_part1_mech_a_verdict(bb_r18, device)
            _atomic_save(p1_c, part1)
        if part2 is None:
            part2 = run_part2_p1_noise(bb_r18, device)
            _atomic_save(p2_c, part2)
        if part3 is None:
            part3 = run_part3_p2_glare(bb_r18, device)
            _atomic_save(p3_c, part3)
        del bb_r18
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if part4 is None:
        part4 = run_part4_d4_and_cpu_latency()
        _atomic_save(p4_c, part4)

    payload = {
        "experiment": "v4 Physics Pre-Protection & Mechanism A Verdict Pilot",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "pytorch_version": torch.__version__,
        "elapsed_sec": round(time.time() - t0, 2),
        "part1_mech_a_verdict": part1,
        "part2_module_p1_noise": part2,
        "part3_module_p2_glare": part3,
        "part4_d4_and_cpu_8t_overhead": part4,
    }
    payload["has_nan_or_inf"] = check_nan_inf(payload)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== Completed in {payload['elapsed_sec']}s | has_nan_or_inf={payload['has_nan_or_inf']} ===", flush=True)
    print("PART1:", json.dumps({k: part1[k] for k in ("mpdd_6_macro", "screw_3seed_summary")}, indent=2))
    print("PART2:", json.dumps(part2, indent=2))
    print("PART3_SUMMARY:", json.dumps({k: part3[k] for k in ("gate_trigger_rate_mean_pct", "summary_mvtec_15", "summary_mpdd_6", "summary_all_21", "glare_hotspot_hijack_check")}, indent=2))
    print("PART3_WHITE:", json.dumps(part3["white_part_safety_spotlight"], indent=2))
    print("PART4:", json.dumps(part4, indent=2))


if __name__ == "__main__":
    main()
