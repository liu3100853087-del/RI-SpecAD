from __future__ import annotations

import importlib.util
import json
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
    _pool_and_norm_cues,
    combine_spatial_optical,
    compute_aupro_30,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    load_ad_category,
    sample_patches_and_coreset,
    score_images,
)


def _load_apply_degradation():
    p05 = THIS_DIR / "05_run_optical_robustness_and_latency.py"
    spec = importlib.util.spec_from_file_location("phase2_mod05", str(p05))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.apply_optical_degradation


apply_optical_degradation = _load_apply_degradation()

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "preval_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)] + [("btad", c) for c in BTAD_CATS]

ALPHA_FREQ = 0.25
BETA_SAT = 10.0
CONDITIONS = ["clean", "specular_glare", "sensor_noise"]

LOOO_SPECS = {
    "Full_RI_SpecAD_ResNet18": dict(use_homo=True, use_fft=True, use_phot=True, use_st=True, use_lap=True, phot_mode="standard"),
    "LOOO_No_Homomorphic": dict(use_homo=False, use_fft=True, use_phot=True, use_st=True, use_lap=True, phot_mode="standard"),
    "LOOO_No_AnnularFFT": dict(use_homo=True, use_fft=False, use_phot=True, use_st=True, use_lap=True, phot_mode="standard"),
    "LOOO_No_PHOT": dict(use_homo=True, use_fft=True, use_phot=False, use_st=True, use_lap=True, phot_mode="standard"),
    "LOOO_No_StructureTensor": dict(use_homo=True, use_fft=True, use_phot=True, use_st=False, use_lap=True, phot_mode="standard"),
    "LOOO_No_ST_and_Lap": dict(use_homo=True, use_fft=True, use_phot=True, use_st=False, use_lap=False, phot_mode="standard"),
}

ALL_MODELS = [
    "Edge_Base_ResNet18",
    "Full_RI_SpecAD_ResNet18",
    "LOOO_No_Homomorphic",
    "LOOO_No_AnnularFFT",
    "LOOO_No_PHOT",
    "LOOO_No_StructureTensor",
    "LOOO_No_ST_and_Lap",
    "H1_ENPHOT_g4",
    "H1_ENPHOT_g16",
    "H2_DualBank_PWF_RawV",
    "H2_DualBank_PWF_CV2",
    "H2_DualBank_PWF_CV2_NoSat",
    "H12_ENPHOT_g4_PWF_CV2",
    "H12_ENPHOT_g16_PWF_CV2",
    "H12_ENPHOT_g4_PWF_RawV",
]


@torch.no_grad()
def compute_homomorphic_refl(x: torch.Tensor, use_homo: bool = True) -> torch.Tensor:
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    if not use_homo:
        return gray - gray.mean(dim=(-2, -1), keepdim=True)
    log_g = torch.log(gray + 1e-3)
    gk = _gaussian_kernel2d(21, 5.0, x.device)
    illum = F.conv2d(F.pad(log_g, (10, 10, 10, 10), mode="reflect"), gk)
    return log_g - illum


@torch.no_grad()
def estimate_immerkaer_sigma(refl: torch.Tensor) -> torch.Tensor:
    """D4-invariant per-image robust Immerkaer noise std on interior [H-2, W-2]."""
    k_imm = torch.tensor(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        device=refl.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    resp = F.conv2d(refl, k_imm)  # no padding => strict D4 equivariance on interior
    return resp.abs().flatten(1).median(dim=1).values / (0.6745 * 6.0)


@torch.no_grad()
def compute_saturation_map(x: torch.Tensor, grid_hw: tuple[int, int] = (32, 32)) -> torch.Tensor:
    """Intra-image, D4-equivariant specular clipping/saturation boundary reliability map on 32x32 grid."""
    _, _, h, w = x.shape
    max_rgb = x.max(dim=1, keepdim=True).values
    clip_pix = torch.clamp((max_rgb - 0.95) / 0.05, 0.0, 1.0)
    kh, kw = h // grid_hw[0], w // grid_hw[1]
    s_sat = 0.5 * F.avg_pool2d(clip_pix, kernel_size=(kh, kw), stride=(kh, kw)) + 0.5 * F.max_pool2d(
        clip_pix, kernel_size=(kh, kw), stride=(kh, kw)
    )
    return F.avg_pool2d(s_sat, kernel_size=3, stride=1, padding=1)


@torch.no_grad()
def extract_optical_configurable(
    x: torch.Tensor,
    use_homo: bool = True,
    use_fft: bool = True,
    use_phot: bool = True,
    use_st: bool = True,
    use_lap: bool = True,
    phot_mode: str = "standard",
    sigma_base: float = 0.0,
    gamma: float = 4.0,
    grid_hw: tuple[int, int] = (32, 32),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Configurable optical branch returning (normalized 32x32 feature grid, excess noise var [B])."""
    _, _, h, w = x.shape
    dev = x.device
    refl = compute_homomorphic_refl(x, use_homo=use_homo)
    sigma_img = estimate_immerkaer_sigma(refl)
    sigma_exc2 = torch.clamp(sigma_img ** 2 - (sigma_base ** 2), min=0.0)

    cues: list[torch.Tensor] = []

    if use_fft or use_phot:
        F_img = torch.fft.rfft2(refl, norm="ortho")
        fy = torch.fft.fftfreq(h, d=1.0, device=dev)
        fx = torch.fft.rfftfreq(w, d=1.0, device=dev)
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        rr = torch.sqrt(yy ** 2 + xx ** 2)
        w_high = 1.0 - torch.exp(-(rr ** 2) / (2.0 * 0.22 ** 2))

        if use_fft:
            w_low_mid = torch.exp(-((rr - 0.09) ** 2) / (2.0 * 0.04 ** 2))
            w_mid_high = torch.exp(-((rr - 0.18) ** 2) / (2.0 * 0.06 ** 2))
            bp_lm = torch.fft.irfft2(F_img * w_low_mid[None, None], s=(h, w), norm="ortho")
            bp_mh = torch.fft.irfft2(F_img * w_mid_high[None, None], s=(h, w), norm="ortho")
            bp_hi = torch.fft.irfft2(F_img * w_high[None, None], s=(h, w), norm="ortho")
            cues.extend([torch.abs(bp_lm), torch.abs(bp_mh), torch.abs(bp_hi)])

        if use_phot:
            if phot_mode == "standard":
                phase_spec = F_img / (torch.abs(F_img) + 1e-6)
            elif phot_mode == "en_phot":
                denom = torch.sqrt(torch.abs(F_img) ** 2 + gamma * sigma_exc2.view(-1, 1, 1, 1) + 1e-12)
                phase_spec = F_img / denom
            else:
                raise ValueError(f"Unknown phot_mode: {phot_mode}")
            phase_edge = torch.fft.irfft2(phase_spec * w_high[None, None], s=(h, w), norm="ortho")
            cues.append(torch.abs(phase_edge))

    if use_st or use_lap:
        r_pad = F.pad(refl, (1, 1, 1, 1), mode="reflect")
        if use_st:
            scharr_x = (
                torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
                / 32.0
            )
            scharr_y = scharr_x.transpose(-1, -2)
            rx = F.conv2d(r_pad, scharr_x)
            ry = F.conv2d(r_pad, scharr_y)
            g_st = _gaussian_kernel2d(5, 1.0, dev)
            j_xx = F.conv2d(F.pad(rx * rx, (2, 2, 2, 2), mode="reflect"), g_st)
            j_yy = F.conv2d(F.pad(ry * ry, (2, 2, 2, 2), mode="reflect"), g_st)
            j_xy = F.conv2d(F.pad(rx * ry, (2, 2, 2, 2), mode="reflect"), g_st)
            tr = j_xx + j_yy
            disc = torch.sqrt((j_xx - j_yy) ** 2 + 4.0 * (j_xy ** 2) + 1e-12)
            lam1 = 0.5 * (tr + disc)
            lam2 = torch.clamp(0.5 * (tr - disc), min=0.0)
            grad_energy = torch.sqrt(tr + 1e-8)
            coherency = (lam1 - lam2) / (lam1 + lam2 + 1e-5)
            corner_det = torch.sqrt(lam1 * lam2 + 1e-10)
            cues.extend([grad_energy, coherency, corner_det])

        if use_lap:
            lap8_k = (
                torch.tensor([[1, 1, 1], [1, -8, 1], [1, 1, 1]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
                / 8.0
            )
            lap_iso = torch.abs(F.conv2d(r_pad, lap8_k))
            cues.append(lap_iso)

    assert len(cues) > 0
    return _pool_and_norm_cues(torch.cat(cues, dim=1), h, w, grid_hw), sigma_exc2


@torch.no_grad()
def batched_extract_simple(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def batched_extract_optical(imgs: torch.Tensor, device: torch.device, batch_size: int = 16, **kwargs) -> tuple[torch.Tensor, float]:
    outs, exc_vals = [], []
    for i in range(0, len(imgs), batch_size):
        feat, exc2 = extract_optical_configurable(imgs[i:i + batch_size].to(device), **kwargs)
        outs.append(feat.cpu())
        exc_vals.append(torch.sqrt(exc2).cpu().numpy())
    mean_exc = float(np.mean(np.concatenate(exc_vals, axis=0)))
    return torch.cat(outs, dim=0), mean_exc


@torch.no_grad()
def batched_extract_sat(imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(compute_saturation_map(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def compute_patch_min_dist_grid(feats_cpu: torch.Tensor, bank: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    bank_t = bank.t().contiguous()
    bank_norm2 = (bank ** 2).sum(dim=1).unsqueeze(0)
    dists = []
    for i in range(0, len(feats_cpu), batch_size):
        fb = feats_cpu[i:i + batch_size].to(device)
        b, d, gh, gw = fb.shape
        flat = fb.permute(0, 2, 3, 1).reshape(-1, d)
        f_norm2 = (flat ** 2).sum(dim=1, keepdim=True)
        dist2 = torch.clamp(f_norm2 + bank_norm2 - 2.0 * (flat @ bank_t), min=0.0)
        min_d = torch.sqrt(dist2.min(dim=1).values).view(b, 1, gh, gw)
        dists.append(min_d.cpu())
    return torch.cat(dists, dim=0)


@torch.no_grad()
def calibrate_normal_manifold_2fold(tr_feats_cpu: torch.Tensor, device: torch.device) -> tuple[float, float, float]:
    """Train-only 2-fold out-of-image nearest-neighbor calibration avoiding self-match bias."""
    f_a = tr_feats_cpu[0::2]
    f_b = tr_feats_cpu[1::2]
    bank_a = sample_patches_and_coreset(f_a, target_n=2048, seed=42, device=device)
    d_b = compute_patch_min_dist_grid(f_b, bank_a, device)
    del bank_a
    bank_b = sample_patches_and_coreset(f_b, target_n=2048, seed=42, device=device)
    d_a = compute_patch_min_dist_grid(f_a, bank_b, device)
    del bank_b
    d_val = torch.cat([d_a, d_b], dim=0)
    mu = float(torch.median(d_val).item())
    var = float(d_val.var(unbiased=False).item()) + 1e-8
    cv2 = float(var / (mu ** 2 + 1e-8))
    return mu, var, cv2


@torch.no_grad()
def metrics_from_grid(fused_grid_cpu: torch.Tensor, masks: np.ndarray, labels: np.ndarray, device: torch.device, batch_size: int = 16) -> dict:
    blur_k = _gaussian_kernel2d(15, 4.0, device)
    maps, img_scores = [], []
    for i in range(0, len(fused_grid_cpu), batch_size):
        fg = fused_grid_cpu[i:i + batch_size].to(device)
        up = F.interpolate(fg, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).squeeze(1)
        img_s = sm.flatten(1).max(dim=1).values
        maps.append(sm.cpu().numpy())
        img_scores.append(img_s.cpu().numpy())
    img_scores_np = np.concatenate(img_scores, axis=0)
    maps_np = np.concatenate(maps, axis=0)
    i_auc = exact_auroc_np(labels, img_scores_np) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps_np, device)
    aupro = compute_aupro_30(masks, maps_np, device) * 100.0
    del maps_np
    return {
        "image_auroc": round(i_auc, 2),
        "pixel_auroc": round(p_auc * 100.0, 2),
        "pixel_ap": round(p_ap * 100.0, 2),
        "aupro_30": round(aupro, 2),
    }


def eval_single_bank_3cond(
    tr_f: torch.Tensor,
    te_f_by_cond: dict[str, torch.Tensor],
    masks_by_cond: dict[str, np.ndarray],
    labels: np.ndarray,
    device: torch.device,
) -> dict[str, dict]:
    bank = sample_patches_and_coreset(tr_f, target_n=2048, seed=42, device=device)
    out = {}
    for cond in CONDITIONS:
        img_s, maps = score_images(te_f_by_cond[cond], bank, device)
        i_auc = exact_auroc_np(labels, img_s) * 100.0
        p_auc, p_ap = exact_pixel_metrics_gpu(masks_by_cond[cond], maps, device)
        aupro = compute_aupro_30(masks_by_cond[cond], maps, device) * 100.0
        out[cond] = {
            "image_auroc": round(i_auc, 2),
            "pixel_auroc": round(p_auc * 100.0, 2),
            "pixel_ap": round(p_ap * 100.0, 2),
            "aupro_30": round(aupro, 2),
        }
        del maps
    del bank
    return out


def compute_pwf_grid_and_diag(
    d_sp: torch.Tensor,
    d_opt: torch.Tensor,
    s_sat: torch.Tensor,
    cal_sp: tuple[float, float, float],
    cal_opt: tuple[float, float, float],
    mode: str,
    beta_sat: float,
) -> tuple[torch.Tensor, float]:
    mu_sp, v_sp, cv2_sp = cal_sp
    mu_opt, v_opt, cv2_opt = cal_opt
    if mode == "raw_v":
        delta_sp = torch.clamp(d_sp - mu_sp, min=0.0)
        delta_opt = torch.clamp(d_opt - mu_opt, min=0.0)
        tau_sp = 1.0 / v_sp
        tau_opt = 1.0 / (v_opt * (1.0 + beta_sat * s_sat))
    elif mode == "cv2":
        delta_sp = torch.clamp(d_sp / (mu_sp + 1e-8) - 1.0, min=0.0)
        delta_opt = torch.clamp(d_opt / (mu_opt + 1e-8) - 1.0, min=0.0)
        tau_sp = 1.0 / cv2_sp
        tau_opt = 1.0 / (cv2_opt * (1.0 + beta_sat * s_sat))
    else:
        raise ValueError(f"Unknown PWF mode: {mode}")
    w_opt = tau_opt / (tau_sp + tau_opt)
    fused = (tau_sp * delta_sp + tau_opt * delta_opt) / (tau_sp + tau_opt)
    return fused, float(w_opt.mean().item())


def process_category(dataset: str, cat: str, bb: BackboneExtractor, device: torch.device) -> dict:
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks_clean = mk.numpy()

    # Train-only clean noise baseline (90th percentile of clean normal train images)
    tr_sigmas = []
    for i in range(0, len(tr), 16):
        refl_b = compute_homomorphic_refl(tr[i:i + 16].to(device), use_homo=True)
        tr_sigmas.append(estimate_immerkaer_sigma(refl_b).cpu().numpy())
    sigma_base_c = float(np.quantile(np.concatenate(tr_sigmas, axis=0), 0.90))

    # Extract ResNet-18 spatial features ONCE for tr and all 3 test conditions
    sp_tr = batched_extract_simple(bb, tr, device)
    te_by_cond, masks_by_cond, sp_te_by_cond, sat_te_by_cond = {}, {}, {}, {}
    for cond in CONDITIONS:
        te_c, mk_c = apply_optical_degradation(te, masks_clean, cond, device)
        te_by_cond[cond] = te_c
        masks_by_cond[cond] = mk_c
        sp_te_by_cond[cond] = batched_extract_simple(bb, te_c, device)
        sat_te_by_cond[cond] = batched_extract_sat(te_c, device)

    results_by_model = {m: {} for m in ALL_MODELS}

    # 1. Spatial baseline
    res_base = eval_single_bank_3cond(sp_tr, sp_te_by_cond, masks_by_cond, lb, device)
    for cond in CONDITIONS:
        results_by_model["Edge_Base_ResNet18"][cond] = res_base[cond]

    # 2. Spatial distance grid + 2-fold calibration (reused by all DualBank models)
    cal_sp = calibrate_normal_manifold_2fold(sp_tr, device)
    bank_sp = sample_patches_and_coreset(sp_tr, target_n=2048, seed=42, device=device)
    d_sp_te = {cond: compute_patch_min_dist_grid(sp_te_by_cond[cond], bank_sp, device) for cond in CONDITIONS}
    del bank_sp

    # 3. LOOO optical variants (except standard full_v2 which is also reused by H2)
    std_opt_tr = std_opt_te = None
    for m_name, spec in LOOO_SPECS.items():
        opt_tr, _ = batched_extract_optical(tr, device, **spec)
        opt_te_c = {c: batched_extract_optical(te_by_cond[c], device, **spec)[0] for c in CONDITIONS}
        comb_tr = combine_spatial_optical(sp_tr, opt_tr, ALPHA_FREQ)
        comb_te_c = {c: combine_spatial_optical(sp_te_by_cond[c], opt_te_c[c], ALPHA_FREQ) for c in CONDITIONS}
        res_m = eval_single_bank_3cond(comb_tr, comb_te_c, masks_by_cond, lb, device)
        for c in CONDITIONS:
            results_by_model[m_name][c] = res_m[c]
        if m_name == "Full_RI_SpecAD_ResNet18":
            std_opt_tr = opt_tr
            std_opt_te = opt_te_c
        else:
            del opt_tr, opt_te_c
        del comb_tr, comb_te_c

    assert std_opt_tr is not None and std_opt_te is not None

    # 4. EN-PHOT variants (H1 single-bank + dual-bank raw features)
    en_opt_data = {}
    exc_diag = {}
    for g_val, h1_name in [(4.0, "H1_ENPHOT_g4"), (16.0, "H1_ENPHOT_g16")]:
        opt_tr_g, exc_tr = batched_extract_optical(
            tr, device, use_homo=True, use_fft=True, use_phot=True, use_st=True, use_lap=True,
            phot_mode="en_phot", sigma_base=sigma_base_c, gamma=g_val,
        )
        opt_te_g = {}
        for c in CONDITIONS:
            og, exc_c = batched_extract_optical(
                te_by_cond[c], device, use_homo=True, use_fft=True, use_phot=True, use_st=True, use_lap=True,
                phot_mode="en_phot", sigma_base=sigma_base_c, gamma=g_val,
            )
            opt_te_g[c] = og
            if g_val == 4.0:
                exc_diag[c] = round(exc_c, 6)
        comb_tr_g = combine_spatial_optical(sp_tr, opt_tr_g, ALPHA_FREQ)
        comb_te_g = {c: combine_spatial_optical(sp_te_by_cond[c], opt_te_g[c], ALPHA_FREQ) for c in CONDITIONS}
        res_h1 = eval_single_bank_3cond(comb_tr_g, comb_te_g, masks_by_cond, lb, device)
        for c in CONDITIONS:
            results_by_model[h1_name][c] = res_h1[c]
        en_opt_data[g_val] = (opt_tr_g, opt_te_g)
        del comb_tr_g, comb_te_g

    # 5. Dual-bank distance grids & 2-fold calibration for std, ENPHOT_g4, ENPHOT_g16
    dual_inputs = {}
    for tag, (o_tr, o_te_dict) in [
        ("std", (std_opt_tr, std_opt_te)),
        ("g4", en_opt_data[4.0]),
        ("g16", en_opt_data[16.0]),
    ]:
        cal_o = calibrate_normal_manifold_2fold(o_tr, device)
        bank_o = sample_patches_and_coreset(o_tr, target_n=2048, seed=42, device=device)
        d_o_te = {c: compute_patch_min_dist_grid(o_te_dict[c], bank_o, device) for c in CONDITIONS}
        dual_inputs[tag] = (cal_o, d_o_te)
        del bank_o

    del std_opt_tr, std_opt_te, en_opt_data, sp_tr, sp_te_by_cond

    # 6. Evaluate Hypothesis 2 and 1+2 PWF variants
    pwf_configs = [
        ("H2_DualBank_PWF_RawV", "std", "raw_v", BETA_SAT),
        ("H2_DualBank_PWF_CV2", "std", "cv2", BETA_SAT),
        ("H2_DualBank_PWF_CV2_NoSat", "std", "cv2", 0.0),
        ("H12_ENPHOT_g4_PWF_CV2", "g4", "cv2", BETA_SAT),
        ("H12_ENPHOT_g16_PWF_CV2", "g16", "cv2", BETA_SAT),
        ("H12_ENPHOT_g4_PWF_RawV", "g4", "raw_v", BETA_SAT),
    ]
    w_opt_diag = {}
    for m_name, tag, pmode, b_sat in pwf_configs:
        cal_o, d_o_te = dual_inputs[tag]
        for c in CONDITIONS:
            fused, mean_w = compute_pwf_grid_and_diag(
                d_sp_te[c], d_o_te[c], sat_te_by_cond[c], cal_sp, cal_o, pmode, b_sat
            )
            results_by_model[m_name][c] = metrics_from_grid(fused, masks_by_cond[c], lb, device)
            if m_name == "H12_ENPHOT_g4_PWF_CV2":
                w_opt_diag[c] = round(mean_w, 4)
            del fused

    diagnostics = {
        "sigma_base_c": round(sigma_base_c, 6),
        "mean_sigma_exc_g4": exc_diag,
        "cal_sp": {"mu": round(cal_sp[0], 5), "var": round(cal_sp[1], 6), "cv2": round(cal_sp[2], 5)},
        "cal_opt_std": {
            "mu": round(dual_inputs["std"][0][0], 5),
            "var": round(dual_inputs["std"][0][1], 6),
            "cv2": round(dual_inputs["std"][0][2], 5),
        },
        "cal_opt_g4": {
            "mu": round(dual_inputs["g4"][0][0], 5),
            "var": round(dual_inputs["g4"][0][1], 6),
            "cv2": round(dual_inputs["g4"][0][2], 5),
        },
        "mean_s_sat": {c: round(float(sat_te_by_cond[c].mean().item()), 5) for c in CONDITIONS},
        "mean_w_opt_h12_g4_cv2": w_opt_diag,
    }

    rec = {
        "dataset": dataset,
        "category": cat,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_anom": int(lb.sum()),
        "conditions": {c: {m: results_by_model[m][c] for m in ALL_MODELS} for c in CONDITIONS},
        "diagnostics": diagnostics,
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    c_cl = rec["conditions"]["clean"]
    c_gl = rec["conditions"]["specular_glare"]
    c_ns = rec["conditions"]["sensor_noise"]
    print(
        f"  [{cat_key:15s}] Clean Base/RI/H12={c_cl['Edge_Base_ResNet18']['image_auroc']:5.2f}/"
        f"{c_cl['Full_RI_SpecAD_ResNet18']['image_auroc']:5.2f}/{c_cl['H12_ENPHOT_g4_PWF_CV2']['image_auroc']:5.2f} "
        f"| Glare={c_gl['Edge_Base_ResNet18']['image_auroc']:5.2f}/{c_gl['Full_RI_SpecAD_ResNet18']['image_auroc']:5.2f}/"
        f"{c_gl['H12_ENPHOT_g4_PWF_CV2']['image_auroc']:5.2f} "
        f"| Noise={c_ns['Edge_Base_ResNet18']['image_auroc']:5.2f}/{c_ns['Full_RI_SpecAD_ResNet18']['image_auroc']:5.2f}/"
        f"{c_ns['H12_ENPHOT_g4_PWF_CV2']['image_auroc']:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks_clean, te_by_cond, masks_by_cond, sat_te_by_cond, d_sp_te, dual_inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def verify_d4_equivariance(device: torch.device) -> dict:
    """Verify D4 equivariance on 20 real mvtec/screw images for EN-PHOT and s_sat."""
    _, te_imgs, _, _, _ = load_ad_category("mvtec", RAW_DIR, "screw", IMG_SIZE)
    sample = te_imgs[:20].to(device)

    def apply_d4(t: torch.Tensor, gid: int) -> torch.Tensor:
        if gid == 0:
            return t
        if gid == 1:
            return torch.rot90(t, 1, (-2, -1))
        if gid == 2:
            return torch.rot90(t, 2, (-2, -1))
        if gid == 3:
            return torch.rot90(t, 3, (-2, -1))
        tf = torch.flip(t, (-1,))
        if gid == 4:
            return tf
        return torch.rot90(tf, gid - 4, (-2, -1))

    d4_names = ["id", "rot90", "rot180", "rot270", "hflip", "hflip_rot90", "hflip_rot180", "hflip_rot270"]

    def check_fn(fn):
        base, _ = fn(sample) if fn.__name__ == "_wrap_enphot" else (fn(sample), None)
        worst_err = 0.0
        worst_cos = 1.0
        per_g = {}
        for gid in range(1, 8):
            xr = apply_d4(sample, gid)
            f_in, _ = fn(xr) if fn.__name__ == "_wrap_enphot" else (fn(xr), None)
            f_out = apply_d4(base, gid)
            diff = f_in - f_out
            rel_err = float(torch.linalg.norm(diff) / (torch.linalg.norm(f_out) + 1e-12))
            cos_sim = float(
                torch.sum(F.normalize(f_in, p=2, dim=1) * F.normalize(f_out, p=2, dim=1), dim=1).mean().item()
            ) if f_in.shape[1] > 1 else 1.0
            worst_err = max(worst_err, rel_err)
            worst_cos = min(worst_cos, cos_sim)
            per_g[d4_names[gid]] = {"rel_l2_err": round(rel_err, 8), "cos_sim": round(cos_sim, 8)}
        return {"worst_rel_l2_err": round(worst_err, 8), "worst_cos_sim": round(worst_cos, 8), "per_d4": per_g}

    def _wrap_enphot(x):
        return extract_optical_configurable(
            x, use_homo=True, use_fft=True, use_phot=True, use_st=True, use_lap=True,
            phot_mode="en_phot", sigma_base=0.01, gamma=4.0,
        )

    def _wrap_ssat(x):
        return compute_saturation_map(x, (32, 32))

    return {
        "n_images": len(sample),
        "en_phot_gamma4": check_fn(_wrap_enphot),
        "s_sat_map": check_fn(_wrap_ssat),
    }


@torch.no_grad()
def benchmark_strict_idle_latency(device: torch.device) -> dict:
    """Measure GPU, CPU-8T, and CPU-1T inference latency and bank footprint for baseline vs H1 vs H12."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    x_dummy = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    blur_gpu = _gaussian_kernel2d(15, 4.0, device)
    blur_cpu = _gaussian_kernel2d(15, 4.0, torch.device("cpu"))
    orig_threads = torch.get_num_threads()

    bb_gpu = BackboneExtractor("resnet18", device)
    bb_cpu = BackboneExtractor("resnet18", torch.device("cpu"))

    def make_runner(mode: str, bb: BackboneExtractor, dev: torch.device, blur_k: torch.Tensor):
        if mode == "Edge_Base_ResNet18":
            bank = F.normalize(torch.randn(2048, 384, device=dev), p=2, dim=1)
            bank_t = bank.t().contiguous()
            bn2 = (bank ** 2).sum(dim=1).unsqueeze(0)
            bank_mb = round(2048 * 384 * 4 / 1048576.0, 3)

            def fn(x):
                f = bb(x)
                flat = f.permute(0, 2, 3, 1).reshape(-1, 384)
                d2 = torch.clamp((flat ** 2).sum(dim=1, keepdim=True) + bn2 - 2.0 * (flat @ bank_t), min=0.0)
                md = torch.sqrt(d2.min(dim=1).values).view(1, 1, 32, 32)
                up = F.interpolate(md, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).flatten().max()

            return fn, bank_mb

        if mode in ("Full_RI_SpecAD_ResNet18", "H1_ENPHOT_ResNet18"):
            bank = F.normalize(torch.randn(2048, 400, device=dev), p=2, dim=1)
            bank_t = bank.t().contiguous()
            bn2 = (bank ** 2).sum(dim=1).unsqueeze(0)
            bank_mb = round(2048 * 400 * 4 / 1048576.0, 3)
            pmode = "standard" if mode == "Full_RI_SpecAD_ResNet18" else "en_phot"

            def fn(x):
                f_sp = bb(x)
                f_opt, _ = extract_optical_configurable(
                    x, phot_mode=pmode, sigma_base=0.01, gamma=4.0, grid_hw=(32, 32)
                )
                f = combine_spatial_optical(f_sp, f_opt, ALPHA_FREQ)
                flat = f.permute(0, 2, 3, 1).reshape(-1, 400)
                d2 = torch.clamp((flat ** 2).sum(dim=1, keepdim=True) + bn2 - 2.0 * (flat @ bank_t), min=0.0)
                md = torch.sqrt(d2.min(dim=1).values).view(1, 1, 32, 32)
                up = F.interpolate(md, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).flatten().max()

            return fn, bank_mb

        if mode == "H12_ENPHOT_DualBank_PWF_ResNet18":
            bank_sp = F.normalize(torch.randn(2048, 384, device=dev), p=2, dim=1)
            bank_sp_t = bank_sp.t().contiguous()
            bn2_sp = (bank_sp ** 2).sum(dim=1).unsqueeze(0)
            bank_opt = F.normalize(torch.randn(2048, 16, device=dev), p=2, dim=1)
            bank_opt_t = bank_opt.t().contiguous()
            bn2_opt = (bank_opt ** 2).sum(dim=1).unsqueeze(0)
            bank_mb = round(2048 * (384 + 16) * 4 / 1048576.0, 3)

            def fn(x):
                f_sp = bb(x)
                f_opt, _ = extract_optical_configurable(
                    x, phot_mode="en_phot", sigma_base=0.01, gamma=4.0, grid_hw=(32, 32)
                )
                s_sat = compute_saturation_map(x, (32, 32))
                fl_sp = f_sp.permute(0, 2, 3, 1).reshape(-1, 384)
                d_sp = torch.sqrt(
                    torch.clamp((fl_sp ** 2).sum(dim=1, keepdim=True) + bn2_sp - 2.0 * (fl_sp @ bank_sp_t), min=0.0).min(dim=1).values
                ).view(1, 1, 32, 32)
                fl_opt = f_opt.permute(0, 2, 3, 1).reshape(-1, 16)
                d_opt = torch.sqrt(
                    torch.clamp((fl_opt ** 2).sum(dim=1, keepdim=True) + bn2_opt - 2.0 * (fl_opt @ bank_opt_t), min=0.0).min(dim=1).values
                ).view(1, 1, 32, 32)
                rel_sp = torch.clamp(d_sp / 0.55 - 1.0, min=0.0)
                rel_opt = torch.clamp(d_opt / 0.35 - 1.0, min=0.0)
                tau_sp = 50.0
                tau_opt = 20.0 / (1.0 + BETA_SAT * s_sat)
                fused = (tau_sp * rel_sp + tau_opt * rel_opt) / (tau_sp + tau_opt)
                up = F.interpolate(fused, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).flatten().max()

            return fn, bank_mb

        raise ValueError(mode)

    modes = [
        "Edge_Base_ResNet18",
        "Full_RI_SpecAD_ResNet18",
        "H1_ENPHOT_ResNet18",
        "H12_ENPHOT_DualBank_PWF_ResNet18",
    ]
    out = {}
    for m in modes:
        fn_g, bank_mb = make_runner(m, bb_gpu, device, blur_gpu)
        xg = x_dummy.to(device)
        for _ in range(10):
            fn_g(xg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            fn_g(xg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

        fn_c, _ = make_runner(m, bb_cpu, torch.device("cpu"), blur_cpu)
        cpu_stats = {}
        for nth in [8, 1]:
            torch.set_num_threads(nth)
            for _ in range(5):
                fn_c(x_dummy)
            t0 = time.perf_counter()
            for _ in range(25):
                fn_c(x_dummy)
            ms = (time.perf_counter() - t0) * 1000.0 / 25.0
            cpu_stats[f"cpu_{nth}t_ms"] = round(ms, 2)
            cpu_stats[f"cpu_{nth}t_fps"] = round(1000.0 / ms, 2)

        out[m] = {
            "bank_mb": bank_mb,
            "gpu_ms": round(gpu_ms, 2),
            "gpu_fps": round(1000.0 / gpu_ms, 1),
            **cpu_stats,
        }

    base_8t = out["Edge_Base_ResNet18"]["cpu_8t_ms"]
    ri_8t = out["Full_RI_SpecAD_ResNet18"]["cpu_8t_ms"]
    base_1t = out["Edge_Base_ResNet18"]["cpu_1t_ms"]
    ri_1t = out["Full_RI_SpecAD_ResNet18"]["cpu_1t_ms"]
    for m in modes:
        out[m]["delta_vs_base_cpu_8t_ms"] = round(out[m]["cpu_8t_ms"] - base_8t, 2)
        out[m]["delta_vs_ri_cpu_8t_ms"] = round(out[m]["cpu_8t_ms"] - ri_8t, 2)
        out[m]["delta_vs_base_cpu_1t_ms"] = round(out[m]["cpu_1t_ms"] - base_1t, 2)
        out[m]["delta_vs_ri_cpu_1t_ms"] = round(out[m]["cpu_1t_ms"] - ri_1t, 2)

    torch.set_num_threads(orig_threads)
    del bb_gpu, bb_cpu
    return out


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


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Pre-Validation (LOOO + Hypotheses 1 & 2) on {device}", flush=True)

    bb = BackboneExtractor("resnet18", device)
    per_cat = {}
    for ds, cat in ALL_ITEMS:
        per_cat[f"{ds}/{cat}"] = process_category(ds, cat, bb, device)
    del bb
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
        for cond in CONDITIONS:
            macro[g_name][cond] = {}
            for m_name in ALL_MODELS:
                macro[g_name][cond][m_name] = {
                    met: round(float(np.mean([per_cat[ck]["conditions"][cond][m_name][met] for ck in keys])), 2)
                    for met in metrics_keys
                }

    # LOOO explicit delta table relative to Full_RI_SpecAD_ResNet18
    looo_models = [
        "LOOO_No_Homomorphic",
        "LOOO_No_AnnularFFT",
        "LOOO_No_PHOT",
        "LOOO_No_StructureTensor",
        "LOOO_No_ST_and_Lap",
    ]
    looo_deltas = {}
    for g_name in groups:
        looo_deltas[g_name] = {}
        for cond in CONDITIONS:
            looo_deltas[g_name][cond] = {}
            ref = macro[g_name][cond]["Full_RI_SpecAD_ResNet18"]
            for lm in looo_models:
                cur = macro[g_name][cond][lm]
                looo_deltas[g_name][cond][lm] = {
                    met: round(cur[met] - ref[met], 2) for met in metrics_keys
                }

    # Overall-18 paired Wilcoxon tests vs Edge_Base_ResNet18 and vs Full_RI_SpecAD_ResNet18
    all_keys = groups["Overall_18"]
    hyp_models = [
        "Full_RI_SpecAD_ResNet18",
        "H1_ENPHOT_g4",
        "H1_ENPHOT_g16",
        "H2_DualBank_PWF_RawV",
        "H2_DualBank_PWF_CV2",
        "H2_DualBank_PWF_CV2_NoSat",
        "H12_ENPHOT_g4_PWF_CV2",
        "H12_ENPHOT_g16_PWF_CV2",
        "H12_ENPHOT_g4_PWF_RawV",
    ]
    wilcoxon_18 = {"vs_Edge_Base_ResNet18": {}, "vs_Full_RI_SpecAD_ResNet18": {}}
    for cond in CONDITIONS:
        wilcoxon_18["vs_Edge_Base_ResNet18"][cond] = {}
        wilcoxon_18["vs_Full_RI_SpecAD_ResNet18"][cond] = {}
        for hm in hyp_models:
            if hm != "Full_RI_SpecAD_ResNet18":
                wilcoxon_18["vs_Full_RI_SpecAD_ResNet18"][cond][hm] = {
                    met: safe_wilcoxon(
                        [per_cat[k]["conditions"][cond][hm][met] for k in all_keys],
                        [per_cat[k]["conditions"][cond]["Full_RI_SpecAD_ResNet18"][met] for k in all_keys],
                    )
                    for met in metrics_keys
                }
            wilcoxon_18["vs_Edge_Base_ResNet18"][cond][hm] = {
                met: safe_wilcoxon(
                    [per_cat[k]["conditions"][cond][hm][met] for k in all_keys],
                    [per_cat[k]["conditions"][cond]["Edge_Base_ResNet18"][met] for k in all_keys],
                )
                for met in metrics_keys
            }

    d4_audit = verify_d4_equivariance(device)
    idle_latency = benchmark_strict_idle_latency(device)

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "conditions": CONDITIONS,
        "models": ALL_MODELS,
        "macro_summary": macro,
        "looo_deltas_vs_full_ri": looo_deltas,
        "wilcoxon_overall_18": wilcoxon_18,
        "d4_equivariance_audit": d4_audit,
        "idle_latency_benchmark": idle_latency,
        "per_category": per_cat,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = RESULTS_DIR / "prevalidation_looo_and_hypotheses.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (Peak VRAM={out['peak_vram_mb']} MB, elapsed={out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
