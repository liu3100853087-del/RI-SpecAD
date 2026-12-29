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
mod26 = _load_mod("pilot_v4_26", "26_pilot_v4_physics_preprotection.py")

apply_optical_degradation = mod05.apply_optical_degradation
score_images_with_raw32 = mod25.score_images_with_raw32
estimate_pixel_noise_sigma = mod26.estimate_pixel_noise_sigma
apply_p1_batch = mod26.apply_p1_batch
_p1_guided_single = mod26._p1_guided_single
generate_ood_noise = mod26.generate_ood_noise
generate_ood_glare = mod26.generate_ood_glare

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "pilot_v4_task27_cache"
RESULTS_DIR = ROOT / "05_实验结果"
PILOT26_JSON = RESULTS_DIR / "pilot_v4_physics_preprotection.json"
OUT_JOINT_JSON = RESULTS_DIR / "pilot_v4_joint_fastp2_audit.json"
OUT_GEOM_JSON = RESULTS_DIR / "hypersphere_train_geom_stats_24cats.json"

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
OVERALL_24 = OVERALL_18 + [("mpdd", c) for c in MPDD_CATS]
CONDS_O18 = [
    "clean",
    "specular_glare",
    "defocus_blur",
    "sensor_noise",
    "ood_gauss_006",
    "ood_stripe_glare",
]
CONDS_MPDD = ["clean", "specular_glare"]
WHITE_SAFETY_CATS = ["mvtec/pill", "mvtec/capsule", "mpdd/bracket_white", "mpdd/metal_plate"]

GAMMA_ENPHOT = 4.0
ALPHA_V3_MODE = "coh_h2_060"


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


def raw32_sub_p25_scores(d32: np.ndarray) -> np.ndarray:
    flat = d32.reshape(len(d32), -1)
    return flat.max(axis=1) - np.percentile(flat, 25.0, axis=1)


# ---------------------------------------------------------------------------
# Ultra-Fast, D4-Equivariant P2_DichromaticSpec (<1 ms clean, <4 ms triggered)
# ---------------------------------------------------------------------------
def _make_fast_p2_kernels(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g3_1d = torch.exp(-0.5 * (torch.arange(-1, 2, device=device, dtype=torch.float32) / 0.8) ** 2)
    g3_1d = g3_1d / g3_1d.sum()
    g3_2d = (g3_1d[:, None] * g3_1d[None, :]).reshape(1, 1, 3, 3)

    k7_1d = torch.exp(-0.5 * (torch.arange(-3, 4, device=device, dtype=torch.float32) / 2.0) ** 2)
    k7_1d = k7_1d / k7_1d.sum()
    kh = k7_1d.reshape(1, 1, 1, 7)
    kv = k7_1d.reshape(1, 1, 7, 1)
    return g3_2d, kh, kv


@torch.no_grad()
def estimate_fast_p2_train_baselines(tr: torch.Tensor, device: torch.device) -> dict:
    g3_2d, _, _ = _make_fast_p2_kernels(device)
    q98_list, span_list, chroma_list = [], [], []
    for i in range(0, len(tr), 16):
        xb = tr[i:i + 16].to(device)
        imin = xb.min(dim=1, keepdim=True).values
        imax = xb.max(dim=1, keepdim=True).values
        lum = 0.299 * xb[:, 0:1] + 0.587 * xb[:, 1:2] + 0.114 * xb[:, 2:3]
        sm16 = F.conv2d(F.pad(F.avg_pool2d(lum, 16, 16), (1, 1, 1, 1), mode="reflect"), g3_2d)
        f16 = sm16.reshape(len(xb), -1)  # [B, 256]
        q95_e = torch.kthvalue(f16, int(0.95 * f16.shape[1]), dim=1).values
        q05_e = torch.kthvalue(f16, max(1, int(0.05 * f16.shape[1])), dim=1).values
        im64 = F.avg_pool2d(imin, 4, 4).reshape(len(xb), -1)  # [B, 4096]
        q98_im = torch.kthvalue(im64, int(0.98 * im64.shape[1]), dim=1).values
        q98_list.append(q98_im.cpu().numpy())
        span_list.append((q95_e - q05_e).cpu().numpy())
        chroma_list.append((imax - imin).flatten(1).mean(dim=1).cpu().numpy())
    return {
        "B_imin98": float(np.quantile(np.concatenate(q98_list), 0.95)),
        "B_span": float(np.quantile(np.concatenate(span_list), 0.95)),
        "B_chroma": float(np.median(np.concatenate(chroma_list))),
    }


@torch.no_grad()
def _fast_p2_gate_single(
    x1: torch.Tensor, base: dict, g3_2d: torch.Tensor
) -> tuple[float, torch.Tensor, torch.Tensor]:
    imin = x1.min(dim=1, keepdim=True).values
    lum = 0.299 * x1[:, 0:1] + 0.587 * x1[:, 1:2] + 0.114 * x1[:, 2:3]
    sm16 = F.conv2d(F.pad(F.avg_pool2d(lum, 16, 16), (1, 1, 1, 1), mode="reflect"), g3_2d)
    f16 = sm16.reshape(-1)
    q95_e = torch.kthvalue(f16, int(0.95 * f16.shape[0])).values.item()
    q05_e = torch.kthvalue(f16, max(1, int(0.05 * f16.shape[0]))).values.item()
    im64 = F.avg_pool2d(imin, 4, 4).reshape(-1)
    q98_im = torch.kthvalue(im64, int(0.98 * im64.shape[0])).values.item()

    g_span = min(max((q95_e - q05_e - 1.15 * base["B_span"]) / 0.25, 0.0), 1.0)
    g_high = min(max((q98_im - 1.05 * base["B_imin98"]) / 0.15, 0.0), 1.0)
    return max(g_span, g_high), sm16, imin


@torch.no_grad()
def fast_p2_dichromatic_single(
    x1: torch.Tensor,
    base: dict,
    kernels: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, float]:
    g3_2d, kh, kv = kernels
    g, sm16, imin = _fast_p2_gate_single(x1, base, g3_2d)
    if g <= 1e-6:
        return x1, 0.0
    _, _, h, w = x1.shape
    f16 = sm16.reshape(-1)
    med_e = torch.kthvalue(f16, max(1, f16.shape[0] // 2)).values
    scale16 = torch.pow(torch.clamp(med_e / (sm16 + 1e-3), 0.35, 2.5), 0.45 * g)
    l_env = F.interpolate(sm16, size=(h, w), mode="bilinear", align_corners=False)
    scale = F.interpolate(scale16, size=(h, w), mode="bilinear", align_corners=False)

    imax = x1.max(dim=1, keepdim=True).values
    chroma = imax - imin
    floor_ref = torch.clamp(0.90 * l_env, min=min(0.95, 0.98 * base["B_imin98"]))
    spec_ex = torch.clamp(imin - floor_ref, 0.0, 0.55)
    c_conf = base["B_chroma"] / (base["B_chroma"] + 0.06)
    c_loc = 1.0 - 0.4 * torch.clamp(chroma / (base["B_chroma"] + 0.12), 0.0, 1.0)
    sp = F.conv2d(F.pad(spec_ex, (3, 3, 0, 0), mode="reflect"), kh)
    sp = F.conv2d(F.pad(sp, (0, 0, 3, 3), mode="reflect"), kv)
    s_hat = (g * c_conf) * c_loc * sp
    return torch.clamp(torch.clamp(x1 - s_hat, 0.0, 1.0) * scale, 0.0, 1.0), g


@torch.no_grad()
def apply_fast_p2_batch(imgs: torch.Tensor, base: dict, device: torch.device) -> tuple[torch.Tensor, float]:
    kernels = _make_fast_p2_kernels(device)
    xb = imgs.to(device)
    outs = []
    trig = 0
    for i in range(len(xb)):
        y1, g = fast_p2_dichromatic_single(xb[i:i + 1], base, kernels)
        if g > 1e-6:
            trig += 1
        outs.append(y1.cpu())
    return torch.cat(outs, dim=0), float(trig / max(1, len(imgs)))


# ---------------------------------------------------------------------------
# Task 1A: D4 Equivariance & CPU-8T E2E Latency Audit
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_task1a_d4_and_latency() -> dict:
    print("\n=== Task 1A: Fast_P2 D4 Equivariance & CPU-8T End-to-End Latency ===", flush=True)
    cpu = torch.device("cpu")
    torch.manual_seed(42)
    x_clean = torch.rand(1, 3, IMG_SIZE, IMG_SIZE, device=cpu)
    x_glare = generate_ood_glare(x_clean, "ood_sharp_spot15")
    x_noise = torch.clamp(x_clean + 0.05 * torch.randn_like(x_clean), 0.0, 1.0)

    p2_base_trig = {"B_imin98": 0.20, "B_span": 0.04, "B_chroma": 0.18}
    p2_base_idle = {"B_imin98": 0.99, "B_span": 0.99, "B_chroma": 0.18}
    kernels_cpu = _make_fast_p2_kernels(cpu)
    _, _g_chk = fast_p2_dichromatic_single(x_glare, p2_base_trig, kernels_cpu)
    assert _g_chk > 0.5, f"Expected active gate > 0.5 in Task 1A benchmark, got {_g_chk}"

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
        "P1_Guided": round(_d4_err(lambda x: _p1_guided_single(x, 0.05), x_noise), 7),
        "Fast_P2_DichromaticSpec": round(_d4_err(lambda x: fast_p2_dichromatic_single(x, p2_base_trig, kernels_cpu)[0], x_glare), 7),
    }

    bb_cpu = BackboneExtractor("resnet18", cpu)
    bank_c = F.normalize(torch.randn(2048, 392, device=cpu), p=2, dim=1)
    bank_t_c = bank_c.t().contiguous()
    bn2_c = (bank_c ** 2).sum(dim=1).unsqueeze(0)
    blur_k_cpu = _gaussian_kernel2d(15, 4.0, cpu)
    alpha_c = 0.30
    sigma_base_c = 0.01

    def _core_v3_feat_dist(x_in: torch.Tensor) -> torch.Tensor:
        f_sp = bb_cpu(x_in)
        f_opt = extract_optical_minimal_enphot(x_in, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
        comb = combine_spatial_optical(f_sp, f_opt, alpha_c)
        flat = comb.permute(0, 2, 3, 1).reshape(-1, 392)
        dist2 = torch.clamp((flat ** 2).sum(dim=1, keepdim=True) + bn2_c - 2.0 * (flat @ bank_t_c), min=0.0)
        return torch.sqrt(dist2.min(dim=1).values).reshape(1, 1, 32, 32)

    def e2e_v3_baseline(x_in: torch.Tensor):
        min_d = _core_v3_feat_dist(x_in)
        up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        return F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_cpu).flatten().max()

    def e2e_v4(x_in: torch.Tensor, sigma_base_pix: float, p2_b: dict):
        sig = float(estimate_pixel_noise_sigma(x_in).item())
        ex_sq = max(0.0, sig * sig - (1.25 * sigma_base_pix) ** 2)
        x_cur = _p1_guided_single(x_in, float(np.sqrt(ex_sq))) if ex_sq > 0.0 else x_in
        x_cur, _ = fast_p2_dichromatic_single(x_cur, p2_b, kernels_cpu)
        min_d = _core_v3_feat_dist(x_cur).reshape(1, -1)
        q25 = torch.kthvalue(min_d, max(1, int(0.25 * 1024)), dim=1).values
        return min_d.max(dim=1).values - q25

    orig_threads = torch.get_num_threads()
    lat = {}
    try:
        torch.set_num_threads(8)

        def _bench(fn, n_warm=5, n_iter=50):
            for _ in range(n_warm):
                _ = fn()
            t0 = time.perf_counter()
            for _ in range(n_iter):
                _ = fn()
            ms = (time.perf_counter() - t0) * 1000.0 / n_iter
            return round(ms, 3), round(1000.0 / ms, 2)

        d32_dummy = torch.rand(1, 1024)
        standalone = {
            "P1_Immerkaer_check_ms": _bench(lambda: estimate_pixel_noise_sigma(x_clean))[0],
            "P1_Guided_triggered_ms": _bench(lambda: _p1_guided_single(x_noise, 0.05))[0],
            "Fast_P2_gate_only_ms": _bench(lambda: _fast_p2_gate_single(x_clean, p2_base_idle, kernels_cpu[0]))[0],
            "Fast_P2_triggered_ms": _bench(lambda: fast_p2_dichromatic_single(x_glare, p2_base_trig, kernels_cpu))[0],
            "MechC_raw32_kthvalue_ms": _bench(lambda: (d32_dummy.max(dim=1).values - torch.kthvalue(d32_dummy, 256, dim=1).values))[0],
        }
        e2e_names = [
            ("v3_baseline_R18", lambda: e2e_v3_baseline(x_clean)),
            ("v4_Clean_FastPath", lambda: e2e_v4(x_clean, 0.99, p2_base_idle)),
            ("v4_Noise_Triggered", lambda: e2e_v4(x_noise, 0.003, p2_base_idle)),
            ("v4_Glare_Triggered", lambda: e2e_v4(x_glare, 0.99, p2_base_trig)),
            ("v4_Both_Triggered", lambda: e2e_v4(x_glare, 0.003, p2_base_trig)),
        ]
        e2e = {}
        for nm, fn in e2e_names:
            ms, fps = _bench(fn, n_warm=5, n_iter=40)
            e2e[nm] = {"cpu_8t_ms": ms, "cpu_8t_fps": fps}
        lat = {"standalone_ms": standalone, "end_to_end_cpu_8t": e2e}
    finally:
        torch.set_num_threads(orig_threads)

    del bb_cpu, bank_c, bank_t_c, bn2_c, blur_k_cpu
    gc.collect()
    print("  D4 max_rel_L2:", json.dumps(d4_errs), flush=True)
    print("  CPU-8T latency:", json.dumps(lat), flush=True)
    return {"d4_max_rel_l2": d4_errs, **lat}


# ---------------------------------------------------------------------------
# Task 1B: Joint Zero-Interference Audit
# ---------------------------------------------------------------------------
def run_task1b_joint_audit(device: torch.device) -> dict:
    print("\n=== Task 1B: Joint Pipeline (v3+MechC vs +P1 vs +P1+FastP2) Zero-Interference Audit ===", flush=True)
    bb_r18 = BackboneExtractor("resnet18", device)
    pipes = ["v3_MechC", "v3_P1_MechC", "v3_P1_FastP2_MechC"]

    records = {p: {} for p in pipes}
    trig_records = {}  # ck -> cond -> dict(p1_pct, p2_raw_pct, p2_after_p1_pct)

    for ds, cat in OVERALL_24:
        ck = f"{ds}/{cat}"
        conds = CONDS_O18 if ds in ("mvtec", "btad") else CONDS_MPDD
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        lb_np, mk_np = _to_np(lb), _to_np(mk)

        sigma_base_pix = float(np.quantile(estimate_pixel_noise_sigma(tr.to(device)).cpu().numpy(), 0.95))
        p2_base = estimate_fast_p2_train_baselines(tr, device)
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

        te_cond_map = {"clean": te}
        for c in conds:
            if c == "clean":
                continue
            if c in ("specular_glare", "defocus_blur", "sensor_noise"):
                te_c, _ = apply_optical_degradation(te, mk_np, c, device)
                te_cond_map[c] = te_c
            elif c == "ood_gauss_006":
                te_cond_map[c] = generate_ood_noise(te, "ood_gauss_006")
            elif c == "ood_stripe_glare":
                te_cond_map[c] = generate_ood_glare(te, "ood_stripe_glare")

        tc_map = {}
        trig_records[ck] = {}
        for p in pipes:
            records[p][ck] = {}

        for cond in conds:
            te_in = te_cond_map[cond]
            _, p2_raw_r = apply_fast_p2_batch(te_in, p2_base, device)
            te_p1, p1_r = apply_p1_batch(te_in, sigma_base_pix, "P1_Guided", device)
            te_p1p2, p2_post_r = apply_fast_p2_batch(te_p1, p2_base, device)

            trig_records[ck][cond] = {
                "p1_trig_pct": round(p1_r * 100.0, 2),
                "p2_raw_trig_pct": round(p2_raw_r * 100.0, 2),
                "p2_after_p1_trig_pct": round(p2_post_r * 100.0, 2),
            }

            def _score_tensor(img_t: torch.Tensor) -> tuple[np.ndarray, float, float]:
                sp_f = batched_extract(bb_r18, img_t, device)
                opt_f = batched_extract(
                    lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                    img_t, device,
                )
                cb_f = combine_spatial_optical(sp_f, opt_f, alpha_c)
                sm_s, maps_sm, d32 = score_images_with_raw32(cb_f, bank_v3, device)
                sc_cal = raw32_sub_p25_scores(d32)
                iauc_sm = float(exact_auroc_np(lb_np, sm_s) * 100.0)
                aupro = float(compute_aupro_30(mk_np, maps_sm, device) * 100.0)
                del sp_f, opt_f, cb_f, sm_s, maps_sm, d32
                return sc_cal, iauc_sm, aupro

            pack_res = {}
            pack_res["v3_MechC"] = _score_tensor(te_in)
            if p1_r == 0.0:
                pack_res["v3_P1_MechC"] = pack_res["v3_MechC"]
            else:
                pack_res["v3_P1_MechC"] = _score_tensor(te_p1)

            if p2_post_r == 0.0:
                pack_res["v3_P1_FastP2_MechC"] = pack_res["v3_P1_MechC"]
            else:
                pack_res["v3_P1_FastP2_MechC"] = _score_tensor(te_p1p2)

            for p in pipes:
                sc_cal, iauc_sm, aupro = pack_res[p]
                if cond == "clean":
                    tc_map[p] = float(np.percentile(sc_cal[lb_np == 0], 95.0))
                tc = tc_map[p]
                records[p][ck][cond] = {
                    "I_AUROC_cal": round(float(exact_auroc_np(lb_np, sc_cal) * 100.0), 2),
                    "I_AUROC_sm": round(iauc_sm, 2),
                    "AUPRO_30": round(aupro, 2),
                    "FPR_pct": round(float(np.mean(sc_cal[lb_np == 0] > tc) * 100.0), 2),
                    "FNR_pct": round(float(np.mean(sc_cal[lb_np == 1] <= tc) * 100.0), 2),
                }

            del te_p1, te_p1p2

        gl = records["v3_P1_FastP2_MechC"][ck]["specular_glare"]
        gl_b = records["v3_MechC"][ck]["specular_glare"]
        cl_j = records["v3_P1_FastP2_MechC"][ck]["clean"]
        tr_g = trig_records[ck]["specular_glare"]
        print(
            f"  [Joint {ck:18s}] Clean={cl_j['I_AUROC_cal']:5.2f} | "
            f"Glare I:{gl_b['I_AUROC_cal']:5.2f}->{gl['I_AUROC_cal']:5.2f} "
            f"FPR:{gl_b['FPR_pct']:5.1f}->{gl['FPR_pct']:5.1f}% "
            f"(P1={tr_g['p1_trig_pct']:.0f}% P2={tr_g['p2_after_p1_trig_pct']:.0f}%)",
            flush=True,
        )
        del tr, te, mk, lb, bank_v3, te_cond_map
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del bb_r18
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _agg(keys: list[str], cond_list: list[str]) -> tuple[dict, dict]:
        out_m = {}
        out_t = {}
        for p in pipes:
            out_m[p] = {}
            for c in cond_list:
                vals = [records[p][k][c] for k in keys]
                out_m[p][c] = {
                    "mean_I_AUROC_cal": round(float(np.mean([v["I_AUROC_cal"] for v in vals])), 2),
                    "mean_I_AUROC_sm": round(float(np.mean([v["I_AUROC_sm"] for v in vals])), 2),
                    "mean_AUPRO_30": round(float(np.mean([v["AUPRO_30"] for v in vals])), 2),
                    "mean_FPR_pct": round(float(np.mean([v["FPR_pct"] for v in vals])), 2),
                    "mean_FNR_pct": round(float(np.mean([v["FNR_pct"] for v in vals])), 2),
                }
        for c in cond_list:
            out_t[c] = {
                "mean_p1_trig_pct": round(float(np.mean([trig_records[k][c]["p1_trig_pct"] for k in keys])), 2),
                "mean_p2_raw_trig_pct": round(float(np.mean([trig_records[k][c]["p2_raw_trig_pct"] for k in keys])), 2),
                "mean_p2_after_p1_trig_pct": round(float(np.mean([trig_records[k][c]["p2_after_p1_trig_pct"] for k in keys])), 2),
            }
        return out_m, out_t

    mvtec_keys = [f"mvtec/{c}" for c in MVTEC_CATS]
    btad_keys = [f"btad/{c}" for c in BTAD_CATS]
    o18_keys = mvtec_keys + btad_keys
    mpdd_keys = [f"mpdd/{c}" for c in MPDD_CATS]
    o24_keys = o18_keys + mpdd_keys

    sum_o18, trig_o18 = _agg(o18_keys, CONDS_O18)
    sum_mvtec15, _ = _agg(mvtec_keys, CONDS_O18)
    sum_mpdd6, trig_mpdd6 = _agg(mpdd_keys, CONDS_MPDD)
    sum_o24_clean_glare, trig_o24 = _agg(o24_keys, ["clean", "specular_glare"])

    # Parity check vs un-optimized P2_DichromaticSpec in pilot_v4_physics_preprotection.json
    parity_vs_unopt = {}
    if PILOT26_JSON.exists():
        p26 = json.loads(PILOT26_JSON.read_text("utf-8"))["part3_module_p2_glare"]
        for subset_label, k_name in [("MVTec_15", "summary_mvtec_15"), ("MPDD_6", "summary_mpdd_6")]:
            unopt = p26[k_name]["P2_DichromaticSpec"]
            cur = sum_mvtec15 if subset_label == "MVTec_15" else sum_mpdd6
            parity_vs_unopt[subset_label] = {
                cond: {
                    "unopt_I_cal": unopt[cond]["mean_I_AUROC_cal"],
                    "fast_I_cal": cur["v3_P1_FastP2_MechC"][cond]["mean_I_AUROC_cal"],
                    "diff_I_cal": round(cur["v3_P1_FastP2_MechC"][cond]["mean_I_AUROC_cal"] - unopt[cond]["mean_I_AUROC_cal"], 2),
                    "unopt_FPR": unopt[cond]["mean_FPR_pct"],
                    "fast_FPR": cur["v3_P1_FastP2_MechC"][cond]["mean_FPR_pct"],
                    "diff_FPR": round(cur["v3_P1_FastP2_MechC"][cond]["mean_FPR_pct"] - unopt[cond]["mean_FPR_pct"], 2),
                    "unopt_PRO": unopt[cond]["mean_AUPRO_30"],
                    "fast_PRO": cur["v3_P1_FastP2_MechC"][cond]["mean_AUPRO_30"],
                }
                for cond in ["clean", "specular_glare"]
            }

    white_safety = {
        wk: {p: {c: records[p][wk][c] for c in (CONDS_O18 if wk.startswith("mvtec") else CONDS_MPDD)} for p in pipes}
        for wk in WHITE_SAFETY_CATS
    }

    return {
        "summary_overall_18": sum_o18,
        "summary_mvtec_15": sum_mvtec15,
        "summary_mpdd_6": sum_mpdd6,
        "summary_overall_24_clean_glare": sum_o24_clean_glare,
        "trigger_rates_overall_18": trig_o18,
        "trigger_rates_mpdd_6": trig_mpdd6,
        "trigger_rates_overall_24": trig_o24,
        "fast_p2_parity_vs_unopt": parity_vs_unopt,
        "white_part_safety_spotlight": white_safety,
        "mvtec_grid_joint_spotlight": {p: records[p]["mvtec/grid"] for p in pipes},
    }


# ---------------------------------------------------------------------------
# Task 2: Export 24-Category Train-Only Unit-Hypersphere Geometric Statistics
# ---------------------------------------------------------------------------
@torch.no_grad()
def _hypersphere_variance_stats(feats: torch.Tensor) -> dict:
    """Exact unit-hypersphere variance decomposition on [N, C, H, W] (clean train only)."""
    n_img, _, gh, gw = feats.shape
    c_dim = feats.shape[1]
    n_tot = n_img * gh * gw

    pos_sum = torch.zeros((c_dim, gh, gw), dtype=torch.float64)
    img_mean_sq_sum = 0.0
    norm2_sum = 0.0

    for i in range(0, n_img, 16):
        fb = feats[i:i + 16].to(dtype=torch.float64)
        pos_sum += fb.sum(dim=0)
        norm2_sum += float((fb ** 2).sum(dim=1).sum().item())
        mu_img = fb.mean(dim=(-2, -1))  # [b, C]
        img_mean_sq_sum += float((mu_img ** 2).sum(dim=1).sum().item())

    pos_mean = pos_sum / float(n_img)  # [C, H, W]
    global_mean = pos_mean.mean(dim=(-2, -1))  # [C]
    e_norm2 = norm2_sum / float(n_tot)
    gm2 = float((global_mean ** 2).sum().item())
    pm2 = float((pos_mean ** 2).sum(dim=0).mean().item())

    v_tot = max(0.0, e_norm2 - gm2)
    v_pos = max(0.0, pm2 - gm2)
    h_intra = float(np.clip(img_mean_sq_sum / float(n_img), 0.0, 1.0))
    v_intra = max(0.0, e_norm2 - h_intra)

    s_raw = 1.0 - v_pos / (v_tot + 1e-12)
    if 2 <= n_img < 20:
        s_raw = s_raw * (float(n_img) / float(n_img - 1))
    s_stat = float(np.clip(s_raw, 0.0, 1.0))

    return {
        "e_norm2": round(e_norm2, 6),
        "V_tot": round(v_tot, 6),
        "V_pos": round(v_pos, 6),
        "V_intra": round(v_intra, 6),
        "H_intra": round(h_intra, 6),
        "S_stationarity": round(s_stat, 6),
    }


@torch.no_grad()
def _twofold_cross_image_nn_distances(feats: torch.Tensor, device: torch.device) -> dict:
    """Strictly cross-image 2-fold normal-patch NN cosine & L2 distances (zero self/test leakage)."""
    n_img = int(feats.shape[0])
    assert n_img >= 2, f"Need >=2 training images for cross-image 2-fold NN, got {n_img}"
    perm = torch.randperm(n_img, generator=torch.Generator().manual_seed(42))
    half = n_img // 2
    idx_a = perm[:half]
    idx_b = perm[half:]

    d_cos_all = []
    for q_idx, r_idx in [(idx_a, idx_b), (idx_b, idx_a)]:
        ref_feats = feats[r_idx]
        bank = sample_patches_and_coreset(ref_feats, target_n=2048, seed=42, device=device)
        bank_t = bank.t().contiguous()
        q_feats = feats[q_idx]
        for i in range(0, len(q_feats), 16):
            qb = q_feats[i:i + 16].to(device)
            flat = qb.permute(0, 2, 3, 1).reshape(-1, qb.shape[1])
            max_cos = (flat @ bank_t).max(dim=1).values
            d_cos = torch.clamp(1.0 - max_cos, min=0.0)
            d_cos_all.append(d_cos.cpu().numpy())
        del bank, bank_t

    d_cos_arr = np.concatenate(d_cos_all, axis=0)
    d_l2_arr = np.sqrt(2.0 * d_cos_arr)
    return {
        "cos_med": round(float(np.median(d_cos_arr)), 6),
        "cos_mean": round(float(np.mean(d_cos_arr)), 6),
        "l2_med": round(float(np.median(d_l2_arr)), 6),
        "l2_mean": round(float(np.mean(d_l2_arr)), 6),
    }


def run_task2_geom_stats(device: torch.device) -> dict:
    print("\n=== Task 2: Exporting 24-Category Train-Only Hypersphere Geometry Stats (3 Backbones) ===", flush=True)
    arches = ["resnet18", "mobilenet_v3", "wide_resnet50"]
    stats_by_arch = {a: {} for a in arches}
    opt_stats_by_cat = {}

    # Compute train-only optical stats once per category (strictly train images ONLY)
    for ds, cat in OVERALL_24:
        ck = f"{ds}/{cat}"
        tr, _, _, _, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        v_opt = _hypersphere_variance_stats(opt_tr)
        nn_opt = _twofold_cross_image_nn_distances(opt_tr, device)
        opt_stats_by_cat[ck] = {
            "n_train": int(len(tr)),
            "sigma_base_c": round(float(sigma_c), 6),
            "V_opt": v_opt["V_tot"],
            "V_pos_opt": v_opt["V_pos"],
            "V_intra_opt": v_opt["V_intra"],
            "H_intra_opt": v_opt["H_intra"],
            "S_opt": v_opt["S_stationarity"],
            "d_nn_opt_cos_med": nn_opt["cos_med"],
            "d_nn_opt_cos_mean": nn_opt["cos_mean"],
            "d_nn_opt_l2_med": nn_opt["l2_med"],
            "d_nn_opt_l2_mean": nn_opt["l2_mean"],
        }
        del tr, opt_tr
        gc.collect()

    for arch in arches:
        print(f"  -- Extracting {arch} spatial train stats (24 cats, zero test access) --", flush=True)
        bb = BackboneExtractor(arch, device)
        for ds, cat in OVERALL_24:
            ck = f"{ds}/{cat}"
            tr, _, _, _, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
            sp_tr = batched_extract(bb, tr, device)
            v_sp = _hypersphere_variance_stats(sp_tr)
            nn_sp = _twofold_cross_image_nn_distances(sp_tr, device)
            o_st = opt_stats_by_cat[ck]

            s_sp = v_sp["S_stationarity"]
            h_sp = v_sp["H_intra"]
            alpha_v3 = float(0.60 * (s_sp * h_sp) ** 2)
            nn_cos_ratio = float(nn_sp["cos_med"] / (o_st["d_nn_opt_cos_med"] + 1e-8))
            nn_l2_ratio = float(nn_sp["l2_med"] / (o_st["d_nn_opt_l2_med"] + 1e-8))

            stats_by_arch[arch][ck] = {
                "dataset": ds,
                "category": cat,
                "n_train": o_st["n_train"],
                "c_sp": int(sp_tr.shape[1]),
                "c_opt": 8,
                "S_sp": round(s_sp, 5),
                "H_intra_sp": round(h_sp, 5),
                "alpha_v3_060": round(alpha_v3, 5),
                "V_sp": v_sp["V_tot"],
                "V_pos_sp": v_sp["V_pos"],
                "V_intra_sp": v_sp["V_intra"],
                "V_opt": o_st["V_opt"],
                "V_pos_opt": o_st["V_pos_opt"],
                "V_intra_opt": o_st["V_intra_opt"],
                "H_intra_opt": o_st["H_intra_opt"],
                "S_opt": o_st["S_opt"],
                "d_nn_sp_cos_med": nn_sp["cos_med"],
                "d_nn_sp_cos_mean": nn_sp["cos_mean"],
                "d_nn_opt_cos_med": o_st["d_nn_opt_cos_med"],
                "d_nn_opt_cos_mean": o_st["d_nn_opt_cos_mean"],
                "d_nn_sp_l2_med": nn_sp["l2_med"],
                "d_nn_sp_l2_mean": nn_sp["l2_mean"],
                "d_nn_opt_l2_med": o_st["d_nn_opt_l2_med"],
                "d_nn_opt_l2_mean": o_st["d_nn_opt_l2_mean"],
                "ratio_dnn_cos_sp_over_opt": round(nn_cos_ratio, 5),
                "ratio_dnn_l2_sp_over_opt": round(nn_l2_ratio, 5),
                "ratio_V_sp_over_opt": round(v_sp["V_tot"] / (o_st["V_opt"] + 1e-8), 5),
            }
            if arch == "resnet18":
                r = stats_by_arch[arch][ck]
                print(
                    f"  [Geom-R18 {ck:18s}] S_sp={r['S_sp']:.3f} H={r['H_intra_sp']:.3f} a3={r['alpha_v3_060']:.4f} | "
                    f"V_sp={r['V_sp']:.3f} V_opt={r['V_opt']:.3f} | "
                    f"d_cos(sp/opt)={r['d_nn_sp_cos_med']:.4f}/{r['d_nn_opt_cos_med']:.4f} (r={r['ratio_dnn_cos_sp_over_opt']:.2f})",
                    flush=True,
                )
            del tr, sp_tr
            gc.collect()

        del bb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Cross-backbone macro summary
    macro = {}
    summary_keys = ["S_sp", "H_intra_sp", "alpha_v3_060", "V_sp", "V_opt", "V_pos_sp", "V_intra_sp", "d_nn_sp_cos_med", "d_nn_opt_cos_med", "ratio_dnn_cos_sp_over_opt", "ratio_dnn_l2_sp_over_opt"]
    for arch in arches:
        vals = list(stats_by_arch[arch].values())
        macro[arch] = {k: round(float(np.mean([v[k] for v in vals])), 5) for k in summary_keys}

    return {
        "experiment": "24-Category Strictly Train-Only Unit-Hypersphere Geometric Statistics",
        "protocol": "Load tr ONLY (zero test image/mask/label access); 2-fold cross-image 2048-coreset NN distances",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cross_backbone_macro_24": macro,
        "by_backbone": stats_by_arch,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__}", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    c1a = CACHE_DIR / "task1a.json"
    c1b = CACHE_DIR / "task1b.json"
    c2 = CACHE_DIR / "task2_geom.json"

    t1a = _valid_cache(c1a)
    if t1a is None:
        t1a = run_task1a_d4_and_latency()
        _atomic_save(c1a, t1a)

    t1b = _valid_cache(c1b)
    if t1b is None:
        t1b = run_task1b_joint_audit(device)
        _atomic_save(c1b, t1b)

    t2 = _valid_cache(c2)
    if t2 is None:
        t2 = run_task2_geom_stats(device)
        _atomic_save(c2, t2)

    joint_payload = {
        "experiment": "v4 Joint Pipeline (Fast_P2_DichromaticSpec + P1_Guided + MechC) & End-to-End CPU Latency Audit",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "pytorch_version": torch.__version__,
        "elapsed_sec": round(time.time() - t0, 2),
        "task1a_d4_and_cpu_8t_latency": t1a,
        "task1b_joint_zero_interference": t1b,
    }
    joint_payload["has_nan_or_inf"] = check_nan_inf(joint_payload)
    t2["has_nan_or_inf"] = check_nan_inf(t2)

    _atomic_save(OUT_JOINT_JSON, joint_payload)
    _atomic_save(OUT_GEOM_JSON, t2)

    print(f"\n=== ALL COMPLETED in {joint_payload['elapsed_sec']}s ===", flush=True)
    print(f"joint has_nan_or_inf={joint_payload['has_nan_or_inf']} | geom has_nan_or_inf={t2['has_nan_or_inf']}", flush=True)
    print("\n--- TASK 1A LATENCY & D4 ---")
    print(json.dumps(t1a, indent=2))
    print("\n--- TASK 1B PARITY & TRIGGERS & O18/MPDD/O24 ---")
    print(json.dumps({
        k: t1b[k]
        for k in ("fast_p2_parity_vs_unopt", "trigger_rates_overall_18", "trigger_rates_mpdd_6", "summary_overall_18", "summary_mpdd_6", "summary_overall_24_clean_glare", "mvtec_grid_joint_spotlight")
    }, indent=2))
    print("\n--- TASK 2 CROSS-BACKBONE MACRO 24 ---")
    print(json.dumps(t2["cross_backbone_macro_24"], indent=2))


if __name__ == "__main__":
    main()
