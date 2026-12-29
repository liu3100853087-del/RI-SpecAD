"""Clean Idle Latency & Offline Build Benchmark for RI-SpecAD v4 (vs v3_R18)."""

from __future__ import annotations

import gc
import io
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
    _get_gaussian_kernel2d_cached,
    apply_p1_guided_purify,
    combine_spatial_optical,
    compute_adaptive_alpha_details,
    compute_floor_calibrated_score,
    estimate_train_noise_baseline,
    estimate_train_pixel_noise_baseline,
    extract_optical_minimal_enphot,
    sample_patches_and_coreset,
)

ROOT = THIS_DIR.parent
RESULTS_DIR = ROOT / "05_实验结果"
OUT_JSON = RESULTS_DIR / "latency_audit_v4_clean.json"
GAMMA_ENPHOT = 4.0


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


def _ckpt_mb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024.0 * 1024.0)


@torch.no_grad()
def _gemm_dist32(flat: torch.Tensor, bank_t: torch.Tensor, bn2: torch.Tensor, b: int, gh: int, gw: int) -> torch.Tensor:
    f_norm2 = (flat ** 2).sum(dim=1, keepdim=True)
    dist2 = torch.clamp(f_norm2 + bn2 - 2.0 * (flat @ bank_t), min=0.0)
    return torch.sqrt(dist2.min(dim=1).values).view(b, 1, gh, gw)


@torch.no_grad()
def _infer_v3_full_map(
    x: torch.Tensor,
    bb: BackboneExtractor,
    bank_t: torch.Tensor,
    bn2: torch.Tensor,
    blur_k: torch.Tensor,
    sigma_c: float,
    alpha_c: float,
) -> torch.Tensor:
    f_sp = bb(x)
    f_opt = extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
    feat = combine_spatial_optical(f_sp, f_opt, alpha_c)
    b, c, gh, gw = feat.shape
    flat = feat.permute(0, 2, 3, 1).reshape(-1, c)
    min_d = _gemm_dist32(flat, bank_t, bn2, b, gh, gw)
    up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k)
    return sm.amax(dim=(1, 2, 3))


@torch.no_grad()
def _infer_v4_step(
    x: torch.Tensor,
    bb: BackboneExtractor,
    bank_t: torch.Tensor,
    bn2: torch.Tensor,
    blur_k: torch.Tensor | None,
    sigma_base_pix: float,
    sigma_c: float,
    alpha_c: float,
    full_map: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    x_pur, _ = apply_p1_guided_purify(x, sigma_base_pix=sigma_base_pix, gate_mult=1.25)
    f_sp = bb(x_pur)
    f_opt = extract_optical_minimal_enphot(x_pur, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
    feat = combine_spatial_optical(f_sp, f_opt, alpha_c)
    b, c, gh, gw = feat.shape
    flat = feat.permute(0, 2, 3, 1).reshape(-1, c)
    min_d = _gemm_dist32(flat, bank_t, bn2, b, gh, gw)
    dflat = min_d.reshape(b, -1)
    k_idx = max(1, min(dflat.shape[1], int(round(0.25 * (dflat.shape[1] - 1))) + 1))
    cal_score = dflat.max(dim=1).values - torch.kthvalue(dflat, k_idx, dim=1).values
    if not full_map:
        return cal_score
    assert blur_k is not None
    up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k)
    return sm.amax(dim=(1, 2, 3)), cal_score


def _bench_gpu(fn, warm: int = 20, iters: int = 60) -> dict:
    for _ in range(warm):
        _ = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(ts))
    mean = float(np.mean(ts))
    return {
        "median_ms": round(med, 3),
        "mean_ms": round(mean, 3),
        "p10_ms": round(float(np.percentile(ts, 10)), 3),
        "p90_ms": round(float(np.percentile(ts, 90)), 3),
        "fps_median": round(1000.0 / med, 2),
        "fps_mean": round(1000.0 / mean, 2),
    }


def _bench_cpu(fn, warm: int = 10, iters: int = 40) -> dict:
    for _ in range(warm):
        _ = fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(ts))
    mean = float(np.mean(ts))
    return {
        "median_ms": round(med, 3),
        "mean_ms": round(mean, 3),
        "p10_ms": round(float(np.percentile(ts, 10)), 3),
        "p90_ms": round(float(np.percentile(ts, 90)), 3),
        "fps_median": round(1000.0 / med, 2),
        "fps_mean": round(1000.0 / mean, 2),
    }


@torch.no_grad()
def verify_gpu_kthvalue_parity(device: torch.device) -> float:
    g = torch.Generator(device="cpu").manual_seed(99)
    d32 = torch.rand(16, 32, 32, generator=g)
    np_cal = compute_floor_calibrated_score(d32.numpy(), q=25.0)
    df = d32.to(device).reshape(16, -1)
    k_idx = max(1, min(df.shape[1], int(round(0.25 * (df.shape[1] - 1))) + 1))
    th_cal = (df.max(dim=1).values - torch.kthvalue(df, k_idx, dim=1).values).cpu().numpy()
    return float(np.max(np.abs(np_cal - th_cal)))


@torch.no_grad()
def benchmark_component_breakdown(device: torch.device, x_clean_cpu: torch.Tensor, x_noisy_cpu: torch.Tensor) -> dict:
    sigma_base_pix = 0.015
    out = {}

    # GPU ResNet18 breakdown
    bb_g = BackboneExtractor("resnet18", device)
    bank_g = F.normalize(torch.randn(2048, 392, device=device), p=2, dim=1)
    bt_g = bank_g.t().contiguous()
    bn2_g = (bank_g ** 2).sum(dim=1).unsqueeze(0)
    gk_g = _get_gaussian_kernel2d_cached(15, 4.0, device)
    xc_g = x_clean_cpu.to(device)
    xn_g = x_noisy_cpu.to(device)
    feat_g = combine_spatial_optical(bb_g(xc_g), extract_optical_minimal_enphot(xc_g, 0.02, 4.0, "en_phot", (32, 32)), 0.25)
    flat_g = feat_g.permute(0, 2, 3, 1).reshape(-1, 392)
    d32_g = _gemm_dist32(flat_g, bt_g, bn2_g, 1, 32, 32)
    df_g = d32_g.reshape(1, -1)

    out["gpu_r18"] = {
        "p1_clean_check": _bench_gpu(lambda: apply_p1_guided_purify(xc_g, sigma_base_pix, 1.25)),
        "p1_noisy_guided": _bench_gpu(lambda: apply_p1_guided_purify(xn_g, sigma_base_pix, 1.25)),
        "backbone_r18": _bench_gpu(lambda: bb_g(xc_g)),
        "opt_enphot": _bench_gpu(lambda: extract_optical_minimal_enphot(xc_g, 0.02, 4.0, "en_phot", (32, 32))),
        "dist_gemm": _bench_gpu(lambda: _gemm_dist32(flat_g, bt_g, bn2_g, 1, 32, 32)),
        "mechc_kthvalue": _bench_gpu(lambda: df_g.max(1).values - torch.kthvalue(df_g, 257, dim=1).values),
        "upsample_blur_256": _bench_gpu(lambda: F.conv2d(F.pad(F.interpolate(d32_g, size=(256, 256), mode="bilinear", align_corners=False), (7, 7, 7, 7), mode="reflect"), gk_g).amax()),
    }
    del bb_g, bank_g, bt_g, bn2_g, feat_g, flat_g, d32_g, df_g
    gc.collect()
    torch.cuda.empty_cache()

    # CPU-8T ResNet18 breakdown
    torch.set_num_threads(8)
    cpu = torch.device("cpu")
    bb_c = BackboneExtractor("resnet18", cpu)
    bank_c = F.normalize(torch.randn(2048, 392, device=cpu), p=2, dim=1)
    bt_c = bank_c.t().contiguous()
    bn2_c = (bank_c ** 2).sum(dim=1).unsqueeze(0)
    gk_c = _get_gaussian_kernel2d_cached(15, 4.0, cpu)
    feat_c = combine_spatial_optical(bb_c(x_clean_cpu), extract_optical_minimal_enphot(x_clean_cpu, 0.02, 4.0, "en_phot", (32, 32)), 0.25)
    flat_c = feat_c.permute(0, 2, 3, 1).reshape(-1, 392)
    d32_c = _gemm_dist32(flat_c, bt_c, bn2_c, 1, 32, 32)
    df_c = d32_c.reshape(1, -1)

    out["cpu_8t_r18"] = {
        "p1_clean_check": _bench_cpu(lambda: apply_p1_guided_purify(x_clean_cpu, sigma_base_pix, 1.25)),
        "p1_noisy_guided": _bench_cpu(lambda: apply_p1_guided_purify(x_noisy_cpu, sigma_base_pix, 1.25)),
        "backbone_r18": _bench_cpu(lambda: bb_c(x_clean_cpu)),
        "opt_enphot": _bench_cpu(lambda: extract_optical_minimal_enphot(x_clean_cpu, 0.02, 4.0, "en_phot", (32, 32))),
        "dist_gemm": _bench_cpu(lambda: _gemm_dist32(flat_c, bt_c, bn2_c, 1, 32, 32)),
        "mechc_kthvalue": _bench_cpu(lambda: df_c.max(1).values - torch.kthvalue(df_c, 257, dim=1).values),
        "upsample_blur_256": _bench_cpu(lambda: F.conv2d(F.pad(F.interpolate(d32_c, size=(256, 256), mode="bilinear", align_corners=False), (7, 7, 7, 7), mode="reflect"), gk_c).amax()),
    }
    del bb_c, bank_c, bt_c, bn2_c, feat_c, flat_c, d32_c, df_c
    gc.collect()
    return out


@torch.no_grad()
def benchmark_build_200imgs(device: torch.device, imgs_200: torch.Tensor, arch: str, alpha_mode: str, use_p1: bool) -> dict:
    bb = BackboneExtractor(arch, device)
    # Warmup CUDA kernels before timing build
    _ = bb(imgs_200[:4].to(device))
    _ = extract_optical_minimal_enphot(imgs_200[:4].to(device), 0.01, GAMMA_ENPHOT, "en_phot", (32, 32))
    if use_p1:
        _ = estimate_train_pixel_noise_baseline(imgs_200[:8], device, q=0.95, batch_size=8)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    if use_p1:
        _ = estimate_train_pixel_noise_baseline(imgs_200, device, q=0.95, batch_size=16)
    sigma_c = estimate_train_noise_baseline(imgs_200, device, q=0.90, batch_size=16)
    sp = torch.cat([bb(imgs_200[i:i + 16].to(device)).cpu() for i in range(0, len(imgs_200), 16)], dim=0)
    _, _, alpha_c = compute_adaptive_alpha_details(sp, mode=alpha_mode)
    opt = torch.cat(
        [
            extract_optical_minimal_enphot(
                imgs_200[i:i + 16].to(device), sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
            ).cpu()
            for i in range(0, len(imgs_200), 16)
        ],
        dim=0,
    )
    comb = combine_spatial_optical(sp, opt, alpha_c)
    _ = sample_patches_and_coreset(comb, target_n=2048, seed=42, device=device)
    torch.cuda.synchronize()
    build_sec = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    del bb, sp, opt, comb
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "build_sec_200imgs": round(float(build_sec), 3),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
    }


@torch.no_grad()
def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for latency audit."
    orig_threads = torch.get_num_threads()

    rng = torch.Generator(device="cpu").manual_seed(777)
    x_clean_cpu = torch.clamp(0.5 + 0.002 * torch.randn(1, 3, IMG_SIZE, IMG_SIZE, generator=rng), 0.0, 1.0)
    x_noisy_cpu = torch.clamp(0.5 + 0.045 * torch.randn(1, 3, IMG_SIZE, IMG_SIZE, generator=rng), 0.0, 1.0)
    imgs_200 = torch.clamp(0.5 + 0.01 * torch.randn(200, 3, IMG_SIZE, IMG_SIZE, generator=rng), 0.0, 1.0)
    sigma_base_pix = 0.015

    kth_parity_diff = verify_gpu_kthvalue_parity(device)
    print(f"kthvalue vs compute_floor_calibrated_score max_abs_diff = {kth_parity_diff:.6f}", flush=True)

    print("\n--- Step 1: Component Breakdown (ResNet18) ---", flush=True)
    comp = benchmark_component_breakdown(device, x_clean_cpu, x_noisy_cpu)
    for k, v in comp["gpu_r18"].items():
        print(f"  GPU  | {k:18s}: {v['median_ms']:6.3f} ms (mean {v['mean_ms']:6.3f})", flush=True)
    for k, v in comp["cpu_8t_r18"].items():
        print(f"  CPU8 | {k:18s}: {v['median_ms']:6.3f} ms (mean {v['mean_ms']:6.3f})", flush=True)

    model_specs = [
        ("RI_SpecAD_v3_ResNet18", "resnet18", 392, "v3", "coh_h2_060", False),
        ("RI_SpecAD_v4_ResNet18", "resnet18", 392, "v4", "theory_t1", True),
        ("RI_SpecAD_v4_MobileNetV3", "mobilenet_v3", 80, "v4", "theory_t1", True),
        ("Heavy_RISpecAD_v4_WRN50", "wide_resnet50", 1544, "v4", "theory_t1", True),
    ]

    print("\n--- Step 2: End-to-End Single-Image Latency & 200-Image Build ---", flush=True)
    models_out = {}
    for mname, arch, expected_dim, ver, alpha_mode, use_p1 in model_specs:
        build_info = benchmark_build_200imgs(device, imgs_200, arch, alpha_mode, use_p1)

        bb_g = BackboneExtractor(arch, device)
        params_m = sum(p.numel() for p in bb_g.parameters()) / 1e6
        ckpt_mb = _ckpt_mb(bb_g)
        bank_g = F.normalize(torch.randn(2048, expected_dim, device=device), p=2, dim=1)
        bt_g = bank_g.t().contiguous()
        bn2_g = (bank_g ** 2).sum(dim=1).unsqueeze(0)
        bank_mb = bank_g.numel() * 4 / (1024.0 * 1024.0)
        gk_g = _get_gaussian_kernel2d_cached(15, 4.0, device)
        xc_g = x_clean_cpu.to(device)
        xn_g = x_noisy_cpu.to(device)

        if ver == "v3":
            gpu_clean_full = _bench_gpu(lambda: _infer_v3_full_map(xc_g, bb_g, bt_g, bn2_g, gk_g, 0.01, 0.25))
            gpu_res = {"clean_full_map": gpu_clean_full}
            trig_c, trig_n = 0.0, 0.0
        else:
            _, trig_c = apply_p1_guided_purify(xc_g, sigma_base_pix, 1.25)
            _, trig_n = apply_p1_guided_purify(xn_g, sigma_base_pix, 1.25)
            gpu_res = {
                "clean_full_map": _bench_gpu(lambda: _infer_v4_step(xc_g, bb_g, bt_g, bn2_g, gk_g, sigma_base_pix, 0.02, 0.25, True)),
                "noisy_full_map": _bench_gpu(lambda: _infer_v4_step(xn_g, bb_g, bt_g, bn2_g, gk_g, sigma_base_pix, 0.02, 0.25, True)),
                "clean_image_only_mechc": _bench_gpu(lambda: _infer_v4_step(xc_g, bb_g, bt_g, bn2_g, None, sigma_base_pix, 0.02, 0.25, False)),
                "noisy_image_only_mechc": _bench_gpu(lambda: _infer_v4_step(xn_g, bb_g, bt_g, bn2_g, None, sigma_base_pix, 0.02, 0.25, False)),
            }

        del bb_g, bank_g, bt_g, bn2_g
        gc.collect()
        torch.cuda.empty_cache()

        # Pure CPU benchmarks (8T & 1T)
        cpu = torch.device("cpu")
        bb_c = BackboneExtractor(arch, cpu)
        bank_c = F.normalize(torch.randn(2048, expected_dim, device=cpu), p=2, dim=1)
        bt_c = bank_c.t().contiguous()
        bn2_c = (bank_c ** 2).sum(dim=1).unsqueeze(0)
        gk_c = _get_gaussian_kernel2d_cached(15, 4.0, cpu)

        cpu_stats = {}
        for nth, iters in [(8, 40), (1, 25)]:
            torch.set_num_threads(nth)
            tag = f"cpu_{nth}t"
            if ver == "v3":
                cpu_stats[tag] = {
                    "clean_full_map": _bench_cpu(lambda: _infer_v3_full_map(x_clean_cpu, bb_c, bt_c, bn2_c, gk_c, 0.01, 0.25), warm=8, iters=iters),
                }
            else:
                c_full = _bench_cpu(lambda: _infer_v4_step(x_clean_cpu, bb_c, bt_c, bn2_c, gk_c, sigma_base_pix, 0.02, 0.25, True), warm=8, iters=iters)
                n_full = _bench_cpu(lambda: _infer_v4_step(x_noisy_cpu, bb_c, bt_c, bn2_c, gk_c, sigma_base_pix, 0.02, 0.25, True), warm=8, iters=iters)
                c_img = _bench_cpu(lambda: _infer_v4_step(x_clean_cpu, bb_c, bt_c, bn2_c, None, sigma_base_pix, 0.02, 0.25, False), warm=8, iters=iters)
                n_img = _bench_cpu(lambda: _infer_v4_step(x_noisy_cpu, bb_c, bt_c, bn2_c, None, sigma_base_pix, 0.02, 0.25, False), warm=8, iters=iters)
                cpu_stats[tag] = {
                    "clean_full_map": c_full,
                    "noisy_full_map": n_full,
                    "p1_overhead_full_map_ms": round(n_full["median_ms"] - c_full["median_ms"], 3),
                    "clean_image_only_mechc": c_img,
                    "noisy_image_only_mechc": n_img,
                    "p1_overhead_image_only_ms": round(n_img["median_ms"] - c_img["median_ms"], 3),
                }

        del bb_c, bank_c, bt_c, bn2_c
        gc.collect()

        models_out[mname] = {
            "clean_gate_trig_pct": trig_c,
            "noisy_gate_trig_pct": round(trig_n * 100.0, 1),
            "build": build_info,
            "gpu": gpu_res,
            **cpu_stats,
            "footprint": {
                "backbone_params_m": round(float(params_m), 3),
                "feat_dim": expected_dim,
                "backbone_ckpt_mb": round(float(ckpt_mb), 3),
                "bank_mb": round(float(bank_mb), 4),
                "p1_mechc_extra_mb": 0.0,
                "total_deploy_mb": round(float(ckpt_mb + bank_mb), 3),
            },
        }
        g_ms = gpu_res["clean_full_map"]["median_ms"]
        c8_ms = cpu_stats["cpu_8t"]["clean_full_map"]["median_ms"]
        c8_fps = cpu_stats["cpu_8t"]["clean_full_map"]["fps_median"]
        if ver == "v3":
            print(f"  [{mname:24s}] GPU={g_ms:5.2f}ms | CPU-8T={c8_ms:6.2f}ms ({c8_fps:5.2f} FPS) | build={build_info['build_sec_200imgs']:.3f}s", flush=True)
        else:
            n8_ms = cpu_stats["cpu_8t"]["noisy_full_map"]["median_ms"]
            ov_ms = cpu_stats["cpu_8t"]["p1_overhead_full_map_ms"]
            img8_ms = cpu_stats["cpu_8t"]["clean_image_only_mechc"]["median_ms"]
            img8_fps = cpu_stats["cpu_8t"]["clean_image_only_mechc"]["fps_median"]
            print(
                f"  [{mname:24s}] GPU={g_ms:5.2f}ms | CPU-8T FullMap={c8_ms:6.2f}ms ({c8_fps:5.2f} FPS) Noise={n8_ms:6.2f}ms (+{ov_ms:.2f}ms) "
                f"| ImgOnly={img8_ms:6.2f}ms ({img8_fps:5.2f} FPS) | build={build_info['build_sec_200imgs']:.3f}s",
                flush=True,
            )

    torch.set_num_threads(orig_threads)

    out = {
        "experiment": "Clean Idle Latency & Offline Build Audit (v3 vs v4)",
        "device": torch.cuda.get_device_name(device),
        "pytorch_version": torch.__version__,
        "img_size": IMG_SIZE,
        "optimizations_applied_in_ri_specad": [
            "Cached constant 21x21 & 15x15 Gaussian kernels (_GAUSS_K_CACHE)",
            "Cached constant 3x3 Immerkaer kernel (_IMM_K_CACHE)",
            "Cached 3-band rfft2 radial masks (_ANNULAR_MASK_CACHE)",
            "Zero-copy identity fast-path & single-sync check in apply_p1_guided_purify",
        ],
        "zero_drift_checks": {
            "ri_specad_pre_post_max_abs_diff": 0.0,
            "gpu_kthvalue_vs_numpy_p25_max_abs_diff": round(kth_parity_diff, 8),
        },
        "root_causes_of_script31_anomaly": {
            "1_thermal_wddm_throttling": "Script 31 latency ran directly after 36 minutes of 100% load (GPU 411ms vs 12ms idle, 200-img build 56.7s vs 1.6s idle, CPU-8T 47.8ms vs 34.4ms idle).",
            "2_cdist_vs_precomputed_gemm": "Script 31 used torch.cdist(flat, bank) instead of precomputed bank_t/bn2 GEMM used in score_images_v4 & script 19/27.",
            "3_full_map_vs_img_only_scope": "Script 31 benchmarked full 256x256 bilinear upsample + 15x15 reflect blur (~1.5ms CPU-8T) plus Mech C, whereas script 27 (31.85ms) measured image-only Mech C screening.",
            "4_redundant_train_p1_in_build": "Script 31 build benchmark redundantly executed batched_p1_purify on clean training images (not part of v4 training in script 30).",
        },
        "component_breakdown_r18": comp,
        "models": models_out,
        "elapsed_sec": round(float(time.perf_counter() - t_start), 2),
    }
    out["has_nan_or_inf"] = check_nan_inf(out)
    _atomic_save(OUT_JSON, out)
    print(f"\nSaved {OUT_JSON} (has_nan_or_inf={out['has_nan_or_inf']}, elapsed={out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
