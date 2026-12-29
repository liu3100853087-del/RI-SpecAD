from __future__ import annotations

import gc
import json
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
    extract_patch_grid,
    load_ad_category,
)

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
RESULTS_DIR = ROOT / "05_实验结果"
OUT_JSON = RESULTS_DIR / "stage3_autopsy_and_padim_v3.json"


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return bool(np.isnan(obj) or np.isinf(obj))
    if isinstance(obj, dict):
        return any(check_nan_inf(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(check_nan_inf(v) for v in obj)
    return False


def part_a_failure_autopsy() -> dict:
    modern = json.loads((RESULTS_DIR / "modern_baselines_comparison_v3.json").read_text("utf-8"))
    bench_v3 = json.loads((RESULTS_DIR / "full_benchmark_v3_overall24.json").read_text("utf-8"))
    rob_v3 = json.loads((RESULTS_DIR / "robustness_fewshot_latency_v3.json").read_text("utf-8"))

    per_cat_v3 = bench_v3["per_category"]
    sn_full = modern["per_category_full_simplenet"]
    ea_full = modern["per_category_full_efficientad_s"]
    all24_keys = list(per_cat_v3.keys())

    # 1. Clean 24: RI_SpecAD_v3_ResNet18 vs SimpleNet_WRN50 on I-AUROC (Top-6 worst losses)
    iauc_vs_sn = []
    for k in all24_keys:
        v3_m = per_cat_v3[k]["metrics"]["RI_SpecAD_v3_ResNet18"]
        sn_m = sn_full[k]["clean"]
        tp = per_cat_v3[k]["train_only_params"]
        iauc_vs_sn.append({
            "category": k,
            "v3_I_AUC": v3_m["image_auroc"],
            "sn_I_AUC": sn_m["image_auroc"],
            "delta_I_AUC": round(v3_m["image_auroc"] - sn_m["image_auroc"], 2),
            "v3_PRO": v3_m["aupro_30"],
            "sn_PRO": sn_m["aupro_30"],
            "S_sp_r18": tp["S_sp_r18"],
            "H_intra_r18": tp["H_intra_r18"],
            "alpha_v3_r18": tp["alpha_v3_r18"],
        })
    iauc_vs_sn_top6 = sorted(iauc_vs_sn, key=lambda x: x["delta_I_AUC"])[:6]

    # 2. Clean 24: RI_SpecAD_v3_ResNet18 vs EfficientAD_S on Pixel-AP (Top-6 worst losses)
    pap_vs_ea = []
    for k in all24_keys:
        v3_m = per_cat_v3[k]["metrics"]["RI_SpecAD_v3_ResNet18"]
        ea_m = ea_full[k]["clean"]
        tp = per_cat_v3[k]["train_only_params"]
        pap_vs_ea.append({
            "category": k,
            "v3_P_AP": v3_m["pixel_ap"],
            "ea_P_AP": ea_m["pixel_ap"],
            "delta_P_AP": round(v3_m["pixel_ap"] - ea_m["pixel_ap"], 2),
            "v3_I_AUC": v3_m["image_auroc"],
            "ea_I_AUC": ea_m["image_auroc"],
            "v3_PRO": v3_m["aupro_30"],
            "ea_PRO": ea_m["aupro_30"],
            "alpha_v3_r18": tp["alpha_v3_r18"],
        })
    pap_vs_ea_top6 = sorted(pap_vs_ea, key=lambda x: x["delta_P_AP"])[:6]

    # 3. 18-category Optical Degradation: RI_SpecAD_v3_ResNet18 - Edge_Base_ResNet18
    rob_18 = rob_v3["per_category_robustness"]
    o18_keys = list(rob_18.keys())
    deg_autopsy = {}
    for cond in ["specular_glare", "sensor_noise"]:
        rows = []
        for k in o18_keys:
            v3_c = rob_18[k]["conditions"][cond]["RI_SpecAD_v3_ResNet18"]
            eb_c = rob_18[k]["conditions"][cond]["Edge_Base_ResNet18"]
            tp = per_cat_v3[k]["train_only_params"]
            rows.append({
                "category": k,
                "v3_I": v3_c["image_auroc"],
                "eb_I": eb_c["image_auroc"],
                "delta_I": round(v3_c["image_auroc"] - eb_c["image_auroc"], 2),
                "v3_PRO": v3_c["aupro_30"],
                "eb_PRO": eb_c["aupro_30"],
                "delta_PRO": round(v3_c["aupro_30"] - eb_c["aupro_30"], 2),
                "S_sp_r18": tp["S_sp_r18"],
                "H_intra_r18": tp["H_intra_r18"],
                "alpha_v3_r18": tp["alpha_v3_r18"],
            })
        rows_sorted = sorted(rows, key=lambda x: x["delta_I"], reverse=True)
        deg_autopsy[cond] = {
            "summary_counts": {
                "n": len(rows),
                "I_pos": sum(1 for r in rows if r["delta_I"] > 1e-9),
                "I_neg": sum(1 for r in rows if r["delta_I"] < -1e-9),
                "I_tie": sum(1 for r in rows if abs(r["delta_I"]) <= 1e-9),
                "PRO_pos": sum(1 for r in rows if r["delta_PRO"] > 1e-9),
                "PRO_neg": sum(1 for r in rows if r["delta_PRO"] < -1e-9),
                "PRO_tie": sum(1 for r in rows if abs(r["delta_PRO"]) <= 1e-9),
                "mean_delta_I": round(float(np.mean([r["delta_I"] for r in rows])), 2),
                "mean_delta_PRO": round(float(np.mean([r["delta_PRO"] for r in rows])), 2),
            },
            "per_category_sorted_by_delta_I": rows_sorted,
        }

    return {
        "clean_24_top6_I_AUC_loss_vs_SimpleNet": iauc_vs_sn_top6,
        "clean_24_top6_Pixel_AP_loss_vs_EfficientAD_S": pap_vs_ea_top6,
        "optical_18_v3_vs_edge_base": deg_autopsy,
    }


@torch.no_grad()
def part_b_padim_benchmark(device: torch.device) -> dict:
    # 1. Offline Build Time & Peak VRAM on mvtec/bottle & mvtec/grid (exact ri_specad.fit_predict_padim logic)
    bb_g = BackboneExtractor("resnet18", device)
    d_sub = 100
    ridge = 0.01
    seed = 42

    build_per_cat = {}
    for cat in ["bottle", "grid"]:
        tr, _, _, _, _ = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.time()
        tr_feats = extract_patch_grid(tr, bb_g, optical_mode="none", device=device, batch_size=16)
        n_tr, c_tot, gh, gw = tr_feats.shape
        m_pos = gh * gw
        rng = np.random.default_rng(seed)
        if c_tot > d_sub:
            ch_idx = torch.from_numpy(np.sort(rng.choice(c_tot, size=d_sub, replace=False)))
            d_use = d_sub
        else:
            ch_idx = torch.arange(c_tot)
            d_use = c_tot
        tr_sub = tr_feats[:, ch_idx.to(tr_feats.device)].to(device).permute(2, 3, 0, 1).reshape(m_pos, n_tr, d_use)
        mu = tr_sub.mean(dim=1, keepdim=True)
        diff = tr_sub - mu
        cov = torch.einsum("mnd,mne->mde", diff, diff) / float(max(1, n_tr - 1))
        cov = cov + ridge * torch.eye(d_use, device=device, dtype=torch.float32).unsqueeze(0)
        inv_cov = torch.linalg.inv(cov)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.time() - t0
        vram = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
        build_per_cat[f"mvtec/{cat}"] = {"build_sec": round(elapsed, 3), "peak_vram_mb": vram}
        del tr, tr_feats, tr_sub, mu, diff, cov, inv_cov
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mean_build_sec = round(float(np.mean([v["build_sec"] for v in build_per_cat.values()])), 3)
    max_peak_vram_mb = round(float(max(v["peak_vram_mb"] for v in build_per_cat.values())), 1)

    # 2. Idle GPU / CPU-8T / CPU-1T Latency Benchmark (exact 12_run_upgraded_robustness_fewshot_latency.py protocol)
    x_dummy = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    blur_k_gpu = _gaussian_kernel2d(15, 4.0, device)
    blur_k_cpu = _gaussian_kernel2d(15, 4.0, torch.device("cpu"))

    c_dim = bb_g(x_dummy.to(device)).shape[1]
    d_use = min(100, c_dim)
    ch_idx_g = torch.arange(d_use, device=device)
    mu_g = torch.zeros((1024, 1, d_use), device=device)
    invc_g = torch.eye(d_use, device=device).unsqueeze(0).repeat(1024, 1, 1)
    bank_mb = round(1024 * (d_use + d_use * d_use) * 4 / 1048576.0, 4)

    def infer_gpu():
        xg = x_dummy.to(device)
        f = bb_g(xg)[:, ch_idx_g].permute(2, 3, 0, 1).reshape(1024, 1, d_use)
        delta = f - mu_g
        md2 = torch.einsum("mbd,mde,mbe->mb", delta, invc_g, delta).clamp(min=0.0)
        up = F.interpolate(torch.sqrt(md2).t().view(1, 1, 32, 32), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_gpu).flatten().max()

    for _ in range(10):
        infer_gpu()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        infer_gpu()
    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    del bb_g, ch_idx_g, mu_g, invc_g, blur_k_gpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cpu = torch.device("cpu")
    bb_c = BackboneExtractor("resnet18", cpu)
    ch_idx_c = torch.arange(d_use, device=cpu)
    mu_c = torch.zeros((1024, 1, d_use), device=cpu)
    invc_c = torch.eye(d_use, device=cpu).unsqueeze(0).repeat(1024, 1, 1)

    def infer_cpu():
        f = bb_c(x_dummy)[:, ch_idx_c].permute(2, 3, 0, 1).reshape(1024, 1, d_use)
        delta = f - mu_c
        md2 = torch.einsum("mbd,mde,mbe->mb", delta, invc_c, delta).clamp(min=0.0)
        up = F.interpolate(torch.sqrt(md2).t().view(1, 1, 32, 32), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_cpu).flatten().max()

    orig_threads = torch.get_num_threads()
    cpu_stats = {}
    try:
        for nth in [8, 1]:
            torch.set_num_threads(nth)
            for _ in range(5):
                infer_cpu()
            t0 = time.perf_counter()
            for _ in range(25):
                infer_cpu()
            ms = (time.perf_counter() - t0) * 1000.0 / 25.0
            cpu_stats[f"cpu_{nth}t_ms"] = round(ms, 2)
            cpu_stats[f"cpu_{nth}t_fps"] = round(1000.0 / ms, 2)
    finally:
        torch.set_num_threads(orig_threads)

    params_m = round(sum(p.numel() for p in bb_c.parameters()) / 1e6, 2)
    del bb_c, ch_idx_c, mu_c, invc_c, blur_k_cpu
    gc.collect()

    return {
        "model": "PaDiM_ResNet18",
        "params_m": params_m,
        "feat_dim_raw": int(c_dim),
        "d_sub": int(d_use),
        "bank_mb": bank_mb,
        "build_times": {
            **build_per_cat,
            "mean_build_sec": mean_build_sec,
            "peak_vram_mb": max_peak_vram_mb,
        },
        "latency": {
            "gpu_ms": round(gpu_ms, 2),
            "gpu_fps": round(1000.0 / gpu_ms, 1),
            **cpu_stats,
        },
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__}", flush=True)

    autopsy = part_a_failure_autopsy()
    padim = part_b_padim_benchmark(device)

    payload = {
        "experiment": "Stage 3 Per-Category Failure Autopsy & Same-Runtime PaDiM_ResNet18 Benchmark",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "pytorch_version": torch.__version__,
        "autopsy": autopsy,
        "padim_resnet18_benchmark": padim,
    }
    payload["has_nan_or_inf"] = check_nan_inf(payload)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Clean 24: Top-6 I-AUROC Losses (RI_SpecAD_v3_R18 vs SimpleNet_WRN50) ===", flush=True)
    for r in autopsy["clean_24_top6_I_AUC_loss_vs_SimpleNet"]:
        print(
            f"  {r['category']:22s} | v3={r['v3_I_AUC']:6.2f} sn={r['sn_I_AUC']:6.2f} diff={r['delta_I_AUC']:+6.2f} "
            f"| PRO v3={r['v3_PRO']:5.2f} sn={r['sn_PRO']:5.2f} | S_sp={r['S_sp_r18']:.4f} H={r['H_intra_r18']:.4f} alpha={r['alpha_v3_r18']:.4f}",
            flush=True,
        )

    print("\n=== Clean 24: Top-6 Pixel-AP Losses (RI_SpecAD_v3_R18 vs EfficientAD_S) ===", flush=True)
    for r in autopsy["clean_24_top6_Pixel_AP_loss_vs_EfficientAD_S"]:
        print(
            f"  {r['category']:22s} | v3_AP={r['v3_P_AP']:6.2f} ea_AP={r['ea_P_AP']:6.2f} diff={r['delta_P_AP']:+6.2f} "
            f"| I_v3={r['v3_I_AUC']:5.2f} I_ea={r['ea_I_AUC']:5.2f} | PRO v3={r['v3_PRO']:5.2f} ea={r['ea_PRO']:5.2f} | alpha={r['alpha_v3_r18']:.4f}",
            flush=True,
        )

    for cond in ["specular_glare", "sensor_noise"]:
        block = autopsy["optical_18_v3_vs_edge_base"][cond]
        print(f"\n=== 18-Cat {cond}: RI_SpecAD_v3_R18 - Edge_Base_R18 ({block['summary_counts']}) ===", flush=True)
        for r in block["per_category_sorted_by_delta_I"]:
            print(
                f"  {r['category']:16s} | I: {r['eb_I']:5.2f}->{r['v3_I']:5.2f} ({r['delta_I']:+6.2f}) "
                f"| PRO: {r['eb_PRO']:5.2f}->{r['v3_PRO']:5.2f} ({r['delta_PRO']:+6.2f}) "
                f"| S_sp={r['S_sp_r18']:.4f} H={r['H_intra_r18']:.4f} alpha={r['alpha_v3_r18']:.4f}",
                flush=True,
            )

    print("\n=== PaDiM_ResNet18 Build Time & Latency ===", flush=True)
    print(json.dumps(padim, indent=2), flush=True)
    print(f"has_nan_or_inf = {payload['has_nan_or_inf']}", flush=True)


if __name__ == "__main__":
    main()
