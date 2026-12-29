from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    build_image_histograms,
    compute_aupro_30,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_kshot_augmented,
    extract_patch_grid,
    greedy_coreset_subsample,
    load_ad_category,
    paired_bootstrap_ad,
    score_images,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
RESULTS_DIR = ROOT / "05_实验结果"
CATS = ["screw", "metal_nut", "tile", "grid"]
SEEDS = [42, 100, 2026]
ALPHA_FREQ = 0.25


def measure_latency(backbone: BackboneExtractor | None, optical_mode: str, bank: torch.Tensor, device: torch.device) -> dict:
    x_dummy = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        for _ in range(5):
            f = extract_patch_grid(x_dummy, backbone, optical_mode, ALPHA_FREQ, device, batch_size=1)
            _ = score_images(f, bank, device, batch_size=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            f = extract_patch_grid(x_dummy, backbone, optical_mode, ALPHA_FREQ, device, batch_size=1)
            _ = score_images(f, bank, device, batch_size=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    cpu = torch.device("cpu")
    bb_cpu = BackboneExtractor(backbone.arch, cpu) if backbone is not None else None
    bank_cpu = bank.cpu()
    with torch.no_grad():
        for _ in range(2):
            f = extract_patch_grid(x_dummy, bb_cpu, optical_mode, ALPHA_FREQ, cpu, batch_size=1)
            _ = score_images(f, bank_cpu, cpu, batch_size=1)
        t0 = time.perf_counter()
        for _ in range(10):
            f = extract_patch_grid(x_dummy, bb_cpu, optical_mode, ALPHA_FREQ, cpu, batch_size=1)
            _ = score_images(f, bank_cpu, cpu, batch_size=1)
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    del bb_cpu
    return {
        "gpu_ms_per_img": round(gpu_ms, 2),
        "gpu_fps": round(1000.0 / gpu_ms, 1),
        "cpu_ms_per_img": round(cpu_ms, 2),
        "cpu_fps": round(1000.0 / cpu_ms, 2),
    }


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Phase 1 v1 vs v2 Ablation on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    cat_data = {}
    for cat in CATS:
        tr, te, mk, lb, sub = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
        cat_data[cat] = {"train": tr, "test": te, "masks": mk.numpy(), "labels": lb, "subtypes": sub}
        print(f"  Loaded {cat}: train={len(tr)}, test={len(te)} (anom={int(lb.sum())})", flush=True)

    backbones = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    full_cfg = [
        ("Heavy_Ref_WideResNet50", "wide_resnet50", "none"),
        ("Edge_Base_ResNet18", "resnet18", "none"),
        ("Pilot_v1_Cartesian_ResNet18", "resnet18", "v1_cartesian"),
        ("Proposed_v2_RISpecAD_ResNet18", "resnet18", "v2_ri"),
        ("Edge_Base_MobileNetV3", "mobilenet_v3", "none"),
        ("Proposed_v2_RISpecAD_MobileNetV3", "mobilenet_v3", "v2_ri"),
        ("Ablation_v2_OpticalOnly", None, "v2_ri"),
    ]

    cached_feats = {}
    for m_name, arch, opt_mode in full_cfg:
        bb = backbones[arch] if arch else None
        cached_feats[m_name] = {}
        for cat in CATS:
            tr_f = extract_patch_grid(cat_data[cat]["train"], bb, opt_mode, ALPHA_FREQ, device)
            te_f = extract_patch_grid(cat_data[cat]["test"], bb, opt_mode, ALPHA_FREQ, device)
            cached_feats[m_name][cat] = (tr_f.cpu(), te_f.cpu())

    results = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "categories": CATS,
        "alpha_freq": ALPHA_FREQ,
        "full_shot": {},
        "four_shot": {},
        "latency": {},
        "paired_bootstrap": {},
    }

    print("\n=== Full-Shot Ablation (v1 Cartesian vs v2 RI-SpecAD) ===", flush=True)
    full_outputs = {}
    for m_name, arch, opt_mode in full_cfg:
        per_cat = {}
        full_outputs[m_name] = {"scores": [], "labels": [], "pos_h": [], "neg_h": []}
        bank_mb_list = []
        for cat in CATS:
            tr_f, te_f = cached_feats[m_name][cat]
            all_patches = tr_f.permute(0, 2, 3, 1).reshape(-1, tr_f.shape[1]).to(device)
            bank = greedy_coreset_subsample(all_patches, target_n=2048, seed=42)
            bank_mb_list.append(bank.numel() * 4 / 1048576.0)
            img_s, maps = score_images(te_f, bank, device)
            masks = cat_data[cat]["masks"]
            labels = cat_data[cat]["labels"]
            i_auc = exact_auroc_np(labels, img_s) * 100.0
            p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
            aupro = compute_aupro_30(masks, maps, device) * 100.0
            per_cat[cat] = {
                "image_auroc": round(i_auc, 2),
                "pixel_auroc": round(p_auc * 100.0, 2),
                "pixel_ap": round(p_ap * 100.0, 2),
                "aupro_30": round(aupro, 2),
            }
            ph, nh = build_image_histograms(masks, maps)
            full_outputs[m_name]["scores"].append(img_s)
            full_outputs[m_name]["labels"].append(labels)
            full_outputs[m_name]["pos_h"].append(ph)
            full_outputs[m_name]["neg_h"].append(nh)
            if cat == "screw":
                results["latency"][m_name] = measure_latency(backbones[arch] if arch else None, opt_mode, bank, device)

        mi = float(np.mean([per_cat[c]["image_auroc"] for c in CATS]))
        mpa = float(np.mean([per_cat[c]["pixel_auroc"] for c in CATS]))
        mpap = float(np.mean([per_cat[c]["pixel_ap"] for c in CATS]))
        mpro = float(np.mean([per_cat[c]["aupro_30"] for c in CATS]))
        results["full_shot"][m_name] = {
            "per_category": per_cat,
            "mean_image_auroc": round(mi, 2),
            "mean_pixel_auroc": round(mpa, 2),
            "mean_pixel_ap": round(mpap, 2),
            "mean_aupro_30": round(mpro, 2),
            "bank_mb_per_cat": round(float(np.mean(bank_mb_list)), 2),
        }
        print(
            f"  {m_name:34s} | I-AUC={mi:6.2f}% | P-AUC={mpa:6.2f}% | P-AP={mpap:6.2f}% | AUPRO={mpro:6.2f}% "
            f"| screw P-AP={per_cat['screw']['pixel_ap']:5.2f}% | CPU={results['latency'][m_name]['cpu_ms_per_img']}ms",
            flush=True,
        )

    for base_m, prop_m in [
        ("Edge_Base_ResNet18", "Proposed_v2_RISpecAD_ResNet18"),
        ("Pilot_v1_Cartesian_ResNet18", "Proposed_v2_RISpecAD_ResNet18"),
        ("Edge_Base_MobileNetV3", "Proposed_v2_RISpecAD_MobileNetV3"),
    ]:
        cat_boots = {}
        for idx_c, cat in enumerate(CATS):
            cat_boots[cat] = paired_bootstrap_ad(
                full_outputs[base_m]["labels"][idx_c],
                full_outputs[base_m]["scores"][idx_c],
                full_outputs[prop_m]["scores"][idx_c],
                full_outputs[base_m]["pos_h"][idx_c],
                full_outputs[base_m]["neg_h"][idx_c],
                full_outputs[prop_m]["pos_h"][idx_c],
                full_outputs[prop_m]["neg_h"][idx_c],
                n_boot=2000,
                seed=42,
            )
        results["paired_bootstrap"][f"{prop_m}_vs_{base_m}"] = cat_boots

    print("\n=== 4-Shot Ablation (3 Seeds, Fair RotAug Control) ===", flush=True)
    four_cfg = [
        ("Edge_Base_ResNet18", "resnet18", "none", False),
        ("Proposed_v2_RISpecAD_ResNet18", "resnet18", "v2_ri", False),
        ("Edge_Base_ResNet18_RotAug", "resnet18", "none", True),
        ("Proposed_v2_RISpecAD_ResNet18_RotAug", "resnet18", "v2_ri", True),
    ]
    for m_name, arch, opt_mode, use_rot in four_cfg:
        bb = backbones[arch]
        seed_means = []
        per_cat_seeds = {c: [] for c in CATS}
        # Pre-extract test once for this config
        te_cached = {c: extract_patch_grid(cat_data[c]["test"], bb, opt_mode, ALPHA_FREQ, device) for c in CATS}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            for cat in CATS:
                tr_imgs = cat_data[cat]["train"]
                idx4 = rng.choice(len(tr_imgs), size=min(4, len(tr_imgs)), replace=False)
                bank = extract_kshot_augmented(tr_imgs[idx4], bb, opt_mode, ALPHA_FREQ, device, rot_aug=use_rot)
                if len(bank) > 4096:
                    bank = greedy_coreset_subsample(bank, target_n=4096, seed=seed)
                img_s, maps = score_images(te_cached[cat], bank, device)
                masks = cat_data[cat]["masks"]
                i_auc = exact_auroc_np(cat_data[cat]["labels"], img_s) * 100.0
                p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
                aupro = compute_aupro_30(masks, maps, device) * 100.0
                per_cat_seeds[cat].append((i_auc, p_auc * 100.0, p_ap * 100.0, aupro))
            seed_means.append([float(np.mean([per_cat_seeds[c][-1][k] for c in CATS])) for k in range(4)])

        sm = np.array(seed_means)
        per_cat_sum = {}
        for c in CATS:
            arr = np.array(per_cat_seeds[c])
            per_cat_sum[c] = {
                "image_auroc_mean": round(float(arr[:, 0].mean()), 2),
                "image_auroc_sd": round(float(arr[:, 0].std(ddof=1)), 2),
                "pixel_ap_mean": round(float(arr[:, 2].mean()), 2),
                "pixel_ap_sd": round(float(arr[:, 2].std(ddof=1)), 2),
                "aupro_30_mean": round(float(arr[:, 3].mean()), 2),
                "aupro_30_sd": round(float(arr[:, 3].std(ddof=1)), 2),
            }
        results["four_shot"][m_name] = {
            "per_category": per_cat_sum,
            "mean_image_auroc_mean": round(float(sm[:, 0].mean()), 2),
            "mean_image_auroc_sd": round(float(sm[:, 0].std(ddof=1)), 2),
            "mean_pixel_auroc_mean": round(float(sm[:, 1].mean()), 2),
            "mean_pixel_auroc_sd": round(float(sm[:, 1].std(ddof=1)), 2),
            "mean_pixel_ap_mean": round(float(sm[:, 2].mean()), 2),
            "mean_pixel_ap_sd": round(float(sm[:, 2].std(ddof=1)), 2),
            "mean_aupro_30_mean": round(float(sm[:, 3].mean()), 2),
            "mean_aupro_30_sd": round(float(sm[:, 3].std(ddof=1)), 2),
        }
        print(
            f"  {m_name:38s} | I-AUC={sm[:,0].mean():6.2f}±{sm[:,0].std(ddof=1):.2f}% "
            f"| P-AP={sm[:,2].mean():6.2f}±{sm[:,2].std(ddof=1):.2f}% | AUPRO={sm[:,3].mean():6.2f}±{sm[:,3].std(ddof=1):.2f}%",
            flush=True,
        )

    results["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = RESULTS_DIR / "ablation_v1_vs_v2.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (Peak VRAM={results['peak_vram_mb']} MB, elapsed={results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
