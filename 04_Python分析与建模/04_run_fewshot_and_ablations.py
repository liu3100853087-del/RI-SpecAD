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
    combine_spatial_optical,
    compute_aupro_30,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_kshot_augmented,
    extract_optical_modular,
    greedy_coreset_subsample,
    load_ad_category,
    score_images,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "fewshot_ablation_cache"
RESULTS_DIR = ROOT / "05_实验结果"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill", "screw", "toothbrush", "transistor", "zipper"]
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)] + [("btad", c) for c in BTAD_CATS]

K_LIST = [1, 2, 4]
SEEDS = [42, 100, 2026]
ALPHA_LIST = [0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00]
MODULAR_VARIANTS = [
    ("Base_Spatial", None),
    ("+Homomorphic_Only", "homomorphic_only"),
    ("+Homo_AnnularFFT", "homo_fft"),
    ("+Homo_PhaseOnly", "homo_phase"),
    ("+Homo_StructureTensor", "homo_st"),
    ("NoHomo_Full_Optical", "no_homo_full"),
    ("Full_RI_SpecAD", "full_v2"),
]


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


def eval_bank(te_f_cpu: torch.Tensor, bank: torch.Tensor, masks: np.ndarray, labels: np.ndarray, device: torch.device) -> list[float]:
    img_s, maps = score_images(te_f_cpu, bank, device)
    i_auc = exact_auroc_np(labels, img_s) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    del maps
    return [round(i_auc, 2), round(p_auc * 100.0, 2), round(p_ap * 100.0, 2), round(aupro, 2)]


def eval_fullshot_combo(tr_f: torch.Tensor, te_f: torch.Tensor, masks: np.ndarray, labels: np.ndarray, device: torch.device) -> dict:
    all_p = tr_f.permute(0, 2, 3, 1).reshape(-1, tr_f.shape[1]).to(device)
    bank = greedy_coreset_subsample(all_p, target_n=2048, seed=42)
    vals = eval_bank(te_f, bank, masks, labels, device)
    del all_p, bank
    return {"image_auroc": vals[0], "pixel_auroc": vals[1], "pixel_ap": vals[2], "aupro_30": vals[3]}


def process_category(dataset: str, cat: str, bb: BackboneExtractor, device: torch.device) -> dict:
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks = mk.numpy()

    sp_tr = batched_extract(bb, tr, device)
    sp_te = batched_extract(bb, te, device)
    v2_tr = batched_extract(lambda x: extract_optical_modular(x, "full_v2", (32, 32)), tr, device)
    v2_te = batched_extract(lambda x: extract_optical_modular(x, "full_v2", (32, 32)), te, device)

    base_tr = combine_spatial_optical(sp_tr, None, 0.0)
    base_te = combine_spatial_optical(sp_te, None, 0.0)
    ri_tr = combine_spatial_optical(sp_tr, v2_tr, 0.25)
    ri_te = combine_spatial_optical(sp_te, v2_te, 0.25)

    # Part A: Few-Shot K in {1, 2, 4}, 3 seeds
    kshot_res = {}
    for k_val in K_LIST:
        k_key = f"{k_val}-shot"
        kshot_res[k_key] = {
            "Edge_Base_ResNet18": [],
            "RI_SpecAD_ResNet18": [],
            "Edge_Base_ResNet18_RotAug": [],
            "RI_SpecAD_ResNet18_RotAug": [],
        }
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            idx_k = rng.choice(len(tr), size=min(k_val, len(tr)), replace=False)

            b_base = base_tr[idx_k].permute(0, 2, 3, 1).reshape(-1, base_tr.shape[1]).to(device)
            kshot_res[k_key]["Edge_Base_ResNet18"].append(eval_bank(base_te, b_base, masks, lb, device))

            b_ri = ri_tr[idx_k].permute(0, 2, 3, 1).reshape(-1, ri_tr.shape[1]).to(device)
            kshot_res[k_key]["RI_SpecAD_ResNet18"].append(eval_bank(ri_te, b_ri, masks, lb, device))

            b_base_rot = extract_kshot_augmented(tr[idx_k], bb, "none", 0.25, device, rot_aug=True)
            if len(b_base_rot) > 4096:
                b_base_rot = greedy_coreset_subsample(b_base_rot, target_n=4096, seed=sd)
            kshot_res[k_key]["Edge_Base_ResNet18_RotAug"].append(eval_bank(base_te, b_base_rot, masks, lb, device))

            b_ri_rot = extract_kshot_augmented(tr[idx_k], bb, "v2_ri", 0.25, device, rot_aug=True)
            if len(b_ri_rot) > 4096:
                b_ri_rot = greedy_coreset_subsample(b_ri_rot, target_n=4096, seed=sd)
            kshot_res[k_key]["RI_SpecAD_ResNet18_RotAug"].append(eval_bank(ri_te, b_ri_rot, masks, lb, device))

            del b_base, b_ri, b_base_rot, b_ri_rot

    # Part B & C on MVTec-15 only
    modular_res = {}
    alpha_res = {}
    if dataset == "mvtec":
        # Part C: alpha sensitivity
        for alp in ALPHA_LIST:
            a_key = f"{alp:.2f}"
            if alp == 0.0:
                alpha_res[a_key] = eval_fullshot_combo(base_tr, base_te, masks, lb, device)
            elif abs(alp - 0.25) < 1e-9:
                alpha_res[a_key] = eval_fullshot_combo(ri_tr, ri_te, masks, lb, device)
            else:
                tr_c = combine_spatial_optical(sp_tr, v2_tr, alp)
                te_c = combine_spatial_optical(sp_te, v2_te, alp)
                alpha_res[a_key] = eval_fullshot_combo(tr_c, te_c, masks, lb, device)
                del tr_c, te_c

        # Part B: 7-way modular ablation (alpha = 0.25)
        modular_res["Base_Spatial"] = alpha_res["0.00"]
        modular_res["Full_RI_SpecAD"] = alpha_res["0.25"]
        for m_name, var_name in MODULAR_VARIANTS:
            if m_name in modular_res:
                continue
            opt_tr_m = batched_extract(lambda x, v=var_name: extract_optical_modular(x, v, (32, 32)), tr, device)
            opt_te_m = batched_extract(lambda x, v=var_name: extract_optical_modular(x, v, (32, 32)), te, device)
            tr_m = combine_spatial_optical(sp_tr, opt_tr_m, 0.25)
            te_m = combine_spatial_optical(sp_te, opt_te_m, 0.25)
            modular_res[m_name] = eval_fullshot_combo(tr_m, te_m, masks, lb, device)
            del opt_tr_m, opt_te_m, tr_m, te_m

    rec = {
        "dataset": dataset,
        "category": cat,
        "fewshot": kshot_res,
        "modular_ablation": modular_res,
        "alpha_sensitivity": alpha_res,
        "elapsed_sec": round(time.time() - t_c, 2),
    }
    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    r4_b = np.mean(kshot_res["4-shot"]["Edge_Base_ResNet18_RotAug"], axis=0)
    r4_p = np.mean(kshot_res["4-shot"]["RI_SpecAD_ResNet18_RotAug"], axis=0)
    print(
        f"  [{cat_key:16s}] 4-Shot+Rot I/P-AP/PRO: Base={r4_b[0]:5.2f}/{r4_b[2]:5.2f}/{r4_b[3]:5.2f} "
        f"-> RI-SpecAD={r4_p[0]:5.2f}/{r4_p[2]:5.2f}/{r4_p[3]:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks, sp_tr, sp_te, v2_tr, v2_te, base_tr, base_te, ri_tr, ri_te
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Phase 2 Few-Shot & Ablations on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    bb = BackboneExtractor("resnet18", device)
    per_cat = {}
    for ds, cat in ALL_ITEMS:
        per_cat[f"{ds}/{cat}"] = process_category(ds, cat, bb, device)

    groups = {
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "MVTec_All_15": [f"mvtec/{c}" for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
    }

    # Summarize Part A: Few-Shot Mean ± SD over 3 seeds per group
    fewshot_summary = {}
    fs_models = ["Edge_Base_ResNet18", "RI_SpecAD_ResNet18", "Edge_Base_ResNet18_RotAug", "RI_SpecAD_ResNet18_RotAug"]
    for g_name in ["MVTec_All_15", "BTAD_All_3", "Overall_18"]:
        keys = groups[g_name]
        fewshot_summary[g_name] = {}
        for k_val in K_LIST:
            k_key = f"{k_val}-shot"
            fewshot_summary[g_name][k_key] = {}
            for m_name in fs_models:
                # Shape [3_seeds, N_cats, 4_metrics]
                seed_cat_arr = np.array([
                    [per_cat[ck]["fewshot"][k_key][m_name][s_i] for ck in keys]
                    for s_i in range(len(SEEDS))
                ], dtype=np.float64)
                macro_per_seed = seed_cat_arr.mean(axis=1)  # [3, 4]
                fewshot_summary[g_name][k_key][m_name] = {
                    "image_auroc_mean": round(float(macro_per_seed[:, 0].mean()), 2),
                    "image_auroc_sd": round(float(macro_per_seed[:, 0].std(ddof=1)), 2),
                    "pixel_auroc_mean": round(float(macro_per_seed[:, 1].mean()), 2),
                    "pixel_auroc_sd": round(float(macro_per_seed[:, 1].std(ddof=1)), 2),
                    "pixel_ap_mean": round(float(macro_per_seed[:, 2].mean()), 2),
                    "pixel_ap_sd": round(float(macro_per_seed[:, 2].std(ddof=1)), 2),
                    "aupro_30_mean": round(float(macro_per_seed[:, 3].mean()), 2),
                    "aupro_30_sd": round(float(macro_per_seed[:, 3].std(ddof=1)), 2),
                }

    # Summarize Part B: Modular Ablation on MVTec groups
    modular_summary = {}
    for g_name in ["MVTec_Textures_5", "MVTec_Objects_10", "MVTec_All_15"]:
        keys = groups[g_name]
        modular_summary[g_name] = {}
        for m_name, _ in MODULAR_VARIANTS:
            modular_summary[g_name][m_name] = {
                met: round(float(np.mean([per_cat[ck]["modular_ablation"][m_name][met] for ck in keys])), 2)
                for met in ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]
            }

    # Summarize Part C: alpha_freq sweep on MVTec_All_15 & MVTec_Textures_5
    alpha_summary = {}
    for g_name in ["MVTec_Textures_5", "MVTec_All_15"]:
        keys = groups[g_name]
        alpha_summary[g_name] = {}
        for alp in ALPHA_LIST:
            a_key = f"{alp:.2f}"
            alpha_summary[g_name][a_key] = {
                met: round(float(np.mean([per_cat[ck]["alpha_sensitivity"][a_key][met] for ck in keys])), 2)
                for met in ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]
            }

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "fewshot_summary": fewshot_summary,
        "modular_ablation_mvtec": modular_summary,
        "alpha_sensitivity_mvtec": alpha_summary,
        "per_category": per_cat,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "fewshot_and_ablations.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (Peak VRAM={out['peak_vram_mb']} MB, elapsed={out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
