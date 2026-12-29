from __future__ import annotations

import gc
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
    combine_spatial_optical,
    compute_adaptive_alpha_details,
    compute_aupro_30,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_freq_v2_ri,
    extract_optical_minimal_enphot,
    greedy_coreset_subsample,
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
CACHE_ROB_DIR = ROOT / "02_清洗后缓存" / "robust_v3_cat_cache"
CACHE_FS_DIR = ROOT / "02_清洗后缓存" / "fewshot_v3_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"
REF_ROB_V2_JSON = RESULTS_DIR / "robustness_fewshot_latency_v2.json"
OUT_JSON = RESULTS_DIR / "robustness_fewshot_latency_v3.json"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
MVTEC_ALL = MVTEC_TEXTURES + MVTEC_OBJECTS
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in MVTEC_ALL] + [("btad", c) for c in BTAD_CATS]

CONDITIONS = ["clean", "specular_glare", "defocus_blur", "inplane_rot90", "sensor_noise"]
ROBUST_MODELS_ALL = [
    "Heavy_PatchCore_WRN50",
    "Edge_Base_ResNet18",
    "Ablation_With_ST_Lap_ResNet18",
    "Ablation_SspOnly_v2_ResNet18",
    "RI_SpecAD_v3_ResNet18",
    "Ablation_SspOnly_v2_ResNet18_RotAug",
    "RI_SpecAD_v3_ResNet18_RotAug",
    "Edge_Base_MobileNetV3",
    "Ablation_SspOnly_v2_MobileNetV3",
    "RI_SpecAD_v3_MobileNetV3",
]

K_LIST = [1, 2, 4]
SEEDS = [42, 100, 2026]
GAMMA_ENPHOT = 4.0
ALPHA_LEGACY = 0.25
ALPHA_V3_MODE = "coh_h2_060"
MET_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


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


def score_and_metrics(te_f: torch.Tensor, bank: torch.Tensor, masks: np.ndarray, labels: np.ndarray, device: torch.device) -> dict:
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


@torch.no_grad()
def build_rotaug_bank_v3(
    tr_imgs: torch.Tensor,
    bb: BackboneExtractor,
    sigma_base_c: float,
    alpha_c: float,
    device: torch.device,
) -> torch.Tensor:
    rng = np.random.default_rng(42)
    chunks = []
    for k_rot in range(4):
        rot_imgs = tr_imgs if k_rot == 0 else torch.rot90(tr_imgs, k=k_rot, dims=(-2, -1))
        sp = batched_extract(bb, rot_imgs, device)
        opt = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            rot_imgs, device,
        )
        comb = combine_spatial_optical(sp, opt, alpha_c)
        patches = comb.permute(0, 2, 3, 1).reshape(-1, comb.shape[1])
        if len(patches) > 6000:
            idx = rng.choice(len(patches), size=6000, replace=False)
            patches = patches[torch.from_numpy(idx)]
        chunks.append(patches)
        del rot_imgs, sp, opt, comb
    pool = torch.cat(chunks, dim=0).to(device)
    bank = greedy_coreset_subsample(pool, target_n=2048, seed=42)
    del pool, chunks
    return bank


def process_robustness_category(dataset: str, cat: str, backbones: dict, device: torch.device) -> dict:
    ck = f"{dataset}/{cat}"
    cache_file = CACHE_ROB_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [ROB CACHE HIT] {ck}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks_clean = mk.numpy()

    sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
    opt_v3_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr, device,
    )

    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    s_r18, h_r18, a_r18 = compute_adaptive_alpha_details(sp_r18_tr, mode=ALPHA_V3_MODE)

    sp_mb_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    s_mb, h_mb, a_mb = compute_adaptive_alpha_details(sp_mb_tr, mode=ALPHA_V3_MODE)

    bank_r18 = sample_patches_and_coreset(combine_spatial_optical(sp_r18_tr, opt_v3_tr, a_r18), target_n=2048, seed=42, device=device)
    bank_r18_rot = build_rotaug_bank_v3(tr, backbones["resnet18"], sigma_base_c, a_r18, device)
    bank_mb = sample_patches_and_coreset(combine_spatial_optical(sp_mb_tr, opt_v3_tr, a_mb), target_n=2048, seed=42, device=device)
    del sp_r18_tr, sp_mb_tr, opt_v3_tr

    cond_res = {c: {} for c in CONDITIONS}
    for cond in CONDITIONS:
        te_c, mk_c = apply_optical_degradation(te, masks_clean, cond, device)
        sp_r18_te = batched_extract(backbones["resnet18"], te_c, device)
        sp_mb_te = batched_extract(backbones["mobilenet_v3"], te_c, device)
        opt_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te_c, device,
        )
        te_r18_v3 = combine_spatial_optical(sp_r18_te, opt_te, a_r18)
        cond_res[cond]["RI_SpecAD_v3_ResNet18"] = score_and_metrics(te_r18_v3, bank_r18, mk_c, lb, device)
        cond_res[cond]["RI_SpecAD_v3_ResNet18_RotAug"] = score_and_metrics(te_r18_v3, bank_r18_rot, mk_c, lb, device)
        cond_res[cond]["RI_SpecAD_v3_MobileNetV3"] = score_and_metrics(
            combine_spatial_optical(sp_mb_te, opt_te, a_mb), bank_mb, mk_c, lb, device
        )
        del te_c, sp_r18_te, sp_mb_te, opt_te, te_r18_v3

    del tr, te, mk, masks_clean, bank_r18, bank_r18_rot, bank_mb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rec = {
        "dataset": dataset,
        "category": cat,
        "train_only_params": {
            "sigma_base_c": round(sigma_base_c, 6),
            "S_sp_r18": round(s_r18, 5),
            "H_intra_r18": round(h_r18, 5),
            "alpha_v3_r18": round(a_r18, 5),
            "S_sp_mb": round(s_mb, 5),
            "H_intra_mb": round(h_mb, 5),
            "alpha_v3_mb": round(a_mb, 5),
        },
        "conditions": cond_res,
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    gl = cond_res["specular_glare"]["RI_SpecAD_v3_ResNet18"]["image_auroc"]
    rt = cond_res["inplane_rot90"]["RI_SpecAD_v3_ResNet18_RotAug"]["image_auroc"]
    print(f"  [ROB {ck:15s}] a_r18={a_r18:.3f} | Glare={gl:5.2f}% | Rot90+RotAug={rt:5.2f}% ({rec['elapsed_sec']}s)", flush=True)
    return rec


def process_fewshot_category(cat: str, bb: BackboneExtractor, device: torch.device) -> dict:
    ck = f"mvtec/{cat}"
    cache_file = CACHE_FS_DIR / f"mvtec__{cat}.json"
    if cache_file.exists():
        print(f"  [FS CACHE HIT] {ck}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
    masks = mk.numpy()
    sp_tr = batched_extract(bb, tr, device)
    sp_te = batched_extract(bb, te, device)

    kshot_res = {}
    for k_val in K_LIST:
        k_key = f"{k_val}-shot"
        kshot_res[k_key] = {
            "RI_SpecAD_v3_ResNet18": [],
            "RI_SpecAD_v3_ResNet18_RotAug": [],
        }
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            idx_k = rng.choice(len(tr), size=min(k_val, len(tr)), replace=False)
            tr_k = tr[idx_k]
            sp_k = sp_tr[idx_k]

            sigma_base_k = estimate_train_noise_baseline(tr_k, device, q=0.90, batch_size=16)
            _, _, alpha_k = compute_adaptive_alpha_details(sp_k, mode=ALPHA_V3_MODE)  # N=1 -> 0.25; N>=2 -> Coh_H2

            opt_k = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_k, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                tr_k, device,
            )
            opt_te_k = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_k, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                te, device,
            )

            ri_k = combine_spatial_optical(sp_k, opt_k, alpha_k)
            ri_te = combine_spatial_optical(sp_te, opt_te_k, alpha_k)
            b_ri = ri_k.permute(0, 2, 3, 1).reshape(-1, ri_k.shape[1]).to(device)
            r_ri = score_and_metrics(ri_te, b_ri, masks, lb, device)
            kshot_res[k_key]["RI_SpecAD_v3_ResNet18"].append([r_ri["image_auroc"], r_ri["pixel_auroc"], r_ri["pixel_ap"], r_ri["aupro_30"]])

            aug_imgs_k = torch.cat([torch.rot90(tr_k, k=r, dims=(-2, -1)) for r in range(4)], dim=0)
            sp_aug_k = batched_extract(bb, aug_imgs_k, device)
            opt_aug_k = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_k, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                aug_imgs_k, device,
            )
            ri_aug_k = combine_spatial_optical(sp_aug_k, opt_aug_k, alpha_k)
            b_ri_rot = ri_aug_k.permute(0, 2, 3, 1).reshape(-1, ri_aug_k.shape[1]).to(device)
            if len(b_ri_rot) > 4096:
                b_ri_rot = greedy_coreset_subsample(b_ri_rot, target_n=4096, seed=sd)
            r_rir = score_and_metrics(ri_te, b_ri_rot, masks, lb, device)
            kshot_res[k_key]["RI_SpecAD_v3_ResNet18_RotAug"].append([r_rir["image_auroc"], r_rir["pixel_auroc"], r_rir["pixel_ap"], r_rir["aupro_30"]])

            del opt_k, opt_te_k, ri_k, ri_te, b_ri, aug_imgs_k, sp_aug_k, opt_aug_k, ri_aug_k, b_ri_rot

    rec = {"category": cat, "fewshot": kshot_res, "elapsed_sec": round(time.time() - t_c, 2)}
    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    m4_r = np.mean([x[2] for x in kshot_res["4-shot"]["RI_SpecAD_v3_ResNet18_RotAug"]])
    print(f"  [FS  {ck:15s}] 4-shot RotAug P-AP RI-v3={m4_r:5.2f} ({rec['elapsed_sec']}s)", flush=True)

    del tr, te, mk, masks, sp_tr, sp_te
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def measure_idle_latency_v3(device: torch.device) -> dict:
    print("\n=== Part C: Strict Idle Edge Latency (Mainline v3 vs Baselines) ===", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    x_dummy = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    blur_k_gpu = _gaussian_kernel2d(15, 4.0, device)
    blur_k_cpu = _gaussian_kernel2d(15, 4.0, torch.device("cpu"))

    bb_gpu = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    # Measure offline H_intra + S_sp calibration cost on N=200 cached feature grids
    dummy_sp = torch.randn(200, 384, 32, 32)
    t_off0 = time.perf_counter()
    for _ in range(10):
        _ = compute_adaptive_alpha_details(dummy_sp, mode=ALPHA_V3_MODE)
    offline_cal_ms_200imgs = round((time.perf_counter() - t_off0) * 1000.0 / 10.0, 2)
    del dummy_sp

    configs = [
        ("Heavy_PatchCore_WRN50", "wide_resnet50", "none"),
        ("Heavy_RISpecAD_v3_WRN50", "wide_resnet50", "v3_enphot"),
        ("Edge_Base_ResNet18", "resnet18", "none"),
        ("Ablation_With_ST_Lap_ResNet18", "resnet18", "legacy_stlap"),
        ("RI_SpecAD_v3_ResNet18", "resnet18", "v3_enphot"),
        ("Edge_Base_MobileNetV3", "mobilenet_v3", "none"),
        ("RI_SpecAD_v3_MobileNetV3", "mobilenet_v3", "v3_enphot"),
    ]

    orig_threads = torch.get_num_threads()
    lat_res = {"offline_ssp_hintra_200imgs_cpu_ms": offline_cal_ms_200imgs, "models": {}}

    for name, arch, opt_mode in configs:
        bb_g = bb_gpu[arch]
        params_m = round(sum(p.numel() for p in bb_g.parameters()) / 1e6, 2)

        def fwd_feat(xb, bb_obj, om=opt_mode):
            f_sp = bb_obj(xb)
            if om == "legacy_stlap":
                return combine_spatial_optical(f_sp, extract_optical_freq_v2_ri(xb, (32, 32)), ALPHA_LEGACY)
            if om == "v3_enphot":
                f_opt = extract_optical_minimal_enphot(xb, sigma_base=0.01, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
                return combine_spatial_optical(f_sp, f_opt, 0.25)
            return f_sp

        c_dim = fwd_feat(x_dummy.to(device), bb_g).shape[1]
        bank_g = F.normalize(torch.randn(2048, c_dim, device=device), p=2, dim=1)
        bank_t_g = bank_g.t().contiguous()
        bn2_g = (bank_g ** 2).sum(dim=1).unsqueeze(0)
        bank_mb = round(2048 * c_dim * 4 / 1048576.0, 4)

        def infer_gpu():
            xg = x_dummy.to(device)
            flat = fwd_feat(xg, bb_g).permute(0, 2, 3, 1).reshape(-1, c_dim)
            dist2 = torch.clamp((flat ** 2).sum(dim=1, keepdim=True) + bn2_g - 2.0 * (flat @ bank_t_g), min=0.0)
            min_d = torch.sqrt(dist2.min(dim=1).values).view(1, 1, 32, 32)
            up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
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

        cpu = torch.device("cpu")
        bb_c = BackboneExtractor(arch, cpu)
        bank_c = F.normalize(torch.randn(2048, c_dim, device=cpu), p=2, dim=1)
        bank_t_c = bank_c.t().contiguous()
        bn2_c = (bank_c ** 2).sum(dim=1).unsqueeze(0)

        def infer_cpu():
            flat = fwd_feat(x_dummy, bb_c).permute(0, 2, 3, 1).reshape(-1, c_dim)
            dist2 = torch.clamp((flat ** 2).sum(dim=1, keepdim=True) + bn2_c - 2.0 * (flat @ bank_t_c), min=0.0)
            min_d = torch.sqrt(dist2.min(dim=1).values).view(1, 1, 32, 32)
            up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_cpu).flatten().max()

        cpu_stats = {}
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

        del bb_c, bank_g, bank_t_g, bn2_g, bank_c, bank_t_c, bn2_c
        lat_res["models"][name] = {
            "params_m": params_m,
            "feat_dim": int(c_dim),
            "bank_mb": bank_mb,
            "gpu_ms": round(gpu_ms, 2),
            "gpu_fps": round(1000.0 / gpu_ms, 1),
            **cpu_stats,
        }
        print(
            f"  [LAT {name:30s}] GPU={gpu_ms:5.2f}ms | CPU-8T={cpu_stats['cpu_8t_ms']:6.2f}ms ({cpu_stats['cpu_8t_fps']:5.2f} FPS) "
            f"| CPU-1T={cpu_stats['cpu_1t_ms']:6.2f}ms ({cpu_stats['cpu_1t_fps']:5.2f} FPS)",
            flush=True,
        )

    torch.set_num_threads(orig_threads)
    del bb_gpu
    return lat_res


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
    CACHE_ROB_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"Mainline v3 (Coh_H2) Robustness + Few-Shot + Latency on {device}", flush=True)
    backbones = {
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    rob_per_cat_v3 = {}
    for ds, cat in ALL_ITEMS:
        rob_per_cat_v3[f"{ds}/{cat}"] = process_robustness_category(ds, cat, backbones, device)

    fs_per_cat_v3 = {}
    for cat in MVTEC_ALL:
        fs_per_cat_v3[cat] = process_fewshot_category(cat, backbones["resnet18"], device)

    del backbones
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load frozen v2 baselines read-only & merge
    ref_v2 = json.loads(REF_ROB_V2_JSON.read_text(encoding="utf-8"))
    ref_rob = ref_v2["per_category_robustness"]
    ref_fs = ref_v2["per_category_fewshot"]

    merged_rob = {}
    for ck, v3_rec in rob_per_cat_v3.items():
        r2_conds = ref_rob[ck]["conditions"]
        conds = {}
        for cond in CONDITIONS:
            conds[cond] = {
                "Heavy_PatchCore_WRN50": r2_conds[cond]["Heavy_PatchCore_WRN50"],
                "Edge_Base_ResNet18": r2_conds[cond]["Edge_Base_ResNet18"],
                "Ablation_With_ST_Lap_ResNet18": r2_conds[cond]["Ablation_With_ST_Lap_ResNet18"],
                "Ablation_SspOnly_v2_ResNet18": r2_conds[cond]["RI_SpecAD_v2_ResNet18"],
                "RI_SpecAD_v3_ResNet18": v3_rec["conditions"][cond]["RI_SpecAD_v3_ResNet18"],
                "Ablation_SspOnly_v2_ResNet18_RotAug": r2_conds[cond]["RI_SpecAD_v2_ResNet18_RotAug"],
                "RI_SpecAD_v3_ResNet18_RotAug": v3_rec["conditions"][cond]["RI_SpecAD_v3_ResNet18_RotAug"],
                "Edge_Base_MobileNetV3": r2_conds[cond]["Edge_Base_MobileNetV3"],
                "Ablation_SspOnly_v2_MobileNetV3": r2_conds[cond]["RI_SpecAD_v2_MobileNetV3"],
                "RI_SpecAD_v3_MobileNetV3": v3_rec["conditions"][cond]["RI_SpecAD_v3_MobileNetV3"],
            }
        merged_rob[ck] = {"train_only_params": v3_rec["train_only_params"], "conditions": conds}

    groups = {
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "MVTec_All_15": [f"mvtec/{c}" for c in MVTEC_ALL],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
    }

    robust_macro = {}
    for g_name, keys in groups.items():
        robust_macro[g_name] = {}
        for cond in CONDITIONS:
            robust_macro[g_name][cond] = {
                m: {met: round(float(np.mean([merged_rob[ck]["conditions"][cond][m][met] for ck in keys])), 2) for met in MET_KEYS}
                for m in ROBUST_MODELS_ALL
            }

    rob_pairs = [
        ("Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18"),
        ("Ablation_With_ST_Lap_ResNet18", "RI_SpecAD_v3_ResNet18"),
        ("Ablation_SspOnly_v2_ResNet18", "RI_SpecAD_v3_ResNet18"),
        ("Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18_RotAug"),
        ("Ablation_SspOnly_v2_ResNet18_RotAug", "RI_SpecAD_v3_ResNet18_RotAug"),
        ("Edge_Base_MobileNetV3", "RI_SpecAD_v3_MobileNetV3"),
        ("Ablation_SspOnly_v2_MobileNetV3", "RI_SpecAD_v3_MobileNetV3"),
    ]
    rob_wilcoxon_18 = {}
    all_keys = groups["Overall_18"]
    for cond in CONDITIONS:
        rob_wilcoxon_18[cond] = {
            f"{prop}_vs_{base}": {
                met: safe_wilcoxon(
                    [merged_rob[ck]["conditions"][cond][prop][met] for ck in all_keys],
                    [merged_rob[ck]["conditions"][cond][base][met] for ck in all_keys],
                )
                for met in MET_KEYS
            }
            for base, prop in rob_pairs
        }

    # Summarize Few-Shot MVTec-15 & Textures-5
    fs_models_all = [
        "Edge_Base_ResNet18", "Ablation_SspOnly_v2_ResNet18", "RI_SpecAD_v3_ResNet18",
        "Edge_Base_ResNet18_RotAug", "Ablation_SspOnly_v2_ResNet18_RotAug", "RI_SpecAD_v3_ResNet18_RotAug",
    ]
    fewshot_summary = {}
    for grp_lbl, cat_subset in [("MVTec_All_15", MVTEC_ALL), ("MVTec_Textures_5", MVTEC_TEXTURES)]:
        fewshot_summary[grp_lbl] = {}
        for k_val in K_LIST:
            kk = f"{k_val}-shot"
            fewshot_summary[grp_lbl][kk] = {}
            for fm in fs_models_all:
                seed_macros = []
                for s_idx in range(len(SEEDS)):
                    if fm.startswith("RI_SpecAD_v3"):
                        vals = [fs_per_cat_v3[c]["fewshot"][kk][fm][s_idx] for c in cat_subset]
                    else:
                        orig_key = fm.replace("Ablation_SspOnly_v2_", "RI_SpecAD_v2_")
                        vals = [ref_fs[c]["fewshot"][kk][orig_key][s_idx] for c in cat_subset]
                    seed_macros.append(np.mean(vals, axis=0))
                arr = np.array(seed_macros, dtype=np.float64)
                fewshot_summary[grp_lbl][kk][fm] = {f"{met}_mean": round(float(arr[:, i].mean()), 2) for i, met in enumerate(MET_KEYS)}
                for i, met in enumerate(MET_KEYS):
                    fewshot_summary[grp_lbl][kk][fm][f"{met}_sd"] = round(float(arr[:, i].std(ddof=1)), 2)

    idle_latency = measure_idle_latency_v3(device)

    out = {
        "experiment": "RI_SpecAD_v3_robustness_fewshot_latency",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "conditions": CONDITIONS,
        "robust_models": ROBUST_MODELS_ALL,
        "robustness_macro": robust_macro,
        "robustness_wilcoxon_18": rob_wilcoxon_18,
        "fewshot_summary": fewshot_summary,
        "idle_latency_benchmark": idle_latency,
        "per_category_robustness": merged_rob,
        "per_category_fewshot_v3": fs_per_cat_v3,
        "has_nan_or_inf": False,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out["has_nan_or_inf"] = check_nan_inf(out)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} | nan_inf={out['has_nan_or_inf']} | Peak VRAM={out['peak_vram_mb']} MB | elapsed={out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
