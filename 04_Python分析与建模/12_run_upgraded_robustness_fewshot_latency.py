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
    combine_spatial_optical,
    compute_adaptive_alpha,
    compute_aupro_30,
    compute_homomorphic_refl,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_freq_v1_cartesian,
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
CACHE_ROB_DIR = ROOT / "02_清洗后缓存" / "robust_v2_cat_cache"
CACHE_FS_DIR = ROOT / "02_清洗后缓存" / "fewshot_v2_cat_cache"
QUAL_NPZ = ROOT / "02_清洗后缓存" / "qualitative_examples_v2.npz"
RESULTS_DIR = ROOT / "05_实验结果"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
MVTEC_ALL = MVTEC_TEXTURES + MVTEC_OBJECTS
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in MVTEC_ALL] + [("btad", c) for c in BTAD_CATS]

CONDITIONS = ["clean", "specular_glare", "defocus_blur", "inplane_rot90", "sensor_noise"]
ROBUST_MODELS = [
    "Heavy_PatchCore_WRN50",
    "Edge_Base_ResNet18",
    "Ablation_With_ST_Lap_ResNet18",
    "RI_SpecAD_v2_ResNet18",
    "RI_SpecAD_v2_ResNet18_RotAug",
    "Edge_Base_MobileNetV3",
    "RI_SpecAD_v2_MobileNetV3",
]

K_LIST = [1, 2, 4]
SEEDS = [42, 100, 2026]
ALPHA_LEGACY = 0.25
GAMMA_ENPHOT = 4.0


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
def build_rotaug_bank_v2(
    tr_imgs: torch.Tensor,
    bb: BackboneExtractor,
    sigma_base_c: float,
    alpha_c: float,
    device: torch.device,
) -> torch.Tensor:
    """Build {0,90,180,270} RotAug bank using alpha_c & sigma_base_c estimated strictly on clean unaugmented tr."""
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
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_ROB_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [ROB CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks_clean = mk.numpy()

    sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
    opt_v2_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr, device,
    )

    def make_bank(f_tr):
        return sample_patches_and_coreset(f_tr, target_n=2048, seed=42, device=device)

    # Build WRN50 bank first & free immediately
    sp_wrn_tr = batched_extract(backbones["wide_resnet50"], tr, device)
    bank_wrn = make_bank(sp_wrn_tr)
    del sp_wrn_tr

    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    s_sp_r18, alpha_r18 = compute_adaptive_alpha(sp_r18_tr, mode="quad_060")

    sp_mb_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    s_sp_mb, alpha_mb = compute_adaptive_alpha(sp_mb_tr, mode="quad_060")

    opt_stlap_tr = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), tr, device)

    banks = {
        "Heavy_PatchCore_WRN50": bank_wrn,
        "Edge_Base_ResNet18": make_bank(sp_r18_tr),
        "Ablation_With_ST_Lap_ResNet18": make_bank(combine_spatial_optical(sp_r18_tr, opt_stlap_tr, ALPHA_LEGACY)),
        "RI_SpecAD_v2_ResNet18": make_bank(combine_spatial_optical(sp_r18_tr, opt_v2_tr, alpha_r18)),
        "RI_SpecAD_v2_ResNet18_RotAug": build_rotaug_bank_v2(tr, backbones["resnet18"], sigma_base_c, alpha_r18, device),
        "Edge_Base_MobileNetV3": make_bank(sp_mb_tr),
        "RI_SpecAD_v2_MobileNetV3": make_bank(combine_spatial_optical(sp_mb_tr, opt_v2_tr, alpha_mb)),
    }
    del sp_r18_tr, sp_mb_tr, opt_stlap_tr, opt_v2_tr

    cond_res = {c: {} for c in CONDITIONS}
    for cond in CONDITIONS:
        te_c, mk_c = apply_optical_degradation(te, masks_clean, cond, device)
        sp_wrn_te = batched_extract(backbones["wide_resnet50"], te_c, device)
        cond_res[cond]["Heavy_PatchCore_WRN50"] = score_and_metrics(sp_wrn_te, banks["Heavy_PatchCore_WRN50"], mk_c, lb, device)
        del sp_wrn_te

        sp_r18_te = batched_extract(backbones["resnet18"], te_c, device)
        sp_mb_te = batched_extract(backbones["mobilenet_v3"], te_c, device)
        opt_stlap_te = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), te_c, device)
        opt_v2_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te_c, device,
        )

        te_r18_v2 = combine_spatial_optical(sp_r18_te, opt_v2_te, alpha_r18)
        cond_res[cond]["Edge_Base_ResNet18"] = score_and_metrics(sp_r18_te, banks["Edge_Base_ResNet18"], mk_c, lb, device)
        cond_res[cond]["Ablation_With_ST_Lap_ResNet18"] = score_and_metrics(
            combine_spatial_optical(sp_r18_te, opt_stlap_te, ALPHA_LEGACY),
            banks["Ablation_With_ST_Lap_ResNet18"], mk_c, lb, device,
        )
        cond_res[cond]["RI_SpecAD_v2_ResNet18"] = score_and_metrics(te_r18_v2, banks["RI_SpecAD_v2_ResNet18"], mk_c, lb, device)
        cond_res[cond]["RI_SpecAD_v2_ResNet18_RotAug"] = score_and_metrics(te_r18_v2, banks["RI_SpecAD_v2_ResNet18_RotAug"], mk_c, lb, device)
        cond_res[cond]["Edge_Base_MobileNetV3"] = score_and_metrics(sp_mb_te, banks["Edge_Base_MobileNetV3"], mk_c, lb, device)
        cond_res[cond]["RI_SpecAD_v2_MobileNetV3"] = score_and_metrics(
            combine_spatial_optical(sp_mb_te, opt_v2_te, alpha_mb),
            banks["RI_SpecAD_v2_MobileNetV3"], mk_c, lb, device,
        )
        del te_c, sp_r18_te, sp_mb_te, opt_stlap_te, opt_v2_te, te_r18_v2

    rec = {
        "dataset": dataset,
        "category": cat,
        "train_only_params": {
            "sigma_base_c": round(sigma_base_c, 6),
            "S_sp_r18": round(s_sp_r18, 5),
            "alpha_r18": round(alpha_r18, 5),
            "S_sp_mb": round(s_sp_mb, 5),
            "alpha_mb": round(alpha_mb, 5),
        },
        "conditions": cond_res,
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    g_b = cond_res["specular_glare"]["Edge_Base_ResNet18"]["image_auroc"]
    g_v2 = cond_res["specular_glare"]["RI_SpecAD_v2_ResNet18"]["image_auroc"]
    r_b = cond_res["inplane_rot90"]["Edge_Base_ResNet18"]["image_auroc"]
    r_rot = cond_res["inplane_rot90"]["RI_SpecAD_v2_ResNet18_RotAug"]["image_auroc"]
    print(
        f"  [ROB {cat_key:15s}] Glare Base->{g_v2:5.2f} (Base={g_b:5.2f}) | Rot90 Base={r_b:5.2f}->RotAug={r_rot:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks_clean, banks
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def process_fewshot_category(cat: str, bb: BackboneExtractor, device: torch.device) -> dict:
    cat_key = f"mvtec/{cat}"
    cache_file = CACHE_FS_DIR / f"mvtec__{cat}.json"
    if cache_file.exists():
        print(f"  [FS CACHE HIT] {cat_key}", flush=True)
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
            "Edge_Base_ResNet18": [],
            "RI_SpecAD_v2_ResNet18": [],
            "Edge_Base_ResNet18_RotAug": [],
            "RI_SpecAD_v2_ResNet18_RotAug": [],
        }
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            idx_k = rng.choice(len(tr), size=min(k_val, len(tr)), replace=False)
            tr_k = tr[idx_k]
            sp_k = sp_tr[idx_k]

            sigma_base_k = estimate_train_noise_baseline(tr_k, device, q=0.90, batch_size=16)
            _, alpha_k = compute_adaptive_alpha(sp_k, mode="quad_060")  # N=1 -> 0.25; N>=2 -> Bessel ANOVA

            opt_k = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_k, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                tr_k, device,
            )
            opt_te_k = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_k, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                te, device,
            )

            # Base without RotAug
            b_base = sp_k.permute(0, 2, 3, 1).reshape(-1, sp_k.shape[1]).to(device)
            r_b = score_and_metrics(sp_te, b_base, masks, lb, device)
            kshot_res[k_key]["Edge_Base_ResNet18"].append([r_b["image_auroc"], r_b["pixel_auroc"], r_b["pixel_ap"], r_b["aupro_30"]])

            # v2 without RotAug
            ri_k = combine_spatial_optical(sp_k, opt_k, alpha_k)
            ri_te = combine_spatial_optical(sp_te, opt_te_k, alpha_k)
            b_ri = ri_k.permute(0, 2, 3, 1).reshape(-1, ri_k.shape[1]).to(device)
            r_ri = score_and_metrics(ri_te, b_ri, masks, lb, device)
            kshot_res[k_key]["RI_SpecAD_v2_ResNet18"].append([r_ri["image_auroc"], r_ri["pixel_auroc"], r_ri["pixel_ap"], r_ri["aupro_30"]])

            # Base + RotAug
            aug_imgs_k = torch.cat([torch.rot90(tr_k, k=r, dims=(-2, -1)) for r in range(4)], dim=0)
            sp_aug_k = batched_extract(bb, aug_imgs_k, device)
            b_base_rot = sp_aug_k.permute(0, 2, 3, 1).reshape(-1, sp_aug_k.shape[1]).to(device)
            if len(b_base_rot) > 4096:
                b_base_rot = greedy_coreset_subsample(b_base_rot, target_n=4096, seed=sd)
            r_br = score_and_metrics(sp_te, b_base_rot, masks, lb, device)
            kshot_res[k_key]["Edge_Base_ResNet18_RotAug"].append([r_br["image_auroc"], r_br["pixel_auroc"], r_br["pixel_ap"], r_br["aupro_30"]])

            # v2 + RotAug (using unaugmented sigma_base_k and alpha_k!)
            opt_aug_k = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_k, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                aug_imgs_k, device,
            )
            ri_aug_k = combine_spatial_optical(sp_aug_k, opt_aug_k, alpha_k)
            b_ri_rot = ri_aug_k.permute(0, 2, 3, 1).reshape(-1, ri_aug_k.shape[1]).to(device)
            if len(b_ri_rot) > 4096:
                b_ri_rot = greedy_coreset_subsample(b_ri_rot, target_n=4096, seed=sd)
            r_rir = score_and_metrics(ri_te, b_ri_rot, masks, lb, device)
            kshot_res[k_key]["RI_SpecAD_v2_ResNet18_RotAug"].append([r_rir["image_auroc"], r_rir["pixel_auroc"], r_rir["pixel_ap"], r_rir["aupro_30"]])

            del opt_k, opt_te_k, b_base, ri_k, ri_te, b_ri, aug_imgs_k, sp_aug_k, b_base_rot, opt_aug_k, ri_aug_k, b_ri_rot

    rec = {"category": cat, "fewshot": kshot_res, "elapsed_sec": round(time.time() - t_c, 2)}
    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    m4_b = np.mean([x[2] for x in kshot_res["4-shot"]["Edge_Base_ResNet18_RotAug"]])
    m4_r = np.mean([x[2] for x in kshot_res["4-shot"]["RI_SpecAD_v2_ResNet18_RotAug"]])
    print(f"  [FS  {cat_key:15s}] 4-shot RotAug P-AP Base={m4_b:5.2f} -> RI-v2={m4_r:5.2f} ({rec['elapsed_sec']}s)", flush=True)

    del tr, te, mk, masks, sp_tr, sp_te
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def export_qualitative_examples_v2(backbones: dict, device: torch.device) -> list[str]:
    targets = [
        ("mvtec", "grid"),
        ("mvtec", "tile"),
        ("mvtec", "metal_nut"),
        ("mvtec", "screw"),
        ("btad", "01"),
        ("btad", "02"),
    ]
    bundle = {}
    saved_keys = []
    bb = backbones["resnet18"]
    for ds, cat in targets:
        tr, te, mk, lb, sub = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        masks = mk.numpy()

        sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        sp_tr = batched_extract(bb, tr, device)
        sp_te = batched_extract(bb, te, device)
        _, alpha_c = compute_adaptive_alpha(sp_tr, mode="quad_060")

        stlap_tr = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), tr, device)
        stlap_te = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), te, device)
        v2_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        v2_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te, device,
        )

        def make_b(f):
            return sample_patches_and_coreset(f, target_n=2048, seed=42, device=device)

        _, maps_base = score_images(sp_te, make_b(sp_tr), device)
        _, maps_legacy = score_images(combine_spatial_optical(sp_te, stlap_te, ALPHA_LEGACY), make_b(combine_spatial_optical(sp_tr, stlap_tr, ALPHA_LEGACY)), device)
        _, maps_v2 = score_images(combine_spatial_optical(sp_te, v2_te, alpha_c), make_b(combine_spatial_optical(sp_tr, v2_tr, alpha_c)), device)

        anom_idx = np.where(lb == 1)[0]
        areas = np.array([masks[i].sum() for i in anom_idx])
        pick = int(anom_idx[int(np.argsort(areas)[int(0.65 * len(areas))])])

        x_one = te[pick:pick + 1].to(device)
        refl = compute_homomorphic_refl(x_one, use_homo=True)
        F_img = torch.fft.rfft2(refl, norm="ortho")
        fy = torch.fft.fftfreq(IMG_SIZE, d=1.0, device=device)
        fx = torch.fft.rfftfreq(IMG_SIZE, d=1.0, device=device)
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        rr = torch.sqrt(yy ** 2 + xx ** 2)
        w_high = 1.0 - torch.exp(-(rr ** 2) / (2.0 * 0.22 ** 2))
        from ri_specad import estimate_immerkaer_sigma
        sig_img = estimate_immerkaer_sigma(refl)
        sig_exc2 = torch.clamp(sig_img ** 2 - (sigma_base_c ** 2), min=0.0).view(-1, 1, 1, 1)
        phase_spec = F_img / torch.sqrt(torch.abs(F_img) ** 2 + GAMMA_ENPHOT * sig_exc2 + 1e-12)
        en_phot_map = torch.abs(torch.fft.irfft2(phase_spec * w_high[None, None], s=(IMG_SIZE, IMG_SIZE), norm="ortho"))

        k_str = f"{ds}__{cat}"
        saved_keys.append(k_str)
        bundle[f"{k_str}__rgb"] = te[pick].permute(1, 2, 0).numpy().astype(np.float32)
        bundle[f"{k_str}__gt"] = masks[pick].astype(np.uint8)
        bundle[f"{k_str}__subtype"] = np.array(str(sub[pick]))
        bundle[f"{k_str}__homo_refl"] = refl.squeeze().cpu().numpy().astype(np.float32)
        bundle[f"{k_str}__en_phot_map"] = en_phot_map.squeeze().cpu().numpy().astype(np.float32)
        bundle[f"{k_str}__map_base_r18"] = maps_base[pick].astype(np.float32)
        bundle[f"{k_str}__map_legacy_stlap"] = maps_legacy[pick].astype(np.float32)
        bundle[f"{k_str}__map_rispecad_v2"] = maps_v2[pick].astype(np.float32)

        del tr, te, mk, sp_tr, sp_te, stlap_tr, stlap_te, v2_tr, v2_te, maps_base, maps_legacy, maps_v2

    bundle["keys"] = np.array(saved_keys)
    np.savez_compressed(QUAL_NPZ, **bundle)
    print(f"[QUAL] Exported {len(saved_keys)} qualitative heatmaps to {QUAL_NPZ}", flush=True)
    return saved_keys


@torch.no_grad()
def measure_idle_latency_9models(device: torch.device) -> dict:
    print("\n=== Part C: Strict Idle Edge Latency (All 9 Benchmark Models) ===", flush=True)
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

    configs = [
        ("Heavy_PatchCore_WRN50", "wide_resnet50", "none", "patchcore"),
        ("Heavy_RISpecAD_v2_WRN50", "wide_resnet50", "v2_enphot", "patchcore"),
        ("PaDiM_ResNet18", "resnet18", "none", "padim"),
        ("Edge_Base_ResNet18", "resnet18", "none", "patchcore"),
        ("Pilot_v1_Cartesian_ResNet18", "resnet18", "v1_cartesian", "patchcore"),
        ("Ablation_With_ST_Lap_ResNet18", "resnet18", "legacy_stlap", "patchcore"),
        ("RI_SpecAD_v2_ResNet18", "resnet18", "v2_enphot", "patchcore"),
        ("Edge_Base_MobileNetV3", "mobilenet_v3", "none", "patchcore"),
        ("RI_SpecAD_v2_MobileNetV3", "mobilenet_v3", "v2_enphot", "patchcore"),
    ]

    orig_threads = torch.get_num_threads()
    lat_res = {}

    for name, arch, opt_mode, method in configs:
        bb_g = bb_gpu[arch]
        params_m = round(sum(p.numel() for p in bb_g.parameters()) / 1e6, 2)

        def fwd_feat(xb, bb_obj):
            f_sp = bb_obj(xb)
            if opt_mode == "v1_cartesian":
                return combine_spatial_optical(f_sp, extract_optical_freq_v1_cartesian(xb, (32, 32)), ALPHA_LEGACY)
            if opt_mode == "legacy_stlap":
                return combine_spatial_optical(f_sp, extract_optical_freq_v2_ri(xb, (32, 32)), ALPHA_LEGACY)
            if opt_mode == "v2_enphot":
                f_opt = extract_optical_minimal_enphot(xb, sigma_base=0.01, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32))
                return combine_spatial_optical(f_sp, f_opt, 0.30)
            return f_sp

        c_dim = fwd_feat(x_dummy.to(device), bb_g).shape[1]

        if method == "padim":
            d_use = min(100, c_dim)
            ch_idx_g = torch.arange(d_use, device=device)
            mu_g = torch.zeros((1024, 1, d_use), device=device)
            invc_g = torch.eye(d_use, device=device).unsqueeze(0).repeat(1024, 1, 1)
            bank_mb = round(1024 * (d_use + d_use * d_use) * 4 / 1048576.0, 4)

            def infer_gpu():
                xg = x_dummy.to(device)
                f = fwd_feat(xg, bb_g)[:, ch_idx_g].permute(2, 3, 0, 1).reshape(1024, 1, d_use)
                delta = f - mu_g
                md2 = torch.einsum("mbd,mde,mbe->mb", delta, invc_g, delta).clamp(min=0.0)
                up = F.interpolate(torch.sqrt(md2).t().view(1, 1, 32, 32), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_gpu).flatten().max()
        else:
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
        if method == "padim":
            ch_idx_c = torch.arange(d_use, device=cpu)
            mu_c = torch.zeros((1024, 1, d_use), device=cpu)
            invc_c = torch.eye(d_use, device=cpu).unsqueeze(0).repeat(1024, 1, 1)

            def infer_cpu():
                f = fwd_feat(x_dummy, bb_c)[:, ch_idx_c].permute(2, 3, 0, 1).reshape(1024, 1, d_use)
                delta = f - mu_c
                md2 = torch.einsum("mbd,mde,mbe->mb", delta, invc_c, delta).clamp(min=0.0)
                up = F.interpolate(torch.sqrt(md2).t().view(1, 1, 32, 32), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_cpu).flatten().max()
        else:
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

        del bb_c
        lat_res[name] = {
            "params_m": params_m,
            "feat_dim": int(c_dim),
            "bank_mb": bank_mb,
            "gpu_ms": round(gpu_ms, 2),
            "gpu_fps": round(1000.0 / gpu_ms, 1),
            **cpu_stats,
        }
        print(
            f"  {name:31s} | Params={params_m:5.2f}M | Dim={c_dim:4d} | Bank={bank_mb:6.3f}MB "
            f"| GPU={lat_res[name]['gpu_ms']:5.2f}ms | CPU-8T={lat_res[name]['cpu_8t_ms']:6.2f}ms ({lat_res[name]['cpu_8t_fps']:5.2f} FPS) "
            f"| CPU-1T={lat_res[name]['cpu_1t_ms']:6.2f}ms ({lat_res[name]['cpu_1t_fps']:5.2f} FPS)",
            flush=True,
        )

    torch.set_num_threads(orig_threads)
    del bb_gpu
    return lat_res


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_ROB_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Upgraded Phase 2: All-5 Optical Stress + Few-Shot + Idle Latency v2 on {device}", flush=True)

    backbones = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    # Part A: All-5 Stress Conditions across 18 categories
    rob_per_cat = {}
    for ds, cat in ALL_ITEMS:
        rob_per_cat[f"{ds}/{cat}"] = process_robustness_category(ds, cat, backbones, device)

    # Part B: 1/2/4-shot scaling on MVTec-15
    fs_per_cat = {}
    for cat in MVTEC_ALL:
        fs_per_cat[cat] = process_fewshot_category(cat, backbones["resnet18"], device)

    # Part D: Qualitative heatmaps v2
    qual_keys = export_qualitative_examples_v2(backbones, device)

    del backbones
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    groups = {
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "MVTec_All_15": [f"mvtec/{c}" for c in MVTEC_ALL],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
    }
    met_keys = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]

    robust_macro = {}
    for g_name, keys in groups.items():
        robust_macro[g_name] = {}
        for cond in CONDITIONS:
            robust_macro[g_name][cond] = {}
            for m_name in ROBUST_MODELS:
                robust_macro[g_name][cond][m_name] = {
                    met: round(float(np.mean([rob_per_cat[ck]["conditions"][cond][m_name][met] for ck in keys])), 2)
                    for met in met_keys
                }

    # Overall-18 Wilcoxon tests across all 5 optical stress conditions
    rob_pairs = [
        ("Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18"),
        ("Ablation_With_ST_Lap_ResNet18", "RI_SpecAD_v2_ResNet18"),
        ("Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18_RotAug"),
        ("Edge_Base_MobileNetV3", "RI_SpecAD_v2_MobileNetV3"),
    ]
    rob_wilcoxon_18 = {}
    all_keys = groups["Overall_18"]
    for cond in CONDITIONS:
        rob_wilcoxon_18[cond] = {}
        for base_m, prop_m in rob_pairs:
            rob_wilcoxon_18[cond][f"{prop_m}_vs_{base_m}"] = {
                met: safe_wilcoxon(
                    [rob_per_cat[ck]["conditions"][cond][prop_m][met] for ck in all_keys],
                    [rob_per_cat[ck]["conditions"][cond][base_m][met] for ck in all_keys],
                )
                for met in met_keys
            }

    # Summarize Few-Shot MVTec-15 & MVTec-Textures-5
    fs_models = ["Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18", "Edge_Base_ResNet18_RotAug", "RI_SpecAD_v2_ResNet18_RotAug"]
    fewshot_summary = {}
    for grp_lbl, cat_subset in [("MVTec_All_15", MVTEC_ALL), ("MVTec_Textures_5", MVTEC_TEXTURES)]:
        fewshot_summary[grp_lbl] = {}
        for k_val in K_LIST:
            kk = f"{k_val}-shot"
            fewshot_summary[grp_lbl][kk] = {}
            for fm in fs_models:
                # per-seed macro across cat_subset -> mean and SD across the 3 seeds
                seed_macros = []
                for s_idx in range(len(SEEDS)):
                    vals = [fs_per_cat[c]["fewshot"][kk][fm][s_idx] for c in cat_subset]
                    seed_macros.append(np.mean(vals, axis=0))
                arr = np.array(seed_macros, dtype=np.float64)
                fewshot_summary[grp_lbl][kk][fm] = {
                    f"{met}_mean": round(float(arr[:, i].mean()), 2) for i, met in enumerate(met_keys)
                }
                for i, met in enumerate(met_keys):
                    fewshot_summary[grp_lbl][kk][fm][f"{met}_sd"] = round(float(arr[:, i].std(ddof=1)), 2)

    # Part C: Strict Idle Latency across all 9 models
    idle_latency = measure_idle_latency_9models(device)

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "conditions": CONDITIONS,
        "robust_models": ROBUST_MODELS,
        "robustness_macro": robust_macro,
        "robustness_wilcoxon_18": rob_wilcoxon_18,
        "fewshot_summary": fewshot_summary,
        "idle_latency_benchmark": idle_latency,
        "qualitative_keys": qual_keys,
        "per_category_robustness": rob_per_cat,
        "per_category_fewshot": fs_per_cat,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = RESULTS_DIR / "robustness_fewshot_latency_v2.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (Peak VRAM={out['peak_vram_mb']} MB, elapsed={out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
