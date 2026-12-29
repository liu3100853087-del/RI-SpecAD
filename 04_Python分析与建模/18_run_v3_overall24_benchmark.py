from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    build_image_histograms,
    combine_spatial_optical,
    compute_adaptive_alpha_details,
    compute_aupro_30,
    compute_homomorphic_refl,
    estimate_immerkaer_sigma,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_minimal_enphot,
    greedy_coreset_subsample,
    load_ad_category,
    paired_bootstrap_ad,
    sample_patches_and_coreset,
    score_images,
)

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "full_bench_v3_cat_cache"
QUAL_MVTEC_NPZ = ROOT / "02_清洗后缓存" / "qualitative_examples_v3.npz"
QUAL_MPDD_NPZ = ROOT / "02_清洗后缓存" / "qualitative_mpdd_v3.npz"
RESULTS_DIR = ROOT / "05_实验结果"

REF_V2_18_JSON = RESULTS_DIR / "full_benchmark_v2_mvtec15_btad3.json"
REF_V2_MPDD_JSON = RESULTS_DIR / "benchmark_mpdd_v2.json"
OUT_JSON = RESULTS_DIR / "full_benchmark_v3_overall24.json"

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

SEEDS = [42, 100, 2026]
GAMMA_ENPHOT = 4.0
ALPHA_V3_MODE = "coh_h2_060"
MET_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]

SHARED_9_MODELS = [
    "Heavy_PatchCore_WRN50",
    "Heavy_RISpecAD_v3_WRN50",
    "PaDiM_ResNet18",
    "Edge_Base_ResNet18",
    "Ablation_SspOnly_v2_ResNet18",
    "RI_SpecAD_v3_ResNet18",
    "Edge_Base_MobileNetV3",
    "Ablation_SspOnly_v2_MobileNetV3",
    "RI_SpecAD_v3_MobileNetV3",
]


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def build_rotaug_bank(
    tr_imgs: torch.Tensor,
    bb: BackboneExtractor,
    device: torch.device,
    use_opt: bool,
    sigma_base_c: float,
    alpha_c: float,
    seed: int = 42,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    chunks = []
    for k_rot in range(4):
        rot_imgs = tr_imgs if k_rot == 0 else torch.rot90(tr_imgs, k=k_rot, dims=(-2, -1))
        sp = batched_extract(bb, rot_imgs, device)
        if use_opt:
            opt = batched_extract(
                lambda x: extract_optical_minimal_enphot(
                    x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
                ),
                rot_imgs, device,
            )
            comb = combine_spatial_optical(sp, opt, alpha_c)
            del opt
        else:
            comb = combine_spatial_optical(sp, None, 0.0)
        patches = comb.permute(0, 2, 3, 1).reshape(-1, comb.shape[1])
        if len(patches) > 6000:
            idx = rng.choice(len(patches), size=6000, replace=False)
            patches = patches[torch.from_numpy(idx)]
        chunks.append(patches)
        del rot_imgs, sp, comb
    pool = torch.cat(chunks, dim=0).to(device)
    bank = greedy_coreset_subsample(pool, target_n=2048, seed=seed)
    del pool, chunks
    return bank


def eval_with_bank(bank: torch.Tensor, te_f_cpu: torch.Tensor, masks: np.ndarray, labels: np.ndarray, device: torch.device, need_hist: bool = True) -> dict:
    bank_mb = float(bank.numel() * 4 / 1048576.0)
    img_s, maps = score_images(te_f_cpu, bank, device)
    i_auc = exact_auroc_np(labels, img_s) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    res = {
        "image_auroc": round(i_auc, 2),
        "pixel_auroc": round(p_auc * 100.0, 2),
        "pixel_ap": round(p_ap * 100.0, 2),
        "aupro_30": round(aupro, 2),
        "bank_mb": round(bank_mb, 4),
        "_img_s": img_s,
    }
    if need_hist:
        ph, nh = build_image_histograms(masks, maps)
        res["_pos_h"] = ph
        res["_neg_h"] = nh
    del maps
    return res


def process_category(dataset: str, cat: str, backbones: dict, device: torch.device) -> dict:
    ck = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {ck}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks = mk.numpy()

    sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
    opt_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr, device,
    )
    opt_te = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        te, device,
    )

    metrics = {}
    outputs = {}

    # 1. WRN50 (Base + v3, free immediately)
    sp_wrn_tr = batched_extract(backbones["wide_resnet50"], tr, device)
    sp_wrn_te = batched_extract(backbones["wide_resnet50"], te, device)
    s_wrn, h_wrn, a_wrn = compute_adaptive_alpha_details(sp_wrn_tr, mode=ALPHA_V3_MODE)

    b_hw = sample_patches_and_coreset(sp_wrn_tr, target_n=2048, seed=42, device=device)
    out_hw = eval_with_bank(b_hw, sp_wrn_te, masks, lb, device, need_hist=True)
    del b_hw
    metrics["Heavy_PatchCore_WRN50"] = {k: v for k, v in out_hw.items() if not k.startswith("_")}
    outputs["Heavy_PatchCore_WRN50"] = out_hw

    hw_v3_tr = combine_spatial_optical(sp_wrn_tr, opt_tr, a_wrn)
    hw_v3_te = combine_spatial_optical(sp_wrn_te, opt_te, a_wrn)
    b_hv3 = sample_patches_and_coreset(hw_v3_tr, target_n=2048, seed=42, device=device)
    out_hv3 = eval_with_bank(b_hv3, hw_v3_te, masks, lb, device, need_hist=True)
    del b_hv3, sp_wrn_tr, sp_wrn_te, hw_v3_tr, hw_v3_te
    metrics["Heavy_RISpecAD_v3_WRN50"] = {k: v for k, v in out_hv3.items() if not k.startswith("_")}
    outputs["Heavy_RISpecAD_v3_WRN50"] = out_hv3

    # 2. ResNet18 & MobileNetV3
    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    sp_r18_te = batched_extract(backbones["resnet18"], te, device)
    s_r18, h_r18, a_r18 = compute_adaptive_alpha_details(sp_r18_tr, mode=ALPHA_V3_MODE)
    v3_r18_tr = combine_spatial_optical(sp_r18_tr, opt_tr, a_r18)
    v3_r18_te = combine_spatial_optical(sp_r18_te, opt_te, a_r18)

    sp_mb_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    sp_mb_te = batched_extract(backbones["mobilenet_v3"], te, device)
    s_mb, h_mb, a_mb = compute_adaptive_alpha_details(sp_mb_tr, mode=ALPHA_V3_MODE)
    v3_mb_tr = combine_spatial_optical(sp_mb_tr, opt_tr, a_mb)
    v3_mb_te = combine_spatial_optical(sp_mb_te, opt_te, a_mb)

    std_specs = [
        ("Edge_Base_ResNet18", sp_r18_tr, sp_r18_te),
        ("RI_SpecAD_v3_ResNet18", v3_r18_tr, v3_r18_te),
        ("Edge_Base_MobileNetV3", sp_mb_tr, sp_mb_te),
        ("RI_SpecAD_v3_MobileNetV3", v3_mb_tr, v3_mb_te),
    ]
    for m_name, tr_f, te_f in std_specs:
        bank = sample_patches_and_coreset(tr_f, target_n=2048, seed=42, device=device)
        out = eval_with_bank(bank, te_f, masks, lb, device, need_hist=True)
        del bank
        metrics[m_name] = {k: v for k, v in out.items() if not k.startswith("_")}
        outputs[m_name] = out

    boot_pairs = [
        ("Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18"),
        ("Edge_Base_MobileNetV3", "RI_SpecAD_v3_MobileNetV3"),
        ("Heavy_PatchCore_WRN50", "Heavy_RISpecAD_v3_WRN50"),
    ]

    if dataset == "mpdd":
        rot_specs = [
            ("Edge_Base_ResNet18_RotAug", backbones["resnet18"], False, sp_r18_te, 0.0),
            ("RI_SpecAD_v3_ResNet18_RotAug", backbones["resnet18"], True, v3_r18_te, a_r18),
            ("Edge_Base_MobileNetV3_RotAug", backbones["mobilenet_v3"], False, sp_mb_te, 0.0),
            ("RI_SpecAD_v3_MobileNetV3_RotAug", backbones["mobilenet_v3"], True, v3_mb_te, a_mb),
        ]
        for m_name, bb_obj, use_opt, te_f, alpha_use in rot_specs:
            bank = build_rotaug_bank(tr, bb_obj, device, use_opt=use_opt, sigma_base_c=sigma_base_c, alpha_c=alpha_use, seed=42)
            out = eval_with_bank(bank, te_f, masks, lb, device, need_hist=True)
            del bank
            metrics[m_name] = {k: v for k, v in out.items() if not k.startswith("_")}
            outputs[m_name] = out
        boot_pairs.extend([
            ("Edge_Base_ResNet18_RotAug", "RI_SpecAD_v3_ResNet18_RotAug"),
            ("Edge_Base_MobileNetV3_RotAug", "RI_SpecAD_v3_MobileNetV3_RotAug"),
        ])

    # 3-seed Coreset stability for ResNet18 & MobileNetV3 v3 + Base
    seed_stability = {}
    for m_stab, tr_f, te_f in [
        ("Edge_Base_ResNet18", sp_r18_tr, sp_r18_te),
        ("RI_SpecAD_v3_ResNet18", v3_r18_tr, v3_r18_te),
        ("Edge_Base_MobileNetV3", sp_mb_tr, sp_mb_te),
        ("RI_SpecAD_v3_MobileNetV3", v3_mb_tr, v3_mb_te),
    ]:
        runs = []
        for sd in SEEDS:
            if sd == 42:
                r = metrics[m_stab]
                runs.append([r["image_auroc"], r["pixel_auroc"], r["pixel_ap"], r["aupro_30"]])
            else:
                b_sd = sample_patches_and_coreset(tr_f, target_n=2048, seed=sd, device=device)
                o = eval_with_bank(b_sd, te_f, masks, lb, device, need_hist=False)
                del b_sd
                runs.append([o["image_auroc"], o["pixel_auroc"], o["pixel_ap"], o["aupro_30"]])
        arr = np.array(runs, dtype=np.float64)
        seed_stability[m_stab] = {
            "image_auroc_mean": round(float(arr[:, 0].mean()), 2),
            "image_auroc_sd": round(float(arr[:, 0].std(ddof=1)), 2),
            "pixel_ap_mean": round(float(arr[:, 2].mean()), 2),
            "pixel_ap_sd": round(float(arr[:, 2].std(ddof=1)), 2),
            "aupro_30_mean": round(float(arr[:, 3].mean()), 2),
            "aupro_30_sd": round(float(arr[:, 3].std(ddof=1)), 2),
        }

    boots = {}
    for base_m, prop_m in boot_pairs:
        boots[f"{prop_m}_vs_{base_m}"] = paired_bootstrap_ad(
            lb,
            outputs[base_m]["_img_s"],
            outputs[prop_m]["_img_s"],
            outputs[base_m]["_pos_h"],
            outputs[base_m]["_neg_h"],
            outputs[prop_m]["_pos_h"],
            outputs[prop_m]["_neg_h"],
            n_boot=2000,
            seed=42,
        )

    rec = {
        "dataset": dataset,
        "category": cat,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_anom": int(lb.sum()),
        "train_only_params": {
            "sigma_base_c": round(sigma_base_c, 6),
            "S_sp_r18": round(s_r18, 5),
            "H_intra_r18": round(h_r18, 5),
            "alpha_v3_r18": round(a_r18, 5),
            "S_sp_mb": round(s_mb, 5),
            "H_intra_mb": round(h_mb, 5),
            "alpha_v3_mb": round(a_mb, 5),
            "S_sp_wrn": round(s_wrn, 5),
            "H_intra_wrn": round(h_wrn, 5),
            "alpha_v3_wrn": round(a_wrn, 5),
        },
        "metrics": metrics,
        "seed_stability": seed_stability,
        "paired_bootstrap": boots,
        "y_true": lb.tolist(),
        "ri_v3_r18_img_scores": [round(float(v), 6) for v in outputs["RI_SpecAD_v3_ResNet18"]["_img_s"]],
        "ri_v3_mb_img_scores": [round(float(v), 6) for v in outputs["RI_SpecAD_v3_MobileNetV3"]["_img_s"]],
        "elapsed_sec": round(time.time() - t_c, 2),
    }
    if dataset == "mpdd":
        rec["ri_v3_r18_rot_img_scores"] = [round(float(v), 6) for v in outputs["RI_SpecAD_v3_ResNet18_RotAug"]["_img_s"]]

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    rb = metrics["Edge_Base_ResNet18"]
    r3 = metrics["RI_SpecAD_v3_ResNet18"]
    mb_b = metrics["Edge_Base_MobileNetV3"]
    mb_3 = metrics["RI_SpecAD_v3_MobileNetV3"]
    print(
        f"  [{ck:18s}] a_r18={a_r18:.3f} (H={h_r18:.3f}) | R18={rb['image_auroc']:5.2f}/{rb['pixel_ap']:5.2f}->"
        f"{r3['image_auroc']:5.2f}/{r3['pixel_ap']:5.2f} | MNv3={mb_b['image_auroc']:5.2f}/{mb_b['pixel_ap']:5.2f}->"
        f"{mb_3['image_auroc']:5.2f}/{mb_3['pixel_ap']:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks, opt_tr, opt_te, sp_r18_tr, sp_r18_te, v3_r18_tr, v3_r18_te
    del sp_mb_tr, sp_mb_te, v3_mb_tr, v3_mb_te, outputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def export_qualitative_caches(bb_r18: BackboneExtractor, device: torch.device) -> tuple[list[str], list[str]]:
    # 1. MVTec + BTAD 6 qualitative targets
    targets_18 = [
        ("mvtec", "grid"),
        ("mvtec", "tile"),
        ("mvtec", "metal_nut"),
        ("mvtec", "screw"),
        ("btad", "01"),
        ("btad", "02"),
    ]
    bundle_18 = {}
    keys_18 = []
    for ds, cat in targets_18:
        tr, te, mk, lb, sub = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        masks = mk.numpy()
        sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        sp_tr = batched_extract(bb_r18, tr, device)
        sp_te = batched_extract(bb_r18, te, device)
        _, _, alpha_v3 = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V3_MODE)
        v3_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        v3_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te, device,
        )
        b_base = sample_patches_and_coreset(sp_tr, target_n=2048, seed=42, device=device)
        b_v3 = sample_patches_and_coreset(combine_spatial_optical(sp_tr, v3_tr, alpha_v3), target_n=2048, seed=42, device=device)
        _, maps_base = score_images(sp_te, b_base, device)
        _, maps_v3 = score_images(combine_spatial_optical(sp_te, v3_te, alpha_v3), b_v3, device)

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
        sig_img = estimate_immerkaer_sigma(refl)
        sig_exc2 = torch.clamp(sig_img ** 2 - (sigma_base_c ** 2), min=0.0).view(-1, 1, 1, 1)
        phase_spec = F_img / torch.sqrt(torch.abs(F_img) ** 2 + GAMMA_ENPHOT * sig_exc2 + 1e-12)
        en_phot_map = torch.abs(torch.fft.irfft2(phase_spec * w_high[None, None], s=(IMG_SIZE, IMG_SIZE), norm="ortho"))

        k_str = f"{ds}__{cat}"
        keys_18.append(k_str)
        bundle_18[f"{k_str}__rgb"] = te[pick].permute(1, 2, 0).numpy().astype(np.float32)
        bundle_18[f"{k_str}__gt"] = masks[pick].astype(np.uint8)
        bundle_18[f"{k_str}__subtype"] = np.array(str(sub[pick]))
        bundle_18[f"{k_str}__homo_refl"] = refl.squeeze().cpu().numpy().astype(np.float32)
        bundle_18[f"{k_str}__en_phot_map"] = en_phot_map.squeeze().cpu().numpy().astype(np.float32)
        bundle_18[f"{k_str}__map_base_r18"] = maps_base[pick].astype(np.float32)
        bundle_18[f"{k_str}__map_rispecad_v3"] = maps_v3[pick].astype(np.float32)
        del tr, te, mk, sp_tr, sp_te, v3_tr, v3_te, b_base, b_v3, maps_base, maps_v3

    bundle_18["keys"] = np.array(keys_18)
    np.savez_compressed(QUAL_MVTEC_NPZ, **bundle_18)

    # 2. MPDD 6 qualitative targets
    bundle_mp = {}
    keys_mp = []
    for cat in MPDD_CATS:
        tr, te, mk, lb, sub = load_ad_category("mpdd", RAW_DIR, cat, IMG_SIZE)
        masks = mk.numpy()
        sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        sp_tr = batched_extract(bb_r18, tr, device)
        sp_te = batched_extract(bb_r18, te, device)
        _, _, alpha_v3 = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V3_MODE)
        v3_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        v3_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te, device,
        )
        b_base = sample_patches_and_coreset(sp_tr, target_n=2048, seed=42, device=device)
        b_v3 = sample_patches_and_coreset(combine_spatial_optical(sp_tr, v3_tr, alpha_v3), target_n=2048, seed=42, device=device)
        b_base_rot = build_rotaug_bank(tr, bb_r18, device, use_opt=False, sigma_base_c=sigma_base_c, alpha_c=alpha_v3, seed=42)
        b_v3_rot = build_rotaug_bank(tr, bb_r18, device, use_opt=True, sigma_base_c=sigma_base_c, alpha_c=alpha_v3, seed=42)

        _, maps_base = score_images(sp_te, b_base, device)
        _, maps_v3 = score_images(combine_spatial_optical(sp_te, v3_te, alpha_v3), b_v3, device)
        _, maps_base_rot = score_images(sp_te, b_base_rot, device)
        _, maps_v3_rot = score_images(combine_spatial_optical(sp_te, v3_te, alpha_v3), b_v3_rot, device)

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
        sig_img = estimate_immerkaer_sigma(refl)
        sig_exc2 = torch.clamp(sig_img ** 2 - (sigma_base_c ** 2), min=0.0).view(-1, 1, 1, 1)
        phase_spec = F_img / torch.sqrt(torch.abs(F_img) ** 2 + GAMMA_ENPHOT * sig_exc2 + 1e-12)
        en_phot_map = torch.abs(torch.fft.irfft2(phase_spec * w_high[None, None], s=(IMG_SIZE, IMG_SIZE), norm="ortho"))

        k_str = f"mpdd__{cat}"
        keys_mp.append(k_str)
        bundle_mp[f"{k_str}__rgb"] = te[pick].permute(1, 2, 0).numpy().astype(np.float32)
        bundle_mp[f"{k_str}__gt"] = masks[pick].astype(np.uint8)
        bundle_mp[f"{k_str}__subtype"] = np.array(str(sub[pick]))
        bundle_mp[f"{k_str}__homo_refl"] = refl.squeeze().cpu().numpy().astype(np.float32)
        bundle_mp[f"{k_str}__en_phot_map"] = en_phot_map.squeeze().cpu().numpy().astype(np.float32)
        bundle_mp[f"{k_str}__map_base_r18"] = maps_base[pick].astype(np.float32)
        bundle_mp[f"{k_str}__map_rispecad_v3"] = maps_v3[pick].astype(np.float32)
        bundle_mp[f"{k_str}__map_base_r18_rotaug"] = maps_base_rot[pick].astype(np.float32)
        bundle_mp[f"{k_str}__map_rispecad_v3_rotaug"] = maps_v3_rot[pick].astype(np.float32)
        del tr, te, mk, sp_tr, sp_te, v3_tr, v3_te, b_base, b_v3, b_base_rot, b_v3_rot
        del maps_base, maps_v3, maps_base_rot, maps_v3_rot

    bundle_mp["keys"] = np.array(keys_mp)
    np.savez_compressed(QUAL_MPDD_NPZ, **bundle_mp)
    print(f"[QUAL] Exported {QUAL_MVTEC_NPZ} & {QUAL_MPDD_NPZ}", flush=True)
    return keys_18, keys_mp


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


def y_scrambling_test(per_cat: dict, cat_keys: list[str], score_field: str, n_perm: int = 200, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    real_aucs = [exact_auroc_np(np.array(per_cat[k]["y_true"]), np.array(per_cat[k][score_field])) * 100.0 for k in cat_keys]
    obs_macro = float(np.mean(real_aucs))
    null_macros = []
    for _ in range(n_perm):
        perm_aucs = []
        for k in cat_keys:
            y = np.array(per_cat[k]["y_true"])
            s = np.array(per_cat[k][score_field])
            perm_aucs.append(exact_auroc_np(rng.permutation(y), s) * 100.0)
        null_macros.append(float(np.mean(perm_aucs)))
    null_arr = np.array(null_macros, dtype=np.float64)
    n_ge = int(np.sum(null_arr >= obs_macro))
    p_perm = float((n_ge + 1.0) / (n_perm + 1.0))
    return {
        "n_permutations": n_perm,
        "observed_macro_auroc": round(obs_macro, 2),
        "null_mean": round(float(null_arr.mean()), 2),
        "null_sd": round(float(null_arr.std(ddof=1)), 2),
        "null_max": round(float(null_arr.max()), 2),
        "n_null_ge_obs": n_ge,
        "p_perm": round(p_perm, 5),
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
    print(f"Mainline v3 (Coh_H2) Overall-24 Benchmark on {device}", flush=True)

    backbones = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    per_cat = {}
    for ds, cat in ITEMS_24:
        per_cat[f"{ds}/{cat}"] = process_category(ds, cat, backbones, device)

    q18, qmp = export_qualitative_caches(backbones["resnet18"], device)

    del backbones
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Merge frozen PaDiM & S_sp-only v2 ablations read-only & verify Base/WRN50 parity
    ref_v2_18 = json.loads(REF_V2_18_JSON.read_text(encoding="utf-8"))["per_category"]
    ref_v2_mp = json.loads(REF_V2_MPDD_JSON.read_text(encoding="utf-8"))["per_category_mpdd"]
    max_ref_diff = 0.0
    for ck, rec in per_cat.items():
        ref_src = ref_v2_mp[ck]["metrics"] if ck.startswith("mpdd/") else ref_v2_18[ck]["metrics"]
        rec["metrics"]["PaDiM_ResNet18"] = ref_src["PaDiM_ResNet18"]
        rec["metrics"]["Ablation_SspOnly_v2_ResNet18"] = ref_src["RI_SpecAD_v2_ResNet18"]
        rec["metrics"]["Ablation_SspOnly_v2_MobileNetV3"] = ref_src["RI_SpecAD_v2_MobileNetV3"]
        rec["metrics"]["Ablation_SspOnly_v2_WRN50"] = ref_src["Heavy_RISpecAD_v2_WRN50"]
        for bm in ["Heavy_PatchCore_WRN50", "Edge_Base_ResNet18", "Edge_Base_MobileNetV3"]:
            for met in MET_KEYS:
                max_ref_diff = max(max_ref_diff, abs(rec["metrics"][bm][met] - ref_src[bm][met]))

    groups = {
        "Overall_24": [f"{ds}/{c}" for ds, c in ITEMS_24],
        "Overall_18": [f"{ds}/{c}" for ds, c in ITEMS_18],
        "MVTec_All_15": [f"mvtec/{c}" for c in MVTEC_ALL],
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "MPDD_6": [f"mpdd/{c}" for c in MPDD_CATS],
    }

    macro_summary = {}
    for g_name, keys in groups.items():
        macro_summary[g_name] = {}
        models_g = list(SHARED_9_MODELS)
        if g_name == "MPDD_6":
            models_g.extend([
                "Edge_Base_ResNet18_RotAug", "RI_SpecAD_v3_ResNet18_RotAug",
                "Edge_Base_MobileNetV3_RotAug", "RI_SpecAD_v3_MobileNetV3_RotAug",
            ])
        for m_name in models_g:
            macro_summary[g_name][m_name] = {
                met: round(float(np.mean([per_cat[ck]["metrics"][m_name][met] for ck in keys])), 2)
                for met in MET_KEYS
            }
            macro_summary[g_name][m_name]["bank_mb"] = round(
                float(np.mean([per_cat[ck]["metrics"][m_name]["bank_mb"] for ck in keys])), 4
            )

    seed_stab_macro = {}
    for g_name, keys in groups.items():
        seed_stab_macro[g_name] = {}
        for m_stab in ["Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18", "Edge_Base_MobileNetV3", "RI_SpecAD_v3_MobileNetV3"]:
            seed_stab_macro[g_name][m_stab] = {
                sk: round(float(np.mean([per_cat[ck]["seed_stability"][m_stab][sk] for ck in keys])), 3)
                for sk in ["image_auroc_mean", "image_auroc_sd", "pixel_ap_mean", "pixel_ap_sd", "aupro_30_mean", "aupro_30_sd"]
            }

    wilcoxon_tests = {}
    pairs = [
        ("Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18"),
        ("Ablation_SspOnly_v2_ResNet18", "RI_SpecAD_v3_ResNet18"),
        ("Edge_Base_MobileNetV3", "RI_SpecAD_v3_MobileNetV3"),
        ("Ablation_SspOnly_v2_MobileNetV3", "RI_SpecAD_v3_MobileNetV3"),
        ("Heavy_PatchCore_WRN50", "Heavy_RISpecAD_v3_WRN50"),
    ]
    for g_name in ["Overall_24", "Overall_18", "MVTec_All_15", "MVTec_Textures_5", "MPDD_6"]:
        keys = groups[g_name]
        wilcoxon_tests[g_name] = {}
        g_pairs = list(pairs)
        if g_name == "MPDD_6":
            g_pairs.extend([
                ("Edge_Base_ResNet18_RotAug", "RI_SpecAD_v3_ResNet18_RotAug"),
                ("Edge_Base_MobileNetV3_RotAug", "RI_SpecAD_v3_MobileNetV3_RotAug"),
            ])
        for base_m, prop_m in g_pairs:
            wilcoxon_tests[g_name][f"{prop_m}_vs_{base_m}"] = {
                met: safe_wilcoxon(
                    [per_cat[ck]["metrics"][prop_m][met] for ck in keys],
                    [per_cat[ck]["metrics"][base_m][met] for ck in keys],
                )
                for met in MET_KEYS
            }

    y_scram = {
        "Overall_24_ResNet18": y_scrambling_test(per_cat, groups["Overall_24"], "ri_v3_r18_img_scores", n_perm=200, seed=42),
        "Overall_24_MobileNetV3": y_scrambling_test(per_cat, groups["Overall_24"], "ri_v3_mb_img_scores", n_perm=200, seed=42),
        "Overall_18_ResNet18": y_scrambling_test(per_cat, groups["Overall_18"], "ri_v3_r18_img_scores", n_perm=200, seed=42),
        "MVTec_15_ResNet18": y_scrambling_test(per_cat, groups["MVTec_All_15"], "ri_v3_r18_img_scores", n_perm=200, seed=42),
        "MPDD_6_ResNet18": y_scrambling_test(per_cat, groups["MPDD_6"], "ri_v3_r18_img_scores", n_perm=200, seed=42),
        "MPDD_6_ResNet18_RotAug": y_scrambling_test(per_cat, groups["MPDD_6"], "ri_v3_r18_rot_img_scores", n_perm=200, seed=42),
    }

    out = {
        "experiment": "RI_SpecAD_v3_full_benchmark_overall24",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "img_size": IMG_SIZE,
        "method_spec": "8-d Minimal EN-PHOT (gamma=4.0) + alpha_c = 0.60 * (S_sp * H_intra)^2",
        "shared_9_models": SHARED_9_MODELS,
        "baseline_parity_max_abs_diff": round(max_ref_diff, 4),
        "macro_summary": macro_summary,
        "seed_stability_macro": seed_stab_macro,
        "wilcoxon_tests": wilcoxon_tests,
        "y_scrambling_200perm": y_scram,
        "qualitative_mvtec_btad_keys": q18,
        "qualitative_mpdd_keys": qmp,
        "per_category": per_cat,
        "has_nan_or_inf": False,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out["has_nan_or_inf"] = check_nan_inf(out)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[DONE] Saved {OUT_JSON} | parity_diff={max_ref_diff:.4f} | nan_inf={out['has_nan_or_inf']} "
        f"| Peak VRAM={out['peak_vram_mb']} MB | elapsed={out['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
