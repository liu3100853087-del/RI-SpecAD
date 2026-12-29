from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    apply_p1_guided_purify,
    build_image_histograms,
    combine_spatial_optical,
    compute_adaptive_alpha_details,
    compute_aupro_30,
    compute_homomorphic_refl,
    estimate_immerkaer_sigma,
    estimate_train_noise_baseline,
    estimate_train_pixel_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_minimal_enphot,
    greedy_coreset_subsample,
    load_ad_category,
    paired_bootstrap_ad,
    sample_patches_and_coreset,
    score_images_v4,
)

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "full_bench_v4_cat_cache"
QUAL_MVTEC_NPZ = ROOT / "02_清洗后缓存" / "qualitative_examples_v4.npz"
QUAL_MPDD_NPZ = ROOT / "02_清洗后缓存" / "qualitative_mpdd_v4.npz"
RESULTS_DIR = ROOT / "05_实验结果"

REF_V3_JSON = RESULTS_DIR / "full_benchmark_v3_overall24.json"
OUT_JSON = RESULTS_DIR / "full_benchmark_v4_overall24.json"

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
ALPHA_V4_MODE = "theory_t1"
MET_KEYS = ["image_auroc", "image_auroc_cal", "pixel_auroc", "pixel_ap", "aupro_30"]
MET_STD_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return not np.isfinite(obj)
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


@torch.no_grad()
def build_rotaug_bank(
    tr_imgs: torch.Tensor,
    bb: BackboneExtractor,
    device: torch.device,
    sigma_base_c: float,
    alpha_c: float,
    seed: int = 42,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    chunks = []
    for k_rot in range(4):
        rot_imgs = tr_imgs if k_rot == 0 else torch.rot90(tr_imgs, k=k_rot, dims=(-2, -1))
        sp = batched_extract(bb, rot_imgs, device)
        opt = batched_extract(
            lambda x: extract_optical_minimal_enphot(
                x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
            ),
            rot_imgs,
            device,
        )
        comb = combine_spatial_optical(sp, opt, alpha_c)
        patches = comb.permute(0, 2, 3, 1).reshape(-1, comb.shape[1])
        if len(patches) > 6000:
            idx = rng.choice(len(patches), size=6000, replace=False)
            patches = patches[torch.from_numpy(idx)]
        chunks.append(patches)
        del rot_imgs, sp, opt, comb
    pool = torch.cat(chunks, dim=0).to(device)
    bank = greedy_coreset_subsample(pool, target_n=2048, seed=seed)
    del pool, chunks
    return bank


def eval_with_bank_v4(
    bank: torch.Tensor,
    te_f_cpu: torch.Tensor,
    masks: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    need_hist: bool = True,
) -> dict:
    bank_mb = float(bank.numel() * 4 / 1048576.0)
    img_sm, img_cal, maps, _ = score_images_v4(te_f_cpu, bank, device)
    i_sm = exact_auroc_np(labels, img_sm) * 100.0
    i_cal = exact_auroc_np(labels, img_cal) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    res = {
        "image_auroc": round(i_sm, 2),
        "image_auroc_cal": round(i_cal, 2),
        "pixel_auroc": round(p_auc * 100.0, 2),
        "pixel_ap": round(p_ap * 100.0, 2),
        "aupro_30": round(aupro, 2),
        "bank_mb": round(bank_mb, 4),
        "_img_sm": img_sm,
        "_img_cal": img_cal,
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
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if not check_nan_inf(cached):
                print(f"  [CACHE HIT] {ck}", flush=True)
                return cached
        except Exception:
            pass

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks = mk.numpy()

    sigma_base_pix = estimate_train_pixel_noise_baseline(tr, device, q=0.95, batch_size=16)
    sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)

    te_pur_chunks, trig_sum = [], 0.0
    for i in range(0, len(te), 16):
        chunk = te[i:i + 16].to(device)
        p_chunk, tr_rate = apply_p1_guided_purify(chunk, sigma_base_pix=sigma_base_pix, gate_mult=1.25)
        te_pur_chunks.append(p_chunk.cpu())
        trig_sum += tr_rate * len(chunk)
    te_pur = torch.cat(te_pur_chunks, dim=0)
    p1_trig_pct = round(100.0 * trig_sum / max(1, len(te)), 2)
    del te_pur_chunks

    opt_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr, device,
    )
    opt_te = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        te_pur, device,
    )

    metrics = {}
    outputs = {}

    # 1. WRN50 Heavy_RISpecAD_v4
    sp_wrn_tr = batched_extract(backbones["wide_resnet50"], tr, device)
    sp_wrn_te = batched_extract(backbones["wide_resnet50"], te_pur, device)
    s_wrn, h_wrn, a_wrn = compute_adaptive_alpha_details(sp_wrn_tr, mode=ALPHA_V4_MODE)
    hw_v4_tr = combine_spatial_optical(sp_wrn_tr, opt_tr, a_wrn)
    del sp_wrn_tr
    b_hv4 = sample_patches_and_coreset(hw_v4_tr, target_n=2048, seed=42, device=device)
    del hw_v4_tr
    hw_v4_te = combine_spatial_optical(sp_wrn_te, opt_te, a_wrn)
    out_hv4 = eval_with_bank_v4(b_hv4, hw_v4_te, masks, lb, device, need_hist=True)
    del b_hv4, sp_wrn_te, hw_v4_te
    metrics["Heavy_RISpecAD_v4_WRN50"] = {k: v for k, v in out_hv4.items() if not k.startswith("_")}
    outputs["Heavy_RISpecAD_v4_WRN50"] = out_hv4

    # 2. ResNet18 Edge_Base (parity) & RI_SpecAD_v4_ResNet18
    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    sp_r18_te = batched_extract(backbones["resnet18"], te, device)
    sp_r18_te_pur = sp_r18_te if p1_trig_pct == 0.0 else batched_extract(backbones["resnet18"], te_pur, device)
    s_r18, h_r18, a_r18 = compute_adaptive_alpha_details(sp_r18_tr, mode=ALPHA_V4_MODE)
    v4_r18_tr = combine_spatial_optical(sp_r18_tr, opt_tr, a_r18)
    v4_r18_te = combine_spatial_optical(sp_r18_te_pur, opt_te, a_r18)

    b_eb_r18 = sample_patches_and_coreset(sp_r18_tr, target_n=2048, seed=42, device=device)
    out_eb_r18 = eval_with_bank_v4(b_eb_r18, sp_r18_te, masks, lb, device, need_hist=True)
    del b_eb_r18
    metrics["Edge_Base_ResNet18"] = {k: v for k, v in out_eb_r18.items() if not k.startswith("_")}
    outputs["Edge_Base_ResNet18"] = out_eb_r18

    b_v4_r18 = sample_patches_and_coreset(v4_r18_tr, target_n=2048, seed=42, device=device)
    out_v4_r18 = eval_with_bank_v4(b_v4_r18, v4_r18_te, masks, lb, device, need_hist=True)
    del b_v4_r18
    metrics["RI_SpecAD_v4_ResNet18"] = {k: v for k, v in out_v4_r18.items() if not k.startswith("_")}
    outputs["RI_SpecAD_v4_ResNet18"] = out_v4_r18

    # 3. MobileNetV3 RI_SpecAD_v4_MobileNetV3
    sp_mb_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    sp_mb_te_pur = batched_extract(backbones["mobilenet_v3"], te_pur, device)
    s_mb, h_mb, a_mb = compute_adaptive_alpha_details(sp_mb_tr, mode=ALPHA_V4_MODE)
    v4_mb_tr = combine_spatial_optical(sp_mb_tr, opt_tr, a_mb)
    v4_mb_te = combine_spatial_optical(sp_mb_te_pur, opt_te, a_mb)

    b_v4_mb = sample_patches_and_coreset(v4_mb_tr, target_n=2048, seed=42, device=device)
    out_v4_mb = eval_with_bank_v4(b_v4_mb, v4_mb_te, masks, lb, device, need_hist=True)
    del b_v4_mb
    metrics["RI_SpecAD_v4_MobileNetV3"] = {k: v for k, v in out_v4_mb.items() if not k.startswith("_")}
    outputs["RI_SpecAD_v4_MobileNetV3"] = out_v4_mb

    if dataset == "mpdd":
        for m_name, bb_obj, te_f, alpha_use in [
            ("RI_SpecAD_v4_ResNet18_RotAug", backbones["resnet18"], v4_r18_te, a_r18),
            ("RI_SpecAD_v4_MobileNetV3_RotAug", backbones["mobilenet_v3"], v4_mb_te, a_mb),
        ]:
            bk_rot = build_rotaug_bank(tr, bb_obj, device, sigma_base_c=sigma_base_c, alpha_c=alpha_use, seed=42)
            out_r = eval_with_bank_v4(bk_rot, te_f, masks, lb, device, need_hist=True)
            del bk_rot
            metrics[m_name] = {k: v for k, v in out_r.items() if not k.startswith("_")}
            outputs[m_name] = out_r

    # 3-Seed Stability on RI_SpecAD_v4_ResNet18 and RI_SpecAD_v4_MobileNetV3
    seed_stability = {}
    per_seed_raw = {}
    for m_stab, tr_f, te_f in [
        ("RI_SpecAD_v4_ResNet18", v4_r18_tr, v4_r18_te),
        ("RI_SpecAD_v4_MobileNetV3", v4_mb_tr, v4_mb_te),
    ]:
        runs = []
        per_seed_raw[m_stab] = {}
        for sd in SEEDS:
            if sd == 42:
                r = metrics[m_stab]
                per_seed_raw[m_stab][str(sd)] = r
                runs.append([r["image_auroc"], r["image_auroc_cal"], r["pixel_ap"], r["aupro_30"]])
            else:
                b_sd = sample_patches_and_coreset(tr_f, target_n=2048, seed=sd, device=device)
                o = eval_with_bank_v4(b_sd, te_f, masks, lb, device, need_hist=False)
                del b_sd
                clean_o = {k: v for k, v in o.items() if not k.startswith("_")}
                per_seed_raw[m_stab][str(sd)] = clean_o
                runs.append([o["image_auroc"], o["image_auroc_cal"], o["pixel_ap"], o["aupro_30"]])
        arr = np.array(runs, dtype=np.float64)
        seed_stability[m_stab] = {
            "image_auroc_mean": round(float(arr[:, 0].mean()), 2),
            "image_auroc_sd": round(float(arr[:, 0].std(ddof=1)), 2),
            "image_auroc_cal_mean": round(float(arr[:, 1].mean()), 2),
            "image_auroc_cal_sd": round(float(arr[:, 1].std(ddof=1)), 2),
            "pixel_ap_mean": round(float(arr[:, 2].mean()), 2),
            "pixel_ap_sd": round(float(arr[:, 2].std(ddof=1)), 2),
            "aupro_30_mean": round(float(arr[:, 3].mean()), 2),
            "aupro_30_sd": round(float(arr[:, 3].std(ddof=1)), 2),
        }

    boots = {
        "RI_SpecAD_v4_ResNet18_vs_Edge_Base_ResNet18": paired_bootstrap_ad(
            lb,
            outputs["Edge_Base_ResNet18"]["_img_sm"],
            outputs["RI_SpecAD_v4_ResNet18"]["_img_sm"],
            outputs["Edge_Base_ResNet18"]["_pos_h"],
            outputs["Edge_Base_ResNet18"]["_neg_h"],
            outputs["RI_SpecAD_v4_ResNet18"]["_pos_h"],
            outputs["RI_SpecAD_v4_ResNet18"]["_neg_h"],
            n_boot=2000,
            seed=42,
        )
    }

    rec = {
        "dataset": dataset,
        "category": cat,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_anom": int(lb.sum()),
        "train_only_params": {
            "sigma_base_pix": round(sigma_base_pix, 6),
            "sigma_base_c": round(sigma_base_c, 6),
            "p1_trig_clean_pct": p1_trig_pct,
            "S_sp_r18": round(s_r18, 5),
            "H_intra_r18": round(h_r18, 5),
            "alpha_t1_r18": round(a_r18, 5),
            "S_sp_mb": round(s_mb, 5),
            "H_intra_mb": round(h_mb, 5),
            "alpha_t1_mb": round(a_mb, 5),
            "S_sp_wrn": round(s_wrn, 5),
            "H_intra_wrn": round(h_wrn, 5),
            "alpha_t1_wrn": round(a_wrn, 5),
        },
        "metrics": metrics,
        "seed_stability": seed_stability,
        "per_seed_raw": per_seed_raw,
        "paired_bootstrap": boots,
        "y_true": lb.tolist(),
        "ri_v4_r18_img_scores_sm": [round(float(v), 6) for v in outputs["RI_SpecAD_v4_ResNet18"]["_img_sm"]],
        "ri_v4_r18_img_scores_cal": [round(float(v), 6) for v in outputs["RI_SpecAD_v4_ResNet18"]["_img_cal"]],
        "ri_v4_mb_img_scores_sm": [round(float(v), 6) for v in outputs["RI_SpecAD_v4_MobileNetV3"]["_img_sm"]],
        "ri_v4_wrn_img_scores_sm": [round(float(v), 6) for v in outputs["Heavy_RISpecAD_v4_WRN50"]["_img_sm"]],
        "elapsed_sec": round(time.time() - t_c, 2),
    }
    if dataset == "mpdd":
        rec["ri_v4_r18_rot_img_scores_sm"] = [round(float(v), 6) for v in outputs["RI_SpecAD_v4_ResNet18_RotAug"]["_img_sm"]]

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    os.replace(tmp, cache_file)

    rb = metrics["Edge_Base_ResNet18"]
    r4 = metrics["RI_SpecAD_v4_ResNet18"]
    m4 = metrics["RI_SpecAD_v4_MobileNetV3"]
    print(
        f"  [{ck:18s}] a_t1={a_r18:.3f} p1={p1_trig_pct:.1f}% | R18={rb['image_auroc']:5.2f}->{r4['image_auroc']:5.2f}(cal={r4['image_auroc_cal']:5.2f}) "
        f"| MNv3={m4['image_auroc']:5.2f}/AP={m4['pixel_ap']:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, te_pur, mk, masks, opt_tr, opt_te, sp_r18_tr, sp_r18_te, sp_r18_te_pur, v4_r18_tr, v4_r18_te
    del sp_mb_tr, sp_mb_te_pur, v4_mb_tr, v4_mb_te, outputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def export_qualitative_caches_v4(bb_r18: BackboneExtractor, device: torch.device) -> tuple[list[str], list[str]]:
    targets_18 = [("mvtec", "grid"), ("mvtec", "tile"), ("mvtec", "metal_nut"), ("mvtec", "screw"), ("btad", "01"), ("btad", "02")]
    bundle_18, keys_18 = {}, []
    for ds, cat in targets_18:
        tr, te, mk, lb, sub = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        masks = mk.numpy()
        sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        sp_tr = batched_extract(bb_r18, tr, device)
        sp_te = batched_extract(bb_r18, te, device)
        _, _, alpha_v4 = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V4_MODE)
        v4_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        v4_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te, device,
        )
        b_base = sample_patches_and_coreset(sp_tr, target_n=2048, seed=42, device=device)
        b_v4 = sample_patches_and_coreset(combine_spatial_optical(sp_tr, v4_tr, alpha_v4), target_n=2048, seed=42, device=device)
        _, _, maps_base, _ = score_images_v4(sp_te, b_base, device)
        _, _, maps_v4, _ = score_images_v4(combine_spatial_optical(sp_te, v4_te, alpha_v4), b_v4, device)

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
        bundle_18[f"{k_str}__map_rispecad_v4"] = maps_v4[pick].astype(np.float32)
        del tr, te, mk, sp_tr, sp_te, v4_tr, v4_te, b_base, b_v4, maps_base, maps_v4

    bundle_18["keys"] = np.array(keys_18)
    np.savez_compressed(QUAL_MVTEC_NPZ, **bundle_18)

    bundle_mp, keys_mp = {}, []
    for cat in MPDD_CATS:
        tr, te, mk, lb, sub = load_ad_category("mpdd", RAW_DIR, cat, IMG_SIZE)
        masks = mk.numpy()
        sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        sp_tr = batched_extract(bb_r18, tr, device)
        sp_te = batched_extract(bb_r18, te, device)
        _, _, alpha_v4 = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V4_MODE)
        v4_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        v4_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te, device,
        )
        b_base = sample_patches_and_coreset(sp_tr, target_n=2048, seed=42, device=device)
        b_v4 = sample_patches_and_coreset(combine_spatial_optical(sp_tr, v4_tr, alpha_v4), target_n=2048, seed=42, device=device)
        b_v4_rot = build_rotaug_bank(tr, bb_r18, device, sigma_base_c=sigma_base_c, alpha_c=alpha_v4, seed=42)
        _, _, maps_base, _ = score_images_v4(sp_te, b_base, device)
        _, _, maps_v4, _ = score_images_v4(combine_spatial_optical(sp_te, v4_te, alpha_v4), b_v4, device)
        _, _, maps_v4_rot, _ = score_images_v4(combine_spatial_optical(sp_te, v4_te, alpha_v4), b_v4_rot, device)

        anom_idx = np.where(lb == 1)[0]
        areas = np.array([masks[i].sum() for i in anom_idx])
        pick = int(anom_idx[int(np.argsort(areas)[int(0.65 * len(areas))])])

        k_str = f"mpdd__{cat}"
        keys_mp.append(k_str)
        bundle_mp[f"{k_str}__rgb"] = te[pick].permute(1, 2, 0).numpy().astype(np.float32)
        bundle_mp[f"{k_str}__gt"] = masks[pick].astype(np.uint8)
        bundle_mp[f"{k_str}__subtype"] = np.array(str(sub[pick]))
        bundle_mp[f"{k_str}__map_base_r18"] = maps_base[pick].astype(np.float32)
        bundle_mp[f"{k_str}__map_rispecad_v4"] = maps_v4[pick].astype(np.float32)
        bundle_mp[f"{k_str}__map_rispecad_v4_rotaug"] = maps_v4_rot[pick].astype(np.float32)
        del tr, te, mk, sp_tr, sp_te, v4_tr, v4_te, b_base, b_v4, b_v4_rot, maps_base, maps_v4, maps_v4_rot

    bundle_mp["keys"] = np.array(keys_mp)
    np.savez_compressed(QUAL_MPDD_NPZ, **bundle_mp)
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
            _, p = wilcoxon(vals_b, vals_a, zero_method="zsplit", alternative="two-sided")
            p = float(p)
        except Exception:
            _, p = wilcoxon(vals_b, vals_a)
            p = float(p)
    return {"mean_diff": round(float(diff.mean()), 3), "p_value": round(p, 5), "wins": wins, "ties": ties, "losses": losses}


def y_scrambling_test(per_cat: dict, cat_keys: list[str], score_field: str, n_perm: int = 200, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    real_aucs = [exact_auroc_np(np.array(per_cat[k]["y_true"]), np.array(per_cat[k][score_field])) * 100.0 for k in cat_keys]
    obs_macro = float(np.mean(real_aucs))
    null_macros = []
    for _ in range(n_perm):
        perm_aucs = [exact_auroc_np(rng.permutation(np.array(per_cat[k]["y_true"])), np.array(per_cat[k][score_field])) * 100.0 for k in cat_keys]
        null_macros.append(float(np.mean(perm_aucs)))
    null_arr = np.array(null_macros, dtype=np.float64)
    n_ge = int(np.sum(null_arr >= obs_macro))
    return {
        "n_permutations": n_perm,
        "observed_macro_auroc": round(obs_macro, 2),
        "null_mean": round(float(null_arr.mean()), 2),
        "null_sd": round(float(null_arr.std(ddof=1)), 2),
        "null_max": round(float(null_arr.max()), 2),
        "n_null_ge_obs": n_ge,
        "p_perm": round(float((n_ge + 1.0) / (n_perm + 1.0)), 5),
    }


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Mainline v4 (Theory_T1 + P1_Guided + Mech C) Overall-24 Benchmark on {device}", flush=True)

    backbones = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    per_cat = {}
    for ds, cat in ITEMS_24:
        per_cat[f"{ds}/{cat}"] = process_category(ds, cat, backbones, device)

    q18, qmp = export_qualitative_caches_v4(backbones["resnet18"], device)
    del backbones
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Merge read-only v3/v2/PatchCore/PaDiM reference baselines & verify Edge_Base_ResNet18 0.00 parity
    ref_v3_cats = json.loads(REF_V3_JSON.read_text(encoding="utf-8"))["per_category"]
    max_eb_parity_diff = 0.0
    v3_copy_models = [
        "Heavy_PatchCore_WRN50",
        "PaDiM_ResNet18",
        "Edge_Base_MobileNetV3",
        "Ablation_SspOnly_v2_ResNet18",
        "Ablation_SspOnly_v2_MobileNetV3",
        "RI_SpecAD_v3_ResNet18",
        "RI_SpecAD_v3_MobileNetV3",
        "Heavy_RISpecAD_v3_WRN50",
    ]
    for ck, rec in per_cat.items():
        ref_m = ref_v3_cats[ck]["metrics"]
        for met in MET_STD_KEYS:
            max_eb_parity_diff = max(max_eb_parity_diff, abs(rec["metrics"]["Edge_Base_ResNet18"][met] - ref_m["Edge_Base_ResNet18"][met]))
        for m_name in v3_copy_models:
            rec["metrics"][m_name] = ref_m[m_name]

    groups = {
        "Overall_24": [f"{ds}/{c}" for ds, c in ITEMS_24],
        "Overall_18": [f"{ds}/{c}" for ds, c in ITEMS_18],
        "MVTec_All_15": [f"mvtec/{c}" for c in MVTEC_ALL],
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "MPDD_6": [f"mpdd/{c}" for c in MPDD_CATS],
    }

    models_v4_12 = [
        "Heavy_PatchCore_WRN50",
        "Heavy_RISpecAD_v3_WRN50",
        "Heavy_RISpecAD_v4_WRN50",
        "PaDiM_ResNet18",
        "Edge_Base_ResNet18",
        "Ablation_SspOnly_v2_ResNet18",
        "RI_SpecAD_v3_ResNet18",
        "RI_SpecAD_v4_ResNet18",
        "Edge_Base_MobileNetV3",
        "Ablation_SspOnly_v2_MobileNetV3",
        "RI_SpecAD_v3_MobileNetV3",
        "RI_SpecAD_v4_MobileNetV3",
    ]
    macro_summary = {}
    for g_name, keys in groups.items():
        macro_summary[g_name] = {}
        g_models = list(models_v4_12)
        if g_name == "MPDD_6":
            g_models.extend(["RI_SpecAD_v4_ResNet18_RotAug", "RI_SpecAD_v4_MobileNetV3_RotAug"])
        for m_name in g_models:
            k_list = MET_KEYS if ("_v4_" in m_name or m_name == "Edge_Base_ResNet18") else MET_STD_KEYS
            macro_summary[g_name][m_name] = {
                met: round(float(np.mean([per_cat[ck]["metrics"][m_name][met] for ck in keys])), 2) for met in k_list
            }
            macro_summary[g_name][m_name]["bank_mb"] = round(
                float(np.mean([per_cat[ck]["metrics"][m_name]["bank_mb"] for ck in keys])), 4
            )

    seed_stab_macro = {}
    per_seed_macro_detail = {}
    for g_name, keys in groups.items():
        seed_stab_macro[g_name] = {}
        per_seed_macro_detail[g_name] = {}
        for m_stab in ["RI_SpecAD_v4_ResNet18", "RI_SpecAD_v4_MobileNetV3"]:
            seed_stab_macro[g_name][m_stab] = {
                sk: round(float(np.mean([per_cat[ck]["seed_stability"][m_stab][sk] for ck in keys])), 3)
                for sk in [
                    "image_auroc_mean", "image_auroc_sd",
                    "image_auroc_cal_mean", "image_auroc_cal_sd",
                    "pixel_ap_mean", "pixel_ap_sd",
                    "aupro_30_mean", "aupro_30_sd",
                ]
            }
            per_seed_macro_detail[g_name][m_stab] = {
                str(sd): {
                    met: round(float(np.mean([per_cat[ck]["per_seed_raw"][m_stab][str(sd)][met] for ck in keys])), 2)
                    for met in MET_KEYS
                }
                for sd in SEEDS
            }

    wilcoxon_tests = {}
    pairs = [
        ("Edge_Base_ResNet18", "RI_SpecAD_v4_ResNet18"),
        ("RI_SpecAD_v3_ResNet18", "RI_SpecAD_v4_ResNet18"),
        ("Edge_Base_MobileNetV3", "RI_SpecAD_v4_MobileNetV3"),
        ("RI_SpecAD_v3_MobileNetV3", "RI_SpecAD_v4_MobileNetV3"),
        ("Heavy_PatchCore_WRN50", "Heavy_RISpecAD_v4_WRN50"),
        ("Heavy_RISpecAD_v3_WRN50", "Heavy_RISpecAD_v4_WRN50"),
    ]
    for g_name in ["Overall_24", "Overall_18", "MVTec_All_15", "MVTec_Textures_5", "MPDD_6"]:
        keys = groups[g_name]
        wilcoxon_tests[g_name] = {
            f"{prop_m}_vs_{base_m}": {
                met: safe_wilcoxon(
                    [per_cat[ck]["metrics"][prop_m][met] for ck in keys],
                    [per_cat[ck]["metrics"][base_m][met] for ck in keys],
                )
                for met in MET_STD_KEYS
            }
            for base_m, prop_m in pairs
        }

    y_scram = {
        "Overall_24_R18_sm": y_scrambling_test(per_cat, groups["Overall_24"], "ri_v4_r18_img_scores_sm", n_perm=200, seed=42),
        "Overall_24_R18_cal": y_scrambling_test(per_cat, groups["Overall_24"], "ri_v4_r18_img_scores_cal", n_perm=200, seed=42),
        "Overall_24_MobileNetV3_sm": y_scrambling_test(per_cat, groups["Overall_24"], "ri_v4_mb_img_scores_sm", n_perm=200, seed=42),
        "Overall_24_WRN50_sm": y_scrambling_test(per_cat, groups["Overall_24"], "ri_v4_wrn_img_scores_sm", n_perm=200, seed=42),
        "MPDD_6_R18_sm": y_scrambling_test(per_cat, groups["MPDD_6"], "ri_v4_r18_img_scores_sm", n_perm=200, seed=42),
        "MPDD_6_R18_RotAug_sm": y_scrambling_test(per_cat, groups["MPDD_6"], "ri_v4_r18_rot_img_scores_sm", n_perm=200, seed=42),
    }

    out = {
        "experiment": "RI_SpecAD_v4_full_benchmark_overall24",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "img_size": IMG_SIZE,
        "method_spec": "RI-SpecAD v4: Theory_T1 alpha_c* = rho_c^2 / (2 - rho_c^2) + P1_Guided (q=0.95*1.25) + EN-PHOT (gamma=4.0) + Mech C (raw32_sub_p25)",
        "edge_base_parity_max_abs_diff_vs_v3": round(max_eb_parity_diff, 4),
        "macro_summary": macro_summary,
        "seed_stability_macro": seed_stab_macro,
        "per_seed_macro_detail": per_seed_macro_detail,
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
        f"\n[DONE] Saved {OUT_JSON} | eb_parity={max_eb_parity_diff:.4f} | nan_inf={out['has_nan_or_inf']} "
        f"| Peak VRAM={out['peak_vram_mb']} MB | elapsed={out['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
