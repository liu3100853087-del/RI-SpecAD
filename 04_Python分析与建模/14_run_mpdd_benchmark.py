from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import wilcoxon
from torchvision import transforms

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from ri_specad import (
    BackboneExtractor,
    IMAGENET_EXTS,
    IMG_SIZE,
    _find_matching_mask,
    build_image_histograms,
    combine_spatial_optical,
    compute_adaptive_alpha,
    compute_aupro_30,
    compute_homomorphic_refl,
    estimate_immerkaer_sigma,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_minimal_enphot,
    fit_predict_padim,
    greedy_coreset_subsample,
    paired_bootstrap_ad,
    sample_patches_and_coreset,
    score_images,
)

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "mpdd_v2_cat_cache"
QUAL_NPZ = ROOT / "02_清洗后缓存" / "qualitative_mpdd_v2.npz"
RESULTS_DIR = ROOT / "05_实验结果"
MVTEC_BTAD_REF_JSON = RESULTS_DIR / "full_benchmark_v2_mvtec15_btad3.json"

MPDD_CATS = ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"]
GAMMA_ENPHOT = 4.0
SEEDS = [42, 100, 2026]

MODELS_ORDER = [
    "Heavy_PatchCore_WRN50",
    "Heavy_RISpecAD_v2_WRN50",
    "PaDiM_ResNet18",
    "Edge_Base_ResNet18",
    "RI_SpecAD_v2_ResNet18",
    "Edge_Base_ResNet18_RotAug",
    "RI_SpecAD_v2_ResNet18_RotAug",
    "Edge_Base_MobileNetV3",
    "RI_SpecAD_v2_MobileNetV3",
    "Edge_Base_MobileNetV3_RotAug",
    "RI_SpecAD_v2_MobileNetV3_RotAug",
]

SHARED_7_MODELS = [
    "Heavy_PatchCore_WRN50",
    "Heavy_RISpecAD_v2_WRN50",
    "PaDiM_ResNet18",
    "Edge_Base_ResNet18",
    "RI_SpecAD_v2_ResNet18",
    "Edge_Base_MobileNetV3",
    "RI_SpecAD_v2_MobileNetV3",
]

BOOT_PAIRS = [
    ("Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18"),
    ("Edge_Base_ResNet18_RotAug", "RI_SpecAD_v2_ResNet18_RotAug"),
    ("Edge_Base_MobileNetV3", "RI_SpecAD_v2_MobileNetV3"),
    ("Edge_Base_MobileNetV3_RotAug", "RI_SpecAD_v2_MobileNetV3_RotAug"),
    ("Heavy_PatchCore_WRN50", "Heavy_RISpecAD_v2_WRN50"),
]

MET_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]


def load_mpdd_category(data_root: Path, cat: str, img_size: int = IMG_SIZE):
    """Exact same 256x256 Resize (BILINEAR/NEAREST, NO CenterCrop) as ri_specad.load_ad_category."""
    cdir = data_root / "mpdd" / cat
    tf_img = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    tf_mask = transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST)

    train_dir = cdir / "train"
    train_sub = next((p for p in sorted(train_dir.iterdir()) if p.is_dir()), train_dir)
    train_paths = sorted([p for p in train_sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGENET_EXTS])
    train_imgs = []
    for p in train_paths:
        with Image.open(p) as im:
            train_imgs.append(tf_img(im.convert("RGB")))
    train_tensor = torch.stack(train_imgs, dim=0)

    test_imgs, test_masks, test_labels, test_subtypes = [], [], [], []
    gt_dir = cdir / "ground_truth"
    for sub in sorted((cdir / "test").iterdir()):
        if not sub.is_dir():
            continue
        is_good = sub.name.lower() in ("good", "ok")
        is_anom = 0 if is_good else 1
        for p in sorted([q for q in sub.iterdir() if q.is_file() and q.suffix.lower() in IMAGENET_EXTS]):
            with Image.open(p) as im:
                test_imgs.append(tf_img(im.convert("RGB")))
            if is_anom == 0:
                m = torch.zeros((img_size, img_size), dtype=torch.uint8)
            else:
                mp = _find_matching_mask(gt_dir, sub.name, p.stem)
                if mp is None:
                    raise FileNotFoundError(f"Missing GT mask for mpdd/{cat}/{sub.name}/{p.name}")
                with Image.open(mp) as mim:
                    m_pil = tf_mask(mim.convert("L"))
                    m = (torch.from_numpy(np.array(m_pil)) > 127).to(torch.uint8)
            test_masks.append(m)
            test_labels.append(is_anom)
            test_subtypes.append(sub.name)

    return (
        train_tensor,
        torch.stack(test_imgs, dim=0),
        torch.stack(test_masks, dim=0),
        np.array(test_labels, dtype=np.int64),
        test_subtypes,
    )


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def build_rotaug_bank_feats(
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


def eval_with_bank(
    bank: torch.Tensor,
    te_f_cpu: torch.Tensor,
    masks: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    need_hist: bool = True,
) -> dict:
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


def process_mpdd_category(cat: str, backbones: dict, device: torch.device) -> dict:
    cat_key = f"mpdd/{cat}"
    cache_file = CACHE_DIR / f"mpdd__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_mpdd_category(RAW_DIR, cat, IMG_SIZE)
    masks = mk.numpy()

    sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
    opt_v2_tr = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        tr, device,
    )
    opt_v2_te = batched_extract(
        lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
        te, device,
    )

    metrics = {}
    outputs = {}

    # 1 & 2. WRN50 first and release immediately
    sp_wrn_tr = batched_extract(backbones["wide_resnet50"], tr, device)
    sp_wrn_te = batched_extract(backbones["wide_resnet50"], te, device)
    s_sp_wrn, alpha_wrn = compute_adaptive_alpha(sp_wrn_tr, mode="quad_060")

    b_hw = sample_patches_and_coreset(sp_wrn_tr, target_n=2048, seed=42, device=device)
    out_hw = eval_with_bank(b_hw, sp_wrn_te, masks, lb, device, need_hist=True)
    del b_hw
    metrics["Heavy_PatchCore_WRN50"] = {k: v for k, v in out_hw.items() if not k.startswith("_")}
    outputs["Heavy_PatchCore_WRN50"] = out_hw

    hw_ri_tr = combine_spatial_optical(sp_wrn_tr, opt_v2_tr, alpha_wrn)
    hw_ri_te = combine_spatial_optical(sp_wrn_te, opt_v2_te, alpha_wrn)
    b_hri = sample_patches_and_coreset(hw_ri_tr, target_n=2048, seed=42, device=device)
    out_hri = eval_with_bank(b_hri, hw_ri_te, masks, lb, device, need_hist=True)
    del b_hri, sp_wrn_tr, sp_wrn_te, hw_ri_tr, hw_ri_te
    metrics["Heavy_RISpecAD_v2_WRN50"] = {k: v for k, v in out_hri.items() if not k.startswith("_")}
    outputs["Heavy_RISpecAD_v2_WRN50"] = out_hri

    # 3+. ResNet18 & MobileNetV3 (Standard + RotAug)
    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    sp_r18_te = batched_extract(backbones["resnet18"], te, device)
    s_sp_r18, alpha_r18 = compute_adaptive_alpha(sp_r18_tr, mode="quad_060")

    sp_mb_tr = batched_extract(backbones["mobilenet_v3"], tr, device)
    sp_mb_te = batched_extract(backbones["mobilenet_v3"], te, device)
    s_sp_mb, alpha_mb = compute_adaptive_alpha(sp_mb_tr, mode="quad_060")

    # PaDiM_ResNet18
    img_s_pd, maps_pd = fit_predict_padim(sp_r18_tr, sp_r18_te, device, d_sub=100, ridge=0.01, seed=42)
    i_auc_pd = exact_auroc_np(lb, img_s_pd) * 100.0
    p_auc_pd, p_ap_pd = exact_pixel_metrics_gpu(masks, maps_pd, device)
    aupro_pd = compute_aupro_30(masks, maps_pd, device) * 100.0
    metrics["PaDiM_ResNet18"] = {
        "image_auroc": round(i_auc_pd, 2),
        "pixel_auroc": round(p_auc_pd * 100.0, 2),
        "pixel_ap": round(p_ap_pd * 100.0, 2),
        "aupro_30": round(aupro_pd, 2),
        "bank_mb": round(float(32 * 32 * (100 + 100 * 100) * 4 / 1048576.0), 4),
    }
    del maps_pd

    te_r18_v2 = combine_spatial_optical(sp_r18_te, opt_v2_te, alpha_r18)
    tr_r18_v2 = combine_spatial_optical(sp_r18_tr, opt_v2_tr, alpha_r18)
    te_mb_v2 = combine_spatial_optical(sp_mb_te, opt_v2_te, alpha_mb)
    tr_mb_v2 = combine_spatial_optical(sp_mb_tr, opt_v2_tr, alpha_mb)

    edge_specs = [
        ("Edge_Base_ResNet18", False, sp_r18_tr, sp_r18_te, backbones["resnet18"], False, 0.0),
        ("RI_SpecAD_v2_ResNet18", False, tr_r18_v2, te_r18_v2, backbones["resnet18"], True, alpha_r18),
        ("Edge_Base_ResNet18_RotAug", True, None, sp_r18_te, backbones["resnet18"], False, 0.0),
        ("RI_SpecAD_v2_ResNet18_RotAug", True, None, te_r18_v2, backbones["resnet18"], True, alpha_r18),
        ("Edge_Base_MobileNetV3", False, sp_mb_tr, sp_mb_te, backbones["mobilenet_v3"], False, 0.0),
        ("RI_SpecAD_v2_MobileNetV3", False, tr_mb_v2, te_mb_v2, backbones["mobilenet_v3"], True, alpha_mb),
        ("Edge_Base_MobileNetV3_RotAug", True, None, sp_mb_te, backbones["mobilenet_v3"], False, 0.0),
        ("RI_SpecAD_v2_MobileNetV3_RotAug", True, None, te_mb_v2, backbones["mobilenet_v3"], True, alpha_mb),
    ]

    for m_name, is_rot, tr_f, te_f, bb_obj, use_opt, alpha_use in edge_specs:
        if not is_rot:
            bank = sample_patches_and_coreset(tr_f, target_n=2048, seed=42, device=device)
        else:
            bank = build_rotaug_bank_feats(tr, bb_obj, device, use_opt=use_opt, sigma_base_c=sigma_base_c, alpha_c=alpha_use, seed=42)
        out = eval_with_bank(bank, te_f, masks, lb, device, need_hist=True)
        del bank
        metrics[m_name] = {k: v for k, v in out.items() if not k.startswith("_")}
        outputs[m_name] = out

    # 3-seed stability on standard (non-RotAug) edge models matching full_benchmark_v2
    seed_stability = {}
    for m_stab, tr_f, te_f in [
        ("Edge_Base_ResNet18", sp_r18_tr, sp_r18_te),
        ("RI_SpecAD_v2_ResNet18", tr_r18_v2, te_r18_v2),
        ("Edge_Base_MobileNetV3", sp_mb_tr, sp_mb_te),
        ("RI_SpecAD_v2_MobileNetV3", tr_mb_v2, te_mb_v2),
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
    for base_m, prop_m in BOOT_PAIRS:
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
        "dataset": "mpdd",
        "category": cat,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_anom": int(lb.sum()),
        "train_only_params": {
            "sigma_base_c": round(sigma_base_c, 6),
            "S_sp_r18": round(s_sp_r18, 5),
            "alpha_r18": round(alpha_r18, 5),
            "S_sp_mb": round(s_sp_mb, 5),
            "alpha_mb": round(alpha_mb, 5),
            "S_sp_wrn": round(s_sp_wrn, 5),
            "alpha_wrn": round(alpha_wrn, 5),
        },
        "metrics": metrics,
        "seed_stability": seed_stability,
        "paired_bootstrap": boots,
        "y_true": lb.tolist(),
        "ri_r18_img_scores": [round(float(v), 6) for v in outputs["RI_SpecAD_v2_ResNet18"]["_img_s"]],
        "ri_r18_rot_img_scores": [round(float(v), 6) for v in outputs["RI_SpecAD_v2_ResNet18_RotAug"]["_img_s"]],
        "ri_mb_img_scores": [round(float(v), 6) for v in outputs["RI_SpecAD_v2_MobileNetV3"]["_img_s"]],
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    rb = metrics["Edge_Base_ResNet18"]
    rv2 = metrics["RI_SpecAD_v2_ResNet18"]
    rbr = metrics["Edge_Base_ResNet18_RotAug"]
    rv2r = metrics["RI_SpecAD_v2_ResNet18_RotAug"]
    print(
        f"  [{cat_key:18s}] S_sp={s_sp_r18:.3f} a={alpha_r18:.3f} | "
        f"Std Base->v2(I/AP)={rb['image_auroc']:5.2f}/{rb['pixel_ap']:5.2f}->{rv2['image_auroc']:5.2f}/{rv2['pixel_ap']:5.2f} | "
        f"RotAug Base->v2={rbr['image_auroc']:5.2f}/{rbr['pixel_ap']:5.2f}->{rv2r['image_auroc']:5.2f}/{rv2r['pixel_ap']:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks, opt_v2_tr, opt_v2_te, sp_r18_tr, sp_r18_te, sp_mb_tr, sp_mb_te
    del tr_r18_v2, te_r18_v2, tr_mb_v2, te_mb_v2, outputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def export_qualitative_mpdd(bb_r18: BackboneExtractor, device: torch.device) -> list[str]:
    bundle = {}
    saved_keys = []
    for cat in MPDD_CATS:
        tr, te, mk, lb, sub = load_mpdd_category(RAW_DIR, cat, IMG_SIZE)
        masks = mk.numpy()
        sigma_base_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        sp_tr = batched_extract(bb_r18, tr, device)
        sp_te = batched_extract(bb_r18, te, device)
        _, alpha_c = compute_adaptive_alpha(sp_tr, mode="quad_060")
        v2_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        v2_te = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_base_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            te, device,
        )

        b_base = sample_patches_and_coreset(sp_tr, target_n=2048, seed=42, device=device)
        b_v2 = sample_patches_and_coreset(combine_spatial_optical(sp_tr, v2_tr, alpha_c), target_n=2048, seed=42, device=device)
        b_base_rot = build_rotaug_bank_feats(tr, bb_r18, device, use_opt=False, sigma_base_c=sigma_base_c, alpha_c=alpha_c, seed=42)
        b_v2_rot = build_rotaug_bank_feats(tr, bb_r18, device, use_opt=True, sigma_base_c=sigma_base_c, alpha_c=alpha_c, seed=42)

        _, maps_base = score_images(sp_te, b_base, device)
        _, maps_v2 = score_images(combine_spatial_optical(sp_te, v2_te, alpha_c), b_v2, device)
        _, maps_base_rot = score_images(sp_te, b_base_rot, device)
        _, maps_v2_rot = score_images(combine_spatial_optical(sp_te, v2_te, alpha_c), b_v2_rot, device)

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
        saved_keys.append(k_str)
        bundle[f"{k_str}__rgb"] = te[pick].permute(1, 2, 0).numpy().astype(np.float32)
        bundle[f"{k_str}__gt"] = masks[pick].astype(np.uint8)
        bundle[f"{k_str}__subtype"] = np.array(str(sub[pick]))
        bundle[f"{k_str}__homo_refl"] = refl.squeeze().cpu().numpy().astype(np.float32)
        bundle[f"{k_str}__en_phot_map"] = en_phot_map.squeeze().cpu().numpy().astype(np.float32)
        bundle[f"{k_str}__map_base_r18"] = maps_base[pick].astype(np.float32)
        bundle[f"{k_str}__map_rispecad_v2"] = maps_v2[pick].astype(np.float32)
        bundle[f"{k_str}__map_base_r18_rotaug"] = maps_base_rot[pick].astype(np.float32)
        bundle[f"{k_str}__map_rispecad_v2_rotaug"] = maps_v2_rot[pick].astype(np.float32)

        del tr, te, mk, sp_tr, sp_te, v2_tr, v2_te, b_base, b_v2, b_base_rot, b_v2_rot
        del maps_base, maps_v2, maps_base_rot, maps_v2_rot
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    bundle["keys"] = np.array(saved_keys)
    np.savez_compressed(QUAL_NPZ, **bundle)
    print(f"[QUAL] Exported {len(saved_keys)} MPDD qualitative heatmaps to {QUAL_NPZ}", flush=True)
    return saved_keys


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return not np.isfinite(obj)
    if isinstance(obj, dict):
        return any(check_nan_inf(v) for v in obj.values())
    if isinstance(obj, list):
        return any(check_nan_inf(v) for v in obj)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-cat", type=str, default=None, help="Run single-category smoke test on MPDD")
    args = parser.parse_args()

    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    backbones = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    if args.only_cat is not None:
        if args.only_cat not in MPDD_CATS:
            raise ValueError(f"Invalid MPDD cat: {args.only_cat}")
        print(f"[SMOKE TEST] Running single-category check on mpdd/{args.only_cat} on {device}...", flush=True)
        rec = process_mpdd_category(args.only_cat, backbones, device)
        peak_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
        print(
            f"[SMOKE TEST DONE] mpdd/{args.only_cat} | has_nan_or_inf={check_nan_inf(rec)} "
            f"| Peak VRAM={peak_mb} MB | elapsed={rec['elapsed_sec']}s",
            flush=True,
        )
        return

    print(f"MPDD-6 + Overall-24 Benchmark (RI-SpecAD v2, zero MPDD tuning) on {device}", flush=True)
    mpdd_per_cat = {}
    for cat in MPDD_CATS:
        mpdd_per_cat[f"mpdd/{cat}"] = process_mpdd_category(cat, backbones, device)

    qual_keys = export_qualitative_mpdd(backbones["resnet18"], device)

    del backbones
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mpdd_keys = [f"mpdd/{c}" for c in MPDD_CATS]
    mpdd_macro = {}
    for m_name in MODELS_ORDER:
        mpdd_macro[m_name] = {
            met: round(float(np.mean([mpdd_per_cat[ck]["metrics"][m_name][met] for ck in mpdd_keys])), 2)
            for met in MET_KEYS
        }
        mpdd_macro[m_name]["bank_mb"] = round(
            float(np.mean([mpdd_per_cat[ck]["metrics"][m_name]["bank_mb"] for ck in mpdd_keys])), 4
        )

    mpdd_wilcoxon = {}
    for base_m, prop_m in BOOT_PAIRS:
        mpdd_wilcoxon[f"{prop_m}_vs_{base_m}"] = {
            met: safe_wilcoxon(
                [mpdd_per_cat[ck]["metrics"][prop_m][met] for ck in mpdd_keys],
                [mpdd_per_cat[ck]["metrics"][base_m][met] for ck in mpdd_keys],
            )
            for met in MET_KEYS
        }

    # Merge Overall_24 from frozen full_benchmark_v2_mvtec15_btad3.json + MPDD_6
    overall_24_macro = {}
    overall_24_wilcoxon = {}
    y_scram = {
        "MPDD_6_ResNet18": y_scrambling_test(mpdd_per_cat, mpdd_keys, "ri_r18_img_scores", n_perm=200, seed=42),
        "MPDD_6_ResNet18_RotAug": y_scrambling_test(mpdd_per_cat, mpdd_keys, "ri_r18_rot_img_scores", n_perm=200, seed=42),
        "MPDD_6_MobileNetV3": y_scrambling_test(mpdd_per_cat, mpdd_keys, "ri_mb_img_scores", n_perm=200, seed=42),
    }

    if MVTEC_BTAD_REF_JSON.exists():
        ref_18 = json.loads(MVTEC_BTAD_REF_JSON.read_text(encoding="utf-8"))
        combined_24 = {}
        combined_24.update(ref_18["per_category"])
        combined_24.update(mpdd_per_cat)
        keys_24 = list(ref_18["per_category"].keys()) + mpdd_keys

        for m_name in SHARED_7_MODELS:
            overall_24_macro[m_name] = {
                met: round(float(np.mean([combined_24[ck]["metrics"][m_name][met] for ck in keys_24])), 2)
                for met in MET_KEYS
            }
            overall_24_macro[m_name]["bank_mb"] = round(
                float(np.mean([combined_24[ck]["metrics"][m_name]["bank_mb"] for ck in keys_24])), 4
            )

        for base_m, prop_m in [
            ("Edge_Base_ResNet18", "RI_SpecAD_v2_ResNet18"),
            ("Edge_Base_MobileNetV3", "RI_SpecAD_v2_MobileNetV3"),
            ("Heavy_PatchCore_WRN50", "Heavy_RISpecAD_v2_WRN50"),
        ]:
            overall_24_wilcoxon[f"{prop_m}_vs_{base_m}"] = {
                met: safe_wilcoxon(
                    [combined_24[ck]["metrics"][prop_m][met] for ck in keys_24],
                    [combined_24[ck]["metrics"][base_m][met] for ck in keys_24],
                )
                for met in MET_KEYS
            }

        y_scram["Overall_24_ResNet18"] = y_scrambling_test(combined_24, keys_24, "ri_r18_img_scores", n_perm=200, seed=42)
        y_scram["Overall_24_MobileNetV3"] = y_scrambling_test(combined_24, keys_24, "ri_mb_img_scores", n_perm=200, seed=42)

    out = {
        "experiment": "MPDD_6_and_Overall_24_benchmark_v2",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "img_size": IMG_SIZE,
        "method_spec": "8-d Minimal EN-PHOT (gamma=4.0) + alpha_c = 0.60 * S_sp^2 (zero MPDD tuning)",
        "models_mpdd": MODELS_ORDER,
        "models_overall_24_shared": SHARED_7_MODELS,
        "mpdd_6_macro": mpdd_macro,
        "mpdd_6_wilcoxon": mpdd_wilcoxon,
        "overall_24_macro": overall_24_macro,
        "overall_24_wilcoxon": overall_24_wilcoxon,
        "y_scrambling_200perm": y_scram,
        "qualitative_keys": qual_keys,
        "per_category_mpdd": mpdd_per_cat,
        "has_nan_or_inf": False,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out["has_nan_or_inf"] = check_nan_inf(out)

    out_path = RESULTS_DIR / "benchmark_mpdd_v2.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} | has_nan_or_inf={out['has_nan_or_inf']} | Peak VRAM={out['peak_vram_mb']} MB | elapsed={out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
