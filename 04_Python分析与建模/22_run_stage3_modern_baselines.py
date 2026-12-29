from __future__ import annotations

import argparse
import gc
import importlib.util
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
TP_DIR = THIS_DIR / "third_party_baselines"
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(TP_DIR))

from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    combine_spatial_optical,
    compute_adaptive_alpha_details,
    compute_aupro_30,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_minimal_enphot,
    extract_patch_grid,
    load_ad_category,
    sample_patches_and_coreset,
    set_seed,
)
from efficientad_common import get_autoencoder, get_pdn_small


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pilot_mb = _load_module("pilot_modern_baselines", THIS_DIR / "21_pilot_modern_baselines.py")
opt_deg_mod = _load_module("opt_deg_05", THIS_DIR / "05_run_optical_robustness_and_latency.py")

SimpleNetWrapper = pilot_mb.SimpleNetWrapper
eval_scores_unified = pilot_mb.eval_scores_unified
fast_color_jitter = pilot_mb.fast_color_jitter
efficientad_teacher_norm = pilot_mb.efficientad_teacher_norm
efficientad_predict_raw = pilot_mb.efficientad_predict_raw
serialized_mb = pilot_mb.serialized_mb
IMAGENET_MEAN = pilot_mb.IMAGENET_MEAN
IMAGENET_STD = pilot_mb.IMAGENET_STD
TEACHER_SMALL_PATH = pilot_mb.TEACHER_SMALL_PATH
apply_optical_degradation = opt_deg_mod.apply_optical_degradation

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存"
RESULTS_DIR = ROOT / "05_实验结果"

SN_FULL_CACHE = CACHE_DIR / "stage3_simplenet_full_cache"
SN_4SHOT_CACHE = CACHE_DIR / "stage3_simplenet_4shot_cache"
EA_FULL_CACHE = CACHE_DIR / "stage3_efficientad_full_cache"
EA_4SHOT_CACHE = CACHE_DIR / "stage3_efficientad_4shot_cache"
OUT_JSON = RESULTS_DIR / "modern_baselines_comparison_v3.json"

MVTEC_CATS = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]
BTAD_CATS = ["01", "02", "03"]
MPDD_CATS = [
    "bracket_black", "bracket_brown", "bracket_white",
    "connector", "metal_plate", "tubes",
]

OVERALL_18 = [("mvtec", c) for c in MVTEC_CATS] + [("btad", c) for c in BTAD_CATS]
OVERALL_24 = OVERALL_18 + [("mpdd", c) for c in MPDD_CATS]
DEGRADATIONS = ["specular_glare", "defocus_blur", "inplane_rot90", "sensor_noise"]
METRICS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return bool(np.isnan(obj) or np.isinf(obj))
    if isinstance(obj, dict):
        return any(check_nan_inf(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(check_nan_inf(v) for v in obj)
    return False


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def cat_key(ds: str, cat: str) -> str:
    return f"{ds}/{cat}"


def cache_path(cache_root: Path, ds: str, cat: str) -> Path:
    return cache_root / f"{ds}_{cat}.json"


def valid_cached_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if check_nan_inf(data):
            return None
        return data
    except Exception:
        return None


def fewshot_split(tr: torch.Tensor, k_val: int = 4, seed: int = 42) -> torch.Tensor:
    """Exact same RNG draw as 12_run_upgraded_robustness_fewshot_latency.py (seed=42)."""
    rng = np.random.default_rng(seed)
    idx_k = rng.choice(len(tr), size=min(k_val, len(tr)), replace=False)
    return tr[idx_k]


def release_cuda(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _to_np(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


# ---------------------------------------------------------------------------
# SimpleNet Full / 4-Shot Runner
# ---------------------------------------------------------------------------
def train_and_eval_simplenet(
    ds: str,
    cat: str,
    tr: torch.Tensor,
    te: torch.Tensor,
    masks: np.ndarray | torch.Tensor,
    lb: np.ndarray | torch.Tensor,
    device: torch.device,
    eval_degradations: bool,
    tag: str = "full",
) -> dict:
    masks_np = _to_np(masks)
    lb_np = _to_np(lb)
    set_seed(42)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = SimpleNetWrapper(device)
    proj_opt = torch.optim.AdamW(model.pre_projection.parameters(), lr=1e-4)
    dsc_opt = torch.optim.Adam(model.discriminator.parameters(), lr=2e-4, weight_decay=1e-5)

    meta_epochs = 40
    gan_epochs = 4
    batch_size = 8
    noise_std = 0.015
    dsc_margin = 0.5

    t0 = time.time()
    n_tr = len(tr)
    raw_chunks = []
    with torch.no_grad():
        for i in range(0, n_tr, 16):
            rf, hw, b_sz = model._embed(tr[i:i + 16].to(device))
            raw_chunks.append(rf.reshape(b_sz, hw[0] * hw[1], 1536).cpu())
    raw_feats_all = torch.cat(raw_chunks, dim=0)
    del raw_chunks
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    feat_extract_sec = time.time() - t0

    t_head0 = time.time()
    for _ in range(meta_epochs):
        for _ in range(gan_epochs):
            model.pre_projection.train()
            model.discriminator.train()
            perm = torch.randperm(n_tr)
            for idx_start in range(0, n_tr, batch_size):
                b_idx = perm[idx_start:idx_start + batch_size]
                if len(b_idx) < 2 and n_tr >= 2:
                    continue
                raw_feats = raw_feats_all[b_idx].reshape(-1, 1536).to(device)
                proj_opt.zero_grad()
                dsc_opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    true_feats = model.pre_projection(raw_feats)
                    noise = torch.randn_like(true_feats) * noise_std
                    fake_feats = true_feats + noise
                    scores = model.discriminator(torch.cat([true_feats, fake_feats], dim=0))
                    true_scores = scores[:len(true_feats)]
                    fake_scores = scores[len(true_feats):]
                    loss = (
                        torch.clamp(-true_scores + dsc_margin, min=0.0).mean()
                        + torch.clamp(fake_scores + dsc_margin, min=0.0).mean()
                    )
                loss.backward()
                proj_opt.step()
                dsc_opt.step()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    head_train_sec = time.time() - t_head0
    total_train_sec = feat_extract_sec + head_train_sec
    del raw_feats_all
    gc.collect()

    @torch.no_grad()
    def _eval_tensor(te_x: torch.Tensor, mk_x: np.ndarray) -> dict:
        all_s, all_m = [], []
        for i in range(0, len(te_x), 16):
            s_b, m_b = model.predict_batch(te_x[i:i + 16].to(device))
            all_s.append(s_b)
            all_m.append(m_b)
        return eval_scores_unified(np.concatenate(all_s), np.concatenate(all_m), mk_x, lb_np, device)

    clean_res = _eval_tensor(te, masks_np)
    deg_res = {}
    if eval_degradations:
        deg_res["clean"] = clean_res
        for cond in DEGRADATIONS:
            te_d, mk_d = apply_optical_degradation(te, masks_np, cond, device)
            deg_res[cond] = _eval_tensor(te_d, mk_d)
            del te_d, mk_d

    peak_vram = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
    print(
        f"  [SimpleNet-{tag:5s} {ds}/{cat:13s}] train={total_train_sec:6.2f}s VRAM={peak_vram:6.1f}MB | "
        f"Clean I={clean_res['image_auroc']:5.2f} P={clean_res['pixel_auroc']:5.2f} "
        f"AP={clean_res['pixel_ap']:5.2f} PRO={clean_res['aupro_30']:5.2f}",
        flush=True,
    )
    if deg_res:
        print(
            "    Deg: "
            + " | ".join(
                f"{c}:I={deg_res[c]['image_auroc']:.2f}/PRO={deg_res[c]['aupro_30']:.2f}"
                for c in DEGRADATIONS
            ),
            flush=True,
        )

    out = {
        "dataset": ds,
        "category": cat,
        "key": cat_key(ds, cat),
        "mode": tag,
        "n_train": int(n_tr),
        "n_test": int(len(te)),
        "clean": clean_res,
        "degradations": deg_res if eval_degradations else None,
        "feat_extract_sec": round(feat_extract_sec, 2),
        "head_train_sec": round(head_train_sec, 2),
        "train_sec": round(total_train_sec, 2),
        "peak_vram_mb": peak_vram,
    }
    release_cuda(model, proj_opt, dsc_opt)
    return out


# ---------------------------------------------------------------------------
# EfficientAD-S Full / 4-Shot Runner (10,000 steps, StepLR 70k Schedule)
# ---------------------------------------------------------------------------
def train_and_eval_efficientad(
    ds: str,
    cat: str,
    tr: torch.Tensor,
    te: torch.Tensor,
    masks: np.ndarray | torch.Tensor,
    lb: np.ndarray | torch.Tensor,
    device: torch.device,
    eval_degradations: bool,
    tag: str = "full",
) -> dict:
    masks_np = _to_np(masks)
    lb_np = _to_np(lb)
    set_seed(42)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    mean_b = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_b = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    teacher = get_pdn_small(384).to(device)
    teacher.load_state_dict(torch.load(TEACHER_SMALL_PATH, map_location="cpu"))
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    student = get_pdn_small(768).to(device)
    ae = get_autoencoder(384).to(device)

    n_all = len(tr)
    n_train = max(1, int(0.9 * n_all))
    perm = torch.randperm(n_all, generator=torch.Generator().manual_seed(42))
    tr_sub = tr[perm[:n_train]]
    val_sub = tr[perm[n_train:]] if (n_all - n_train) > 0 else tr_sub

    t_setup0 = time.time()
    t_mean, t_std = efficientad_teacher_norm(teacher, tr_sub, mean_b, std_b, device)
    tr_gpu = tr_sub.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    setup_sec = time.time() - t_setup0

    total_schedule_steps = 70000
    run_steps = 10000
    optimizer = torch.optim.Adam(
        itertools.chain(student.parameters(), ae.parameters()), lr=1e-4, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=int(0.95 * total_schedule_steps), gamma=0.1
    )

    student.train()
    ae.train()
    rng_py = np.random.default_rng(42)
    rand_indices = rng_py.integers(0, len(tr_gpu), size=total_schedule_steps).tolist()
    rand_choices = rng_py.integers(0, 3, size=total_schedule_steps).tolist()
    rand_factors = (0.8 + 0.4 * rng_py.random(size=total_schedule_steps)).tolist()
    k_hard = max(1, int(round(0.001 * (384 * 56 * 56))))

    t_train0 = time.time()
    for step in range(1, run_steps + 1):
        idx = rand_indices[step - 1]
        raw_img = tr_gpu[idx:idx + 1]
        img_st = (raw_img - mean_b) / std_b
        img_ae = (fast_color_jitter(raw_img, rand_choices[step - 1], rand_factors[step - 1]) - mean_b) / std_b
        x_both = torch.cat([img_st, img_ae], dim=0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                t_both = (teacher(x_both) - t_mean) / t_std
            t_out_st = t_both[0:1]
            t_out_ae = t_both[1:2]

            s_both = student(x_both)
            s_out_st = s_both[0:1, :384]
            s_out_ae = s_both[1:2, 384:]

            dist_st = (t_out_st - s_out_st) ** 2
            loss_hard = torch.topk(dist_st.reshape(-1), k=k_hard, largest=True, sorted=False).values.mean()

            ae_out = ae(img_ae)
            loss_ae = torch.mean((t_out_ae - ae_out) ** 2)
            loss_stae = torch.mean((ae_out - s_out_ae) ** 2)
            loss_total = loss_hard + loss_ae + loss_stae

        optimizer.zero_grad(set_to_none=True)
        loss_total.backward()
        optimizer.step()
        scheduler.step()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_train_sec = setup_sec + (time.time() - t_train0)

    del tr_gpu
    gc.collect()

    @torch.no_grad()
    def _compute_quantiles():
        student.eval()
        ae.eval()
        m_sts, m_aes = [], []
        for i in range(0, len(val_sub), 16):
            xv = (val_sub[i:i + 16].to(device) - mean_b) / std_b
            mst, mae = efficientad_predict_raw(xv, teacher, student, ae, t_mean, t_std)
            m_sts.append(mst)
            m_aes.append(mae)
        m_st_val = torch.cat(m_sts, dim=0)
        m_ae_val = torch.cat(m_aes, dim=0)
        return (
            torch.quantile(m_st_val, 0.9),
            torch.quantile(m_st_val, 0.995),
            torch.quantile(m_ae_val, 0.9),
            torch.quantile(m_ae_val, 0.995),
        )

    q_st_s, q_st_e, q_ae_s, q_ae_e = _compute_quantiles()

    @torch.no_grad()
    def _eval_tensor(te_x: torch.Tensor, mk_x: np.ndarray) -> dict:
        all_maps = []
        for i in range(0, len(te_x), 16):
            xt = (te_x[i:i + 16].to(device) - mean_b) / std_b
            mst, mae = efficientad_predict_raw(xt, teacher, student, ae, t_mean, t_std)
            mst = 0.1 * (mst - q_st_s) / (q_st_e - q_st_s + 1e-12)
            mae = 0.1 * (mae - q_ae_s) / (q_ae_e - q_ae_s + 1e-12)
            comb = 0.5 * mst + 0.5 * mae
            comb = F.pad(comb, (4, 4, 4, 4))
            up = F.interpolate(comb, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False).squeeze(1)
            all_maps.append(up.cpu().numpy().astype(np.float32))
        maps = np.concatenate(all_maps, axis=0)
        img_scores = maps.reshape(len(maps), -1).max(axis=1).astype(np.float64)
        return eval_scores_unified(img_scores, maps, mk_x, lb_np, device)

    clean_res = _eval_tensor(te, masks_np)
    deg_res = {}
    if eval_degradations:
        deg_res["clean"] = clean_res
        for cond in DEGRADATIONS:
            te_d, mk_d = apply_optical_degradation(te, masks_np, cond, device)
            deg_res[cond] = _eval_tensor(te_d, mk_d)
            del te_d, mk_d

    peak_vram = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
    print(
        f"  [EffAD-S-{tag:5s} {ds}/{cat:13s}] train={total_train_sec:6.2f}s VRAM={peak_vram:6.1f}MB | "
        f"Clean I={clean_res['image_auroc']:5.2f} P={clean_res['pixel_auroc']:5.2f} "
        f"AP={clean_res['pixel_ap']:5.2f} PRO={clean_res['aupro_30']:5.2f}",
        flush=True,
    )
    if deg_res:
        print(
            "    Deg: "
            + " | ".join(
                f"{c}:I={deg_res[c]['image_auroc']:.2f}/PRO={deg_res[c]['aupro_30']:.2f}"
                for c in DEGRADATIONS
            ),
            flush=True,
        )

    out = {
        "dataset": ds,
        "category": cat,
        "key": cat_key(ds, cat),
        "mode": tag,
        "steps": run_steps,
        "n_train_total": int(n_all),
        "n_train_sub": int(n_train),
        "n_val_sub": int(len(val_sub)),
        "n_test": int(len(te)),
        "clean": clean_res,
        "degradations": deg_res if eval_degradations else None,
        "setup_sec": round(setup_sec, 2),
        "train_sec": round(total_train_sec, 2),
        "peak_vram_mb": peak_vram,
    }
    release_cuda(teacher, student, ae, optimizer, scheduler, mean_b, std_b, t_mean, t_std)
    return out


# ---------------------------------------------------------------------------
# Batch Part Runners
# ---------------------------------------------------------------------------
def run_part_simplenet(device: torch.device) -> None:
    print("\n=== Part 1: SimpleNet (WRN50, 160 epochs) Full-24 + 18x4 Degradations + MVTec 4-shot ===", flush=True)
    SN_FULL_CACHE.mkdir(parents=True, exist_ok=True)
    SN_4SHOT_CACHE.mkdir(parents=True, exist_ok=True)

    o18_set = set(OVERALL_18)
    for ds, cat in OVERALL_24:
        c_file = cache_path(SN_FULL_CACHE, ds, cat)
        if valid_cached_json(c_file) is not None:
            print(f"  [Skip cached] SimpleNet full {ds}/{cat}", flush=True)
            continue
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        res = train_and_eval_simplenet(
            ds, cat, tr, te, mk, lb, device, eval_degradations=((ds, cat) in o18_set), tag="full"
        )
        atomic_write_json(c_file, res)
        release_cuda(tr, te, mk, lb)

    for cat in MVTEC_CATS:
        c_file = cache_path(SN_4SHOT_CACHE, "mvtec", cat)
        if valid_cached_json(c_file) is not None:
            print(f"  [Skip cached] SimpleNet 4-shot mvtec/{cat}", flush=True)
            continue
        tr, te, mk, lb, _ = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
        tr_4 = fewshot_split(tr, k_val=4, seed=42)
        res = train_and_eval_simplenet(
            "mvtec", cat, tr_4, te, mk, lb, device, eval_degradations=False, tag="4shot"
        )
        atomic_write_json(c_file, res)
        release_cuda(tr, tr_4, te, mk, lb)


def run_part_efficientad_full(device: torch.device) -> None:
    print("\n=== Part 2: EfficientAD-S (10,000 steps) Full-24 + 18x4 Degradations ===", flush=True)
    EA_FULL_CACHE.mkdir(parents=True, exist_ok=True)
    o18_set = set(OVERALL_18)

    for ds, cat in OVERALL_24:
        c_file = cache_path(EA_FULL_CACHE, ds, cat)
        if valid_cached_json(c_file) is not None:
            print(f"  [Skip cached] EfficientAD-S full {ds}/{cat}", flush=True)
            continue
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        res = train_and_eval_efficientad(
            ds, cat, tr, te, mk, lb, device, eval_degradations=((ds, cat) in o18_set), tag="full"
        )
        atomic_write_json(c_file, res)
        release_cuda(tr, te, mk, lb)


def run_part_efficientad_4shot(device: torch.device) -> None:
    print("\n=== Part 3: EfficientAD-S (10,000 steps) MVTec 4-shot (seed=42) ===", flush=True)
    EA_4SHOT_CACHE.mkdir(parents=True, exist_ok=True)

    for cat in MVTEC_CATS:
        c_file = cache_path(EA_4SHOT_CACHE, "mvtec", cat)
        if valid_cached_json(c_file) is not None:
            print(f"  [Skip cached] EfficientAD-S 4-shot mvtec/{cat}", flush=True)
            continue
        tr, te, mk, lb, _ = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
        tr_4 = fewshot_split(tr, k_val=4, seed=42)
        res = train_and_eval_efficientad(
            "mvtec", cat, tr_4, te, mk, lb, device, eval_degradations=False, tag="4shot"
        )
        atomic_write_json(c_file, res)
        release_cuda(tr, tr_4, te, mk, lb)


# ---------------------------------------------------------------------------
# Dimension 4 Auxiliary Audits + Aggregation
# ---------------------------------------------------------------------------
def measure_rispecad_and_patchcore_build_times(device: torch.device) -> dict:
    """Measure exact offline memory-bank build time on bottle & grid on the same GPU."""
    timings = {}
    for arch_label, arch_arg, is_v3 in [
        ("RI_SpecAD_v3_MobileNetV3", "mobilenet_v3", True),
        ("RI_SpecAD_v3_ResNet18", "resnet18", True),
        ("Heavy_PatchCore_WRN50", "wide_resnet50", False),
    ]:
        bb = BackboneExtractor(arch_arg, device=device)
        per_cat = {}
        for cat in ["bottle", "grid"]:
            tr, _, _, _, _ = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.time()
            sp_feats = extract_patch_grid(tr, bb, optical_mode="none", device=device, batch_size=16)
            if is_v3:
                _, _, alpha_c = compute_adaptive_alpha_details(sp_feats, mode="coh_h2_060")
                sigma_base = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
                grid_hw = (sp_feats.shape[-2], sp_feats.shape[-1])
                opt_feats = torch.cat(
                    [
                        extract_optical_minimal_enphot(
                            tr[i:i + 16].to(device),
                            sigma_base=sigma_base,
                            gamma=4.0,
                            phot_mode="en_phot",
                            grid_hw=grid_hw,
                        )
                        for i in range(0, len(tr), 16)
                    ],
                    dim=0,
                )
                comb = combine_spatial_optical(sp_feats, opt_feats, alpha_c)
                del opt_feats
            else:
                comb = sp_feats
            bank = sample_patches_and_coreset(comb, target_n=2048, seed=42, device=device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.time() - t0
            vram = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
            per_cat[f"mvtec/{cat}"] = {"build_sec": round(elapsed, 3), "peak_vram_mb": vram}
            release_cuda(tr, sp_feats, comb, bank)
        timings[arch_label] = {
            **per_cat,
            "mean_build_sec": round(float(np.mean([v["build_sec"] for v in per_cat.values()])), 3),
        }
        release_cuda(bb)
    return timings


def audit_deployment_footprints(device: torch.device, bank_mb_map: dict[str, float]) -> dict:
    """Measure exact backbone + head/bank FP32 deployment footprint and parameter counts."""
    results = {}

    def _param_m(modules: list[nn.Module]) -> float:
        seen = set()
        total = 0
        for m in modules:
            for p in m.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
        return round(total / 1e6, 3)

    # 1. RI-SpecAD v3 MobileNetV3 / ResNet18 / PatchCore WRN50 (truncated backbones)
    for name, arch in [
        ("RI_SpecAD_v3_MobileNetV3", "mobilenet_v3"),
        ("RI_SpecAD_v3_ResNet18", "resnet18"),
        ("Heavy_PatchCore_WRN50", "wide_resnet50"),
    ]:
        bb = BackboneExtractor(arch, device=device)
        bb_mb = serialized_mb([bb])
        bk_mb = round(float(bank_mb_map[name]), 4)
        results[name] = {
            "backbone_params_m": _param_m([bb]),
            "total_params_m": _param_m([bb]),
            "backbone_ckpt_mb": bb_mb,
            "bank_or_head_mb": bk_mb,
            "total_deploy_mb": round(bb_mb + bk_mb, 3),
            "notes": f"Truncated {arch} extractor up to target layer + FP32 L2 coreset bank",
        }
        release_cuda(bb)

    # 2. PaDiM ResNet18
    bb_padim = BackboneExtractor("resnet18", device=device)
    bb_mb = serialized_mb([bb_padim])
    bk_mb = round(float(bank_mb_map.get("PaDiM_ResNet18", 39.4531)), 4)
    results["PaDiM_ResNet18"] = {
        "backbone_params_m": _param_m([bb_padim]),
        "total_params_m": _param_m([bb_padim]),
        "backbone_ckpt_mb": bb_mb,
        "bank_or_head_mb": bk_mb,
        "total_deploy_mb": round(bb_mb + bk_mb, 3),
        "notes": "Truncated resnet18 + per-location Gaussian mean/cov (dim 100)",
    }
    release_cuda(bb_padim)

    # 3. SimpleNet WRN50 (report full official model + pruned-backbone equivalent)
    sn = SimpleNetWrapper(device)
    head_modules = [sn.preprocessing, sn.preadapt_aggregator, sn.pre_projection, sn.discriminator]
    full_modules = [sn.backbone] + head_modules
    head_only_mb = serialized_mb([sn.pre_projection, sn.discriminator])
    full_mb = serialized_mb(full_modules)

    bb_trunc = BackboneExtractor("wide_resnet50", device=device)
    trunc_mb = serialized_mb([bb_trunc]) + head_only_mb
    results["SimpleNet_WRN50"] = {
        "backbone_params_m": _param_m([sn.backbone]),
        "pruned_backbone_params_m": _param_m([bb_trunc]),
        "head_params_m": _param_m([sn.pre_projection, sn.discriminator]),
        "total_params_m": _param_m(full_modules),
        "total_params_pruned_m": round(_param_m([bb_trunc]) + _param_m([sn.pre_projection, sn.discriminator]), 3),
        "backbone_ckpt_mb": round(full_mb - head_only_mb, 3),
        "bank_or_head_mb": head_only_mb,
        "total_deploy_mb": full_mb,
        "total_deploy_pruned_mb": round(trunc_mb, 3),
        "notes": "Official torchvision WRN50 + Projection + Discriminator (pruned drops unused layer4/fc)",
    }
    release_cuda(sn, bb_trunc)

    # 4. EfficientAD-S
    teacher = get_pdn_small(384).to(device)
    student = get_pdn_small(768).to(device)
    ae = get_autoencoder(384).to(device)
    ea_mods = [teacher, student, ae]
    ea_mb = serialized_mb(ea_mods)
    results["EfficientAD_S"] = {
        "backbone_params_m": _param_m([teacher]),
        "student_ae_params_m": _param_m([student, ae]),
        "total_params_m": _param_m(ea_mods),
        "backbone_ckpt_mb": serialized_mb([teacher]),
        "bank_or_head_mb": serialized_mb([student, ae]),
        "total_deploy_mb": ea_mb,
        "notes": "PDN-Small teacher (384) + student (768) + autoencoder (384)",
    }
    release_cuda(teacher, student, ae)

    return results


def macro_avg(records: list[dict]) -> dict:
    return {m: round(float(np.mean([r[m] for r in records])), 2) for m in METRICS}


def run_wilcoxon(a_vals: list[float], b_vals: list[float]) -> dict:
    arr_a = np.asarray(a_vals, dtype=np.float64)
    arr_b = np.asarray(b_vals, dtype=np.float64)
    diff = arr_a - arr_b
    n_pos = int(np.sum(diff > 1e-9))
    n_neg = int(np.sum(diff < -1e-9))
    n_tie = int(len(diff) - n_pos - n_neg)
    if np.all(np.abs(diff) <= 1e-12):
        p_val = 1.0
    else:
        try:
            _, p_val = wilcoxon(arr_a, arr_b, zero_method="zsplit")
        except Exception:
            _, p_val = wilcoxon(arr_a, arr_b)
    return {
        "n": int(len(diff)),
        "mean_diff": round(float(np.mean(diff)), 2),
        "wins_a": n_pos,
        "losses_a": n_neg,
        "ties": n_tie,
        "p_value": float(p_val),
    }


def run_part_aggregate(device: torch.device) -> None:
    print("\n=== Part 4: Aggregating Stage 3 4-Dimensional Comparison & Parity Check ===", flush=True)

    # Load frozen v3 / v2 / pilot JSONs
    bench_v3 = json.loads((RESULTS_DIR / "full_benchmark_v3_overall24.json").read_text("utf-8"))
    rob_v3 = json.loads((RESULTS_DIR / "robustness_fewshot_latency_v3.json").read_text("utf-8"))
    rob_v2 = json.loads((RESULTS_DIR / "robustness_fewshot_latency_v2.json").read_text("utf-8"))
    pilot_v3 = json.loads((RESULTS_DIR / "pilot_modern_baselines_v3.json").read_text("utf-8"))

    # Load all cached Stage 3 runs and verify completeness
    sn_full, ea_full = {}, {}
    for ds, cat in OVERALL_24:
        k = cat_key(ds, cat)
        d_sn = valid_cached_json(cache_path(SN_FULL_CACHE, ds, cat))
        d_ea = valid_cached_json(cache_path(EA_FULL_CACHE, ds, cat))
        if d_sn is None:
            raise FileNotFoundError(f"Missing SimpleNet full cache for {k}")
        if d_ea is None:
            raise FileNotFoundError(f"Missing EfficientAD-S full cache for {k}")
        sn_full[k] = d_sn
        ea_full[k] = d_ea

    sn_4s, ea_4s = {}, {}
    for cat in MVTEC_CATS:
        d_sn4 = valid_cached_json(cache_path(SN_4SHOT_CACHE, "mvtec", cat))
        d_ea4 = valid_cached_json(cache_path(EA_4SHOT_CACHE, "mvtec", cat))
        if d_sn4 is None:
            raise FileNotFoundError(f"Missing SimpleNet 4-shot cache for mvtec/{cat}")
        if d_ea4 is None:
            raise FileNotFoundError(f"Missing EfficientAD-S 4-shot cache for mvtec/{cat}")
        sn_4s[cat] = d_sn4
        ea_4s[cat] = d_ea4

    # Parity check against 21_pilot_modern_baselines.py on bottle & grid
    pilot_parity = {}
    for cat in ["bottle", "grid"]:
        k = f"mvtec/{cat}"
        pilot_parity[k] = {
            "SimpleNet_diff": {
                m: round(abs(sn_full[k]["clean"][m] - pilot_v3["pilot_categories"][k]["SimpleNet_WRN50"]["final_ep160"][m]), 4)
                for m in METRICS
            },
            "EfficientAD_10k_diff": {
                m: round(abs(ea_full[k]["clean"][m] - pilot_v3["pilot_categories"][k]["EfficientAD_S"]["milestones"]["step_10000"][m]), 4)
                for m in METRICS
            },
        }

    # ----------------- Dimension 1: Clean Overall_24 & Subgroups -----------------
    groups = {
        "MVTec_15": [cat_key("mvtec", c) for c in MVTEC_CATS],
        "BTAD_3": [cat_key("btad", c) for c in BTAD_CATS],
        "MPDD_6": [cat_key("mpdd", c) for c in MPDD_CATS],
        "Overall_18": [cat_key(ds, c) for ds, c in OVERALL_18],
        "Overall_24": [cat_key(ds, c) for ds, c in OVERALL_24],
    }
    v3_models_dim1 = [
        "RI_SpecAD_v3_MobileNetV3",
        "Edge_Base_ResNet18",
        "RI_SpecAD_v3_ResNet18",
        "PaDiM_ResNet18",
        "Heavy_PatchCore_WRN50",
        "Heavy_RISpecAD_v3_WRN50",
    ]
    dim1_summary = {}
    for gname, keys in groups.items():
        dim1_summary[gname] = {}
        for m in v3_models_dim1:
            dim1_summary[gname][m] = macro_avg([bench_v3["per_category"][k]["metrics"][m] for k in keys])
        dim1_summary[gname]["SimpleNet_WRN50"] = macro_avg([sn_full[k]["clean"] for k in keys])
        dim1_summary[gname]["EfficientAD_S"] = macro_avg([ea_full[k]["clean"] for k in keys])

    # Wilcoxon on Overall_24 Clean
    all24_keys = groups["Overall_24"]
    dim1_wilcoxon = {}
    for base_name, base_map in [("SimpleNet_WRN50", sn_full), ("EfficientAD_S", ea_full)]:
        dim1_wilcoxon[f"RI_SpecAD_v3_ResNet18_vs_{base_name}"] = {
            met: run_wilcoxon(
                [bench_v3["per_category"][k]["metrics"]["RI_SpecAD_v3_ResNet18"][met] for k in all24_keys],
                [base_map[k]["clean"][met] for k in all24_keys],
            )
            for met in ["image_auroc", "aupro_30", "pixel_auroc", "pixel_ap"]
        }

    # ----------------- Dimension 2: Optical Degradations (Overall_18) -----------------
    o18_keys = groups["Overall_18"]
    all_conds = ["clean"] + DEGRADATIONS
    v3_rob_models = [
        "Edge_Base_ResNet18",
        "RI_SpecAD_v3_ResNet18",
        "RI_SpecAD_v3_ResNet18_RotAug",
        "Heavy_PatchCore_WRN50",
    ]
    dim2_summary = {cond: {} for cond in all_conds}
    for cond in all_conds:
        for m in v3_rob_models:
            dim2_summary[cond][m] = macro_avg(
                [rob_v3["per_category_robustness"][k]["conditions"][cond][m] for k in o18_keys]
            )
        dim2_summary[cond]["SimpleNet_WRN50"] = macro_avg(
            [sn_full[k]["degradations"][cond] for k in o18_keys]
        )
        dim2_summary[cond]["EfficientAD_S"] = macro_avg(
            [ea_full[k]["degradations"][cond] for k in o18_keys]
        )

    dim2_wilcoxon = {}
    for cond in DEGRADATIONS:
        v3_m = "RI_SpecAD_v3_ResNet18_RotAug" if cond == "inplane_rot90" else "RI_SpecAD_v3_ResNet18"
        for base_name, base_map in [("SimpleNet_WRN50", sn_full), ("EfficientAD_S", ea_full)]:
            dim2_wilcoxon[f"{cond}__{v3_m}_vs_{base_name}"] = {
                met: run_wilcoxon(
                    [rob_v3["per_category_robustness"][k]["conditions"][cond][v3_m][met] for k in o18_keys],
                    [base_map[k]["degradations"][cond][met] for k in o18_keys],
                )
                for met in ["image_auroc", "aupro_30"]
            }

    # ----------------- Dimension 3: MVTec-15 4-Shot (Exact seed=42 Split) -----------------
    # Per-category v3 few-shot uses order: [i_auc, p_auc, p_ap, aupro], index 0 == seed 42
    def _arr_to_dict(vals: list[float]) -> dict:
        return {"image_auroc": float(vals[0]), "pixel_auroc": float(vals[1]), "pixel_ap": float(vals[2]), "aupro_30": float(vals[3])}

    dim3_per_cat = {}
    fs_buckets = {
        "Edge_Base_ResNet18": [],
        "RI_SpecAD_v3_ResNet18": [],
        "RI_SpecAD_v3_ResNet18_RotAug": [],
        "SimpleNet_WRN50": [],
        "EfficientAD_S": [],
    }
    for cat in MVTEC_CATS:
        eb4 = _arr_to_dict(rob_v2["per_category_fewshot"][cat]["fewshot"]["4-shot"]["Edge_Base_ResNet18"][0])
        v3_4 = _arr_to_dict(rob_v3["per_category_fewshot_v3"][cat]["fewshot"]["4-shot"]["RI_SpecAD_v3_ResNet18"][0])
        v3_rot4 = _arr_to_dict(rob_v3["per_category_fewshot_v3"][cat]["fewshot"]["4-shot"]["RI_SpecAD_v3_ResNet18_RotAug"][0])
        sn4 = sn_4s[cat]["clean"]
        ea4 = ea_4s[cat]["clean"]
        dim3_per_cat[cat] = {
            "Edge_Base_ResNet18": eb4,
            "RI_SpecAD_v3_ResNet18": v3_4,
            "RI_SpecAD_v3_ResNet18_RotAug": v3_rot4,
            "SimpleNet_WRN50": sn4,
            "EfficientAD_S": ea4,
        }
        fs_buckets["Edge_Base_ResNet18"].append(eb4)
        fs_buckets["RI_SpecAD_v3_ResNet18"].append(v3_4)
        fs_buckets["RI_SpecAD_v3_ResNet18_RotAug"].append(v3_rot4)
        fs_buckets["SimpleNet_WRN50"].append(sn4)
        fs_buckets["EfficientAD_S"].append(ea4)

    dim3_summary = {m: macro_avg(v) for m, v in fs_buckets.items()}
    dim3_wilcoxon = {}
    for v3_m in ["RI_SpecAD_v3_ResNet18", "RI_SpecAD_v3_ResNet18_RotAug"]:
        for base_m in ["SimpleNet_WRN50", "EfficientAD_S"]:
            dim3_wilcoxon[f"{v3_m}_vs_{base_m}"] = {
                met: run_wilcoxon(
                    [r[met] for r in fs_buckets[v3_m]],
                    [r[met] for r in fs_buckets[base_m]],
                )
                for met in ["image_auroc", "aupro_30", "pixel_auroc", "pixel_ap"]
            }

    # ----------------- Dimension 4: Build Time, VRAM, Footprints & Latency -----------------
    build_times = measure_rispecad_and_patchcore_build_times(device)
    bank_mb_map = {
        k: float(v["bank_mb"])
        for k, v in rob_v3["idle_latency_benchmark"]["models"].items()
    }
    bank_mb_map["PaDiM_ResNet18"] = 39.4531
    footprints = audit_deployment_footprints(device, bank_mb_map)

    sn_train_times_24 = [sn_full[k]["train_sec"] for k in all24_keys]
    ea_train_times_24 = [ea_full[k]["train_sec"] for k in all24_keys]
    sn_vram_24 = [sn_full[k]["peak_vram_mb"] for k in all24_keys]
    ea_vram_24 = [ea_full[k]["peak_vram_mb"] for k in all24_keys]

    lat_v3 = rob_v3["idle_latency_benchmark"]["models"]
    lat_mb = pilot_v3["idle_latency"]

    dim4_efficiency = {
        "RI_SpecAD_v3_MobileNetV3": {
            "build_sec_bottle_grid_mean": build_times["RI_SpecAD_v3_MobileNetV3"]["mean_build_sec"],
            "peak_vram_mb": max(build_times["RI_SpecAD_v3_MobileNetV3"]["mvtec/bottle"]["peak_vram_mb"], build_times["RI_SpecAD_v3_MobileNetV3"]["mvtec/grid"]["peak_vram_mb"]),
            "latency": lat_v3["RI_SpecAD_v3_MobileNetV3"],
            "footprint": footprints["RI_SpecAD_v3_MobileNetV3"],
        },
        "RI_SpecAD_v3_ResNet18": {
            "build_sec_bottle_grid_mean": build_times["RI_SpecAD_v3_ResNet18"]["mean_build_sec"],
            "peak_vram_mb": max(build_times["RI_SpecAD_v3_ResNet18"]["mvtec/bottle"]["peak_vram_mb"], build_times["RI_SpecAD_v3_ResNet18"]["mvtec/grid"]["peak_vram_mb"]),
            "latency": lat_v3["RI_SpecAD_v3_ResNet18"],
            "footprint": footprints["RI_SpecAD_v3_ResNet18"],
        },
        "PaDiM_ResNet18": {
            "footprint": footprints["PaDiM_ResNet18"],
        },
        "Heavy_PatchCore_WRN50": {
            "build_sec_bottle_grid_mean": build_times["Heavy_PatchCore_WRN50"]["mean_build_sec"],
            "peak_vram_mb": max(build_times["Heavy_PatchCore_WRN50"]["mvtec/bottle"]["peak_vram_mb"], build_times["Heavy_PatchCore_WRN50"]["mvtec/grid"]["peak_vram_mb"]),
            "latency": lat_v3["Heavy_PatchCore_WRN50"],
            "footprint": footprints["Heavy_PatchCore_WRN50"],
        },
        "SimpleNet_WRN50": {
            "train_sec_mean_24": round(float(np.mean(sn_train_times_24)), 2),
            "train_sec_total_24": round(float(np.sum(sn_train_times_24)), 2),
            "train_sec_4shot_mean_15": round(float(np.mean([sn_4s[c]["train_sec"] for c in MVTEC_CATS])), 2),
            "peak_vram_max_mb": round(float(max(sn_vram_24)), 1),
            "latency": lat_mb["SimpleNet_WRN50"],
            "footprint": footprints["SimpleNet_WRN50"],
        },
        "EfficientAD_S": {
            "train_sec_mean_24": round(float(np.mean(ea_train_times_24)), 2),
            "train_sec_total_24": round(float(np.sum(ea_train_times_24)), 2),
            "train_sec_4shot_mean_15": round(float(np.mean([ea_4s[c]["train_sec"] for c in MVTEC_CATS])), 2),
            "peak_vram_max_mb": round(float(max(ea_vram_24)), 1),
            "latency": lat_mb["EfficientAD_S"],
            "footprint": footprints["EfficientAD_S"],
            "pilot_10k_vs_20k_record": {
                f"mvtec/{cat}": {
                    "step_10000": pilot_v3["pilot_categories"][f"mvtec/{cat}"]["EfficientAD_S"]["milestones"]["step_10000"],
                    "step_20000": pilot_v3["pilot_categories"][f"mvtec/{cat}"]["EfficientAD_S"]["milestones"]["step_20000"],
                }
                for cat in ["bottle", "grid"]
            },
        },
    }

    payload = {
        "experiment": "Stage 3: 4-Dimensional Comparison vs Modern Baselines (SimpleNet CVPR23 & EfficientAD-S WACV24)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "pytorch_version": torch.__version__,
        "img_size": IMG_SIZE,
        "preprocessing": "BILINEAR 256x256, zero CenterCrop",
        "metrics_protocol": "exact_auroc_np + exact_pixel_metrics_gpu + ri_specad.compute_aupro_30()",
        "baseline_spec": {
            "SimpleNet_WRN50": "DonaldRR/SimpleNet WRN50 layer2+layer3 1536-d, 160 epochs (40x4), bfloat16 AMP on frozen WRN50 patch cache",
            "EfficientAD_S": "nelson1425/EfficientAD PDN-Small teacher+student+AE, unified 10,000 steps (StepLR 70k), bfloat16 AMP + fast_color_jitter; 10k vs 20k convergence verified in pilot",
        },
        "pilot_parity_check": pilot_parity,
        "dimension1_clean_overall24": dim1_summary,
        "dimension1_wilcoxon_24": dim1_wilcoxon,
        "dimension2_optical_degradation_18": dim2_summary,
        "dimension2_wilcoxon_18": dim2_wilcoxon,
        "dimension3_fewshot_4shot_mvtec15": dim3_summary,
        "dimension3_wilcoxon_4shot": dim3_wilcoxon,
        "dimension3_per_category_4shot": dim3_per_cat,
        "dimension4_efficiency_and_footprint": dim4_efficiency,
        "rispecad_build_times_raw": build_times,
        "per_category_full_simplenet": sn_full,
        "per_category_full_efficientad_s": ea_full,
        "per_category_4shot_simplenet": sn_4s,
        "per_category_4shot_efficientad_s": ea_4s,
    }
    payload["has_nan_or_inf"] = check_nan_inf(payload)
    atomic_write_json(OUT_JSON, payload)
    print(f"\nSaved Stage 3 unified JSON to {OUT_JSON}", flush=True)
    print(f"has_nan_or_inf = {payload['has_nan_or_inf']}", flush=True)
    print("Pilot parity diffs:", json.dumps(pilot_parity), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Stage 3 Modern Baselines 4-Dim Benchmark")
    parser.add_argument(
        "--part",
        choices=["simplenet", "efficientad_full", "efficientad_4shot", "aggregate", "all"],
        default="all",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__}", flush=True)

    if args.part in ("simplenet", "all"):
        run_part_simplenet(device)
    if args.part in ("efficientad_full", "all"):
        run_part_efficientad_full(device)
    if args.part in ("efficientad_4shot", "all"):
        run_part_efficientad_4shot(device)
    if args.part in ("aggregate", "all"):
        run_part_aggregate(device)


if __name__ == "__main__":
    main()
