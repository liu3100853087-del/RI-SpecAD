from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    extract_optical_minimal_enphot,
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
RESULTS_DIR = ROOT / "05_实验结果"
BENCH_V3_JSON = RESULTS_DIR / "full_benchmark_v3_overall24.json"
ROB_V3_JSON = RESULTS_DIR / "robustness_fewshot_latency_v3.json"
DIAG_V3_JSON = RESULTS_DIR / "diagnostic_4item_audit_v3.json"
OUT_JSON = RESULTS_DIR / "pilot_v4_mechanisms_abc.json"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
MVTEC_CATS = MVTEC_TEXTURES + MVTEC_OBJECTS
BTAD_CATS = ["01", "02", "03"]
MPDD_CATS = [
    "bracket_black", "bracket_brown", "bracket_white",
    "connector", "metal_plate", "tubes",
]

OVERALL_18 = [("mvtec", c) for c in MVTEC_CATS] + [("btad", c) for c in BTAD_CATS]
OVERALL_24 = OVERALL_18 + [("mpdd", c) for c in MPDD_CATS]
CONDS_C = ["clean", "specular_glare", "defocus_blur", "sensor_noise"]
GAMMA_ENPHOT = 4.0
ALPHA_V3_MODE = "coh_h2_060"
METRICS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]


def _to_np(arr) -> np.ndarray:
    return arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return bool(np.isnan(obj) or np.isinf(obj))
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
def coreset_with_indices(
    feat_grid: torch.Tensor,
    target_n: int = 2048,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    max_pool: int = 24000,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    n_img, c_dim, gh, gw = feat_grid.shape
    n_tot = n_img * gh * gw
    if n_tot <= max_pool:
        flat_idx = None
        pool = feat_grid.permute(0, 2, 3, 1).reshape(n_tot, c_dim).to(device)
    else:
        g_cpu = torch.Generator(device="cpu").manual_seed(seed)
        flat_idx = torch.randperm(n_tot, generator=g_cpu)[:max_pool]
        b_idx = flat_idx // (gh * gw)
        rem = flat_idx % (gh * gw)
        y_idx = rem // gw
        x_idx = rem % gw
        src = feat_grid if feat_grid.device.type == "cpu" else feat_grid.cpu()
        pool = src[b_idx, :, y_idx, x_idx].to(device)

    m = pool.shape[0]
    if m <= target_n:
        sel = torch.arange(m, device=device, dtype=torch.long)
        return pool, flat_idx, sel.cpu()

    g = torch.Generator(device=pool.device).manual_seed(seed)
    p_dim = min(64, pool.shape[1])
    proj = torch.randn(pool.shape[1], p_dim, generator=g, device=pool.device) / np.sqrt(p_dim)
    p_proj = pool @ proj
    idx0 = int(torch.randint(0, m, (1,), generator=g, device=pool.device).item())
    selected = [idx0]
    min_dist = torch.cdist(p_proj, p_proj[idx0:idx0 + 1]).squeeze(1)
    for _ in range(target_n - 1):
        nxt = int(torch.argmax(min_dist).item())
        selected.append(nxt)
        d_new = torch.cdist(p_proj, p_proj[nxt:nxt + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d_new)
    sel_t = torch.tensor(selected, device=pool.device, dtype=torch.long)
    return pool[sel_t], flat_idx, sel_t.cpu()


@torch.no_grad()
def gather_locked_coreset(
    feat_grid: torch.Tensor,
    flat_idx: torch.Tensor | None,
    selected_idx: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    n_img, c_dim, gh, gw = feat_grid.shape
    if flat_idx is None:
        pool = feat_grid.permute(0, 2, 3, 1).reshape(n_img * gh * gw, c_dim).to(device)
    else:
        b_idx = flat_idx // (gh * gw)
        rem = flat_idx % (gh * gw)
        y_idx = rem // gw
        x_idx = rem % gw
        src = feat_grid if feat_grid.device.type == "cpu" else feat_grid.cpu()
        pool = src[b_idx, :, y_idx, x_idx].to(device)
    return pool[selected_idx.to(device)]


@torch.no_grad()
def score_images_with_raw32(
    test_feats: torch.Tensor, bank: torch.Tensor, device: torch.device, batch_size: int = 16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of ri_specad.score_images, also returning 32x32 raw distance maps D(y,x)."""
    blur_k = _gaussian_kernel2d(15, 4.0, device)
    maps_sm, maps_32, img_scores = [], [], []
    bank_t = bank.t().contiguous()
    bank_norm2 = (bank ** 2).sum(dim=1).unsqueeze(0)
    for i in range(0, len(test_feats), batch_size):
        fb = test_feats[i:i + batch_size].to(device)
        b, d, gh, gw = fb.shape
        flat = fb.permute(0, 2, 3, 1).reshape(-1, d)
        f_norm2 = (flat ** 2).sum(dim=1, keepdim=True)
        dist2 = torch.clamp(f_norm2 + bank_norm2 - 2.0 * (flat @ bank_t), min=0.0)
        min_d = torch.sqrt(dist2.min(dim=1).values).view(b, 1, gh, gw)
        up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).squeeze(1)
        img_s = sm.flatten(1).max(dim=1).values
        maps_sm.append(sm.cpu().numpy())
        maps_32.append(min_d.squeeze(1).cpu().numpy())
        img_scores.append(img_s.cpu().numpy())
    return (
        np.concatenate(img_scores, axis=0),
        np.concatenate(maps_sm, axis=0),
        np.concatenate(maps_32, axis=0),
    )


def eval_metrics_full(img_s: np.ndarray, maps: np.ndarray, masks: np.ndarray, lb: np.ndarray, device: torch.device) -> dict:
    iauc = exact_auroc_np(lb, img_s) * 100.0
    pauc, pap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    return {
        "image_auroc": round(float(iauc), 2),
        "pixel_auroc": round(float(pauc * 100.0), 2),
        "pixel_ap": round(float(pap * 100.0), 2),
        "aupro_30": round(float(aupro), 2),
    }


def macro_avg(dicts: list[dict]) -> dict:
    return {m: round(float(np.mean([d[m] for d in dicts])), 2) for m in METRICS}


# ---------------------------------------------------------------------------
# Pass 1: Mechanism A (Manifold-Anchored Coreset) + Mechanism C (Single-Img Floor)
# ---------------------------------------------------------------------------
def run_mechanisms_a_and_c(device: torch.device) -> tuple[dict, dict, float]:
    print("\n=== Running Mechanism A (Overall_18) & Mechanism C (MVTec-15) ===", flush=True)
    rob_v3 = json.loads(ROB_V3_JSON.read_text("utf-8"))["per_category_robustness"]
    bb_r18 = BackboneExtractor("resnet18", device)

    mech_a_per_cat = {}
    mvtec_scores_raw32 = {}  # cat -> cond -> dict(lb, sm_max, d32)
    max_parity_diff = 0.0

    for ds, cat in OVERALL_18:
        ck = f"{ds}/{cat}"
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        lb_np = _to_np(lb)
        mk_np = _to_np(mk)

        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(
                x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
            ),
            tr, device,
        )
        sp_tr = batched_extract(bb_r18, tr, device)
        s_sp, h_intra, alpha_c = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V3_MODE)
        comb_tr = combine_spatial_optical(sp_tr, opt_tr, alpha_c)

        bank_eb, flat_eb, sel_eb = coreset_with_indices(sp_tr, target_n=2048, seed=42, device=device)
        bank_v3_indep = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)
        bank_v3_anchorA = gather_locked_coreset(comb_tr, flat_eb, sel_eb, device=device)

        mech_a_per_cat[ck] = {"alpha_v3_r18": round(float(alpha_c), 5), "conditions": {}}
        if ds == "mvtec":
            mvtec_scores_raw32[cat] = {}

        conds_to_run = CONDS_C if ds == "mvtec" else ["clean", "sensor_noise"]
        for cond in conds_to_run:
            te_d, mk_d = apply_optical_degradation(te, mk_np, cond, device)
            sp_te = batched_extract(bb_r18, te_d, device)
            opt_te = batched_extract(
                lambda x: extract_optical_minimal_enphot(
                    x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
                ),
                te_d, device,
            )
            comb_te = combine_spatial_optical(sp_te, opt_te, alpha_c)

            # Evaluate v3_IndepCoreset (also capture raw D_32 & sm_max for Mechanism C)
            s_v3, m_v3, d32_v3 = score_images_with_raw32(comb_te, bank_v3_indep, device)
            if ds == "mvtec":
                mvtec_scores_raw32[cat][cond] = {
                    "lb": lb_np.copy(),
                    "sm_max": s_v3.copy(),
                    "d32": d32_v3.copy(),
                    "sm_maps_q50": np.percentile(m_v3.reshape(len(m_v3), -1), 50.0, axis=1).copy(),
                }
            if cond in ("clean", "sensor_noise"):
                eb_s, eb_m = score_images(sp_te, bank_eb, device)
                a_s, a_m = score_images(comb_te, bank_v3_anchorA, device)
                eb_met = eval_metrics_full(eb_s, eb_m, mk_d, lb_np, device)
                v3_met = eval_metrics_full(s_v3, m_v3, mk_d, lb_np, device)
                a_met = eval_metrics_full(a_s, a_m, mk_d, lb_np, device)
                mech_a_per_cat[ck]["conditions"][cond] = {
                    "Edge_Base_R18": eb_met,
                    "RI_SpecAD_v3_IndepCoreset": v3_met,
                    "MechA_ManifoldAnchor_v3": a_met,
                }
                max_parity_diff = max(
                    max_parity_diff,
                    round(abs(v3_met["image_auroc"] - rob_v3[ck]["conditions"][cond]["RI_SpecAD_v3_ResNet18"]["image_auroc"]), 3),
                )
                del eb_s, eb_m, a_s, a_m

            del te_d, mk_d, sp_te, opt_te, comb_te, s_v3, m_v3, d32_v3

        if cond in ("clean", "sensor_noise") and ds == "mvtec":
            pass
        print(
            f"  [Pass1 {ck:13s}] Clean EB={mech_a_per_cat[ck]['conditions']['clean']['Edge_Base_R18']['image_auroc']:5.2f} "
            f"v3={mech_a_per_cat[ck]['conditions']['clean']['RI_SpecAD_v3_IndepCoreset']['image_auroc']:5.2f} "
            f"AnchorA={mech_a_per_cat[ck]['conditions']['clean']['MechA_ManifoldAnchor_v3']['image_auroc']:5.2f} | "
            f"Noise EB={mech_a_per_cat[ck]['conditions']['sensor_noise']['Edge_Base_R18']['image_auroc']:5.2f} "
            f"v3={mech_a_per_cat[ck]['conditions']['sensor_noise']['RI_SpecAD_v3_IndepCoreset']['image_auroc']:5.2f} "
            f"AnchorA={mech_a_per_cat[ck]['conditions']['sensor_noise']['MechA_ManifoldAnchor_v3']['image_auroc']:5.2f}",
            flush=True,
        )
        del tr, te, mk, lb, opt_tr, sp_tr, comb_tr, bank_eb, flat_eb, sel_eb, bank_v3_indep, bank_v3_anchorA
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del bb_r18
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Summarize Mechanism A across Overall_18, MVTec_15, Textures_5, BTAD_3
    groups_a = {
        "Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_15": [f"mvtec/{c}" for c in MVTEC_CATS],
        "BTAD_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in OVERALL_18],
    }
    mech_a_summary = {}
    for gname, keys in groups_a.items():
        mech_a_summary[gname] = {}
        for cond in ["clean", "sensor_noise"]:
            mech_a_summary[gname][cond] = {
                m: macro_avg([mech_a_per_cat[k]["conditions"][cond][m] for k in keys])
                for m in ["Edge_Base_R18", "RI_SpecAD_v3_IndepCoreset", "MechA_ManifoldAnchor_v3"]
            }

    # Summarize Mechanism C on MVTec-15 across Clean / Glare / Defocus / Noise
    eps = 1e-6

    def _calc_score_variant(pack: dict, mode: str) -> np.ndarray:
        sm_max = pack["sm_max"]
        d32 = pack["d32"].reshape(len(sm_max), -1)
        d32_max = d32.max(axis=1)
        q25 = np.percentile(d32, 25.0, axis=1)
        q50 = np.percentile(d32, 50.0, axis=1)
        if mode == "baseline_max_sm":
            return sm_max
        if mode == "raw32_max":
            return d32_max
        if mode == "raw32_sub_p25":
            return d32_max - q25
        if mode == "raw32_sub_p50":
            return d32_max - q50
        if mode == "raw32_div_p25":
            return d32_max / (q25 + eps)
        if mode == "raw32_div_p50":
            return d32_max / (q50 + eps)
        if mode == "sm_sub_d32p25":
            return sm_max - q25
        if mode == "sm_sub_d32p50":
            return sm_max - q50
        if mode == "sm_div_d32p25":
            return sm_max / (q25 + eps)
        if mode == "sm_div_d32p50":
            return sm_max / (q50 + eps)
        if mode == "sm_div_smp50":
            return sm_max / (pack["sm_maps_q50"] + eps)
        raise ValueError(mode)

    c_modes = [
        "baseline_max_sm",
        "raw32_max",
        "raw32_sub_p25",
        "raw32_sub_p50",
        "raw32_div_p25",
        "raw32_div_p50",
        "sm_sub_d32p25",
        "sm_sub_d32p50",
        "sm_div_d32p25",
        "sm_div_d32p50",
        "sm_div_smp50",
    ]
    mech_c_summary = {}
    for mode in c_modes:
        per_cond_stats = {cond: [] for cond in CONDS_C}
        for cat in MVTEC_CATS:
            lb_c = mvtec_scores_raw32[cat]["clean"]["lb"]
            sc_clean = _calc_score_variant(mvtec_scores_raw32[cat]["clean"], mode)
            tc = float(np.percentile(sc_clean[lb_c == 0], 95.0))
            clean_norm_mean = float(np.mean(sc_clean[lb_c == 0]))
            for cond in CONDS_C:
                pack = mvtec_scores_raw32[cat][cond]
                sc = _calc_score_variant(pack, mode)
                lb_cur = pack["lb"]
                fpr = float(np.mean(sc[lb_cur == 0] > tc) * 100.0)
                fnr = float(np.mean(sc[lb_cur == 1] <= tc) * 100.0)
                iauc = float(exact_auroc_np(lb_cur, sc) * 100.0)
                ratio = float(np.mean(sc[lb_cur == 0]) / max(1e-12, clean_norm_mean))
                per_cond_stats[cond].append({
                    "fpr": fpr,
                    "fnr": fnr,
                    "iauc": iauc,
                    "norm_ratio": ratio,
                })
        mech_c_summary[mode] = {
            cond: {
                "mean_fpr_pct": round(float(np.mean([r["fpr"] for r in per_cond_stats[cond]])), 2),
                "max_fpr_pct": round(float(np.max([r["fpr"] for r in per_cond_stats[cond]])), 2),
                "cats_fpr_ge_20pct": int(sum(1 for r in per_cond_stats[cond] if r["fpr"] >= 20.0)),
                "mean_fnr_pct": round(float(np.mean([r["fnr"] for r in per_cond_stats[cond]])), 2),
                "mean_image_auroc": round(float(np.mean([r["iauc"] for r in per_cond_stats[cond]])), 2),
                "mean_norm_ratio_vs_clean": round(float(np.mean([r["norm_ratio"] for r in per_cond_stats[cond]])), 3),
            }
            for cond in CONDS_C
        }

    return {
        "summary": mech_a_summary,
        "spotlight_categories": {
            k: mech_a_per_cat[k] for k in ["btad/03", "mvtec/pill", "mvtec/grid", "mvtec/metal_nut", "mvtec/zipper", "btad/02"]
        },
        "per_category_18": mech_a_per_cat,
    }, mech_c_summary, max_parity_diff


# ---------------------------------------------------------------------------
# Pass 2: Mechanism B (ResNet-18 Conv2d padding_mode='reflect', 256x256 No Crop)
# ---------------------------------------------------------------------------
def switch_conv2d_reflect(module: nn.Module) -> int:
    cnt = 0
    for m in module.modules():
        if isinstance(m, nn.Conv2d) and any(p > 0 for p in m.padding):
            m.padding_mode = "reflect"
            cnt += 1
    return cnt


def run_mechanism_b(device: torch.device) -> dict:
    print("\n=== Running Mechanism B: ResNet-18 Conv2d padding_mode='reflect' (Overall_24 Clean + grid Noise) ===", flush=True)
    bench_v3 = json.loads(BENCH_V3_JSON.read_text("utf-8"))["per_category"]
    diag_v3 = json.loads(DIAG_V3_JSON.read_text("utf-8"))

    bb_ref = BackboneExtractor("resnet18", device)
    n_ref_convs = switch_conv2d_reflect(bb_ref)

    per_cat_24 = {}
    grid_reflect_detail = {}

    for ds, cat in OVERALL_24:
        ck = f"{ds}/{cat}"
        tr, te, mk, lb, sub = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        lb_np = _to_np(lb)
        mk_np = _to_np(mk)

        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(
                x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
            ),
            tr, device,
        )
        sp_tr = batched_extract(bb_ref, tr, device)
        s_sp, h_intra, alpha_c = compute_adaptive_alpha_details(sp_tr, mode=ALPHA_V3_MODE)
        comb_tr = combine_spatial_optical(sp_tr, opt_tr, alpha_c)

        bank_eb = sample_patches_and_coreset(sp_tr, target_n=2048, seed=42, device=device)
        bank_v3 = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)

        conds = ["clean", "sensor_noise"] if ck == "mvtec/grid" else ["clean"]
        cat_res = {"S_sp_r18_reflect": round(float(s_sp), 5), "H_intra_r18_reflect": round(float(h_intra), 5), "alpha_reflect": round(float(alpha_c), 5)}

        for cond in conds:
            te_d, mk_d = apply_optical_degradation(te, mk_np, cond, device)
            sp_te = batched_extract(bb_ref, te_d, device)
            opt_te = batched_extract(
                lambda x: extract_optical_minimal_enphot(
                    x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)
                ),
                te_d, device,
            )
            comb_te = combine_spatial_optical(sp_te, opt_te, alpha_c)

            eb_s, eb_m = score_images(sp_te, bank_eb, device)
            v3_s, v3_m = score_images(comb_te, bank_v3, device)
            eb_met = eval_metrics_full(eb_s, eb_m, mk_d, lb_np, device)
            v3_met = eval_metrics_full(v3_s, v3_m, mk_d, lb_np, device)

            if cond == "clean":
                cat_res["Edge_Base_Reflect"] = eb_met
                cat_res["RI_SpecAD_v3_Reflect"] = v3_met
                cat_res["Edge_Base_Zeros_ref"] = bench_v3[ck]["metrics"]["Edge_Base_ResNet18"]
                cat_res["RI_SpecAD_v3_Zeros_ref"] = bench_v3[ck]["metrics"]["RI_SpecAD_v3_ResNet18"]

            if ck == "mvtec/grid":
                norm_idx = np.where(lb_np == 0)[0]
                anom_idx = np.where(lb_np == 1)[0]
                sub_arr = np.array(sub)
                g_cond = {}
                for mname, sc_arr, map_arr, met_dict in [
                    ("Edge_Base_Reflect", eb_s, eb_m, eb_met),
                    ("RI_SpecAD_v3_Reflect", v3_s, v3_m, v3_met),
                ]:
                    sub_aucs = {}
                    for st in sorted(set(sub)):
                        if st == "good":
                            continue
                        st_idx = np.where(sub_arr == st)[0]
                        comb_idx = np.concatenate([norm_idx, st_idx])
                        sub_aucs[st] = round(float(exact_auroc_np(lb_np[comb_idx], sc_arr[comb_idx]) * 100.0), 2)

                    entry = {
                        "metrics": met_dict,
                        "normal_median": round(float(np.median(sc_arr[norm_idx])), 5),
                        "normal_max": round(float(np.max(sc_arr[norm_idx])), 5),
                        "anom_median": round(float(np.median(sc_arr[anom_idx])), 5),
                        "per_subtype_I_AUROC": sub_aucs,
                    }
                    if cond == "clean":
                        top5_norm = norm_idx[np.argsort(sc_arr[norm_idx])[::-1][:5]]
                        peaks = []
                        for idx_val in top5_norm:
                            amap = map_arr[int(idx_val)]
                            py, px = divmod(int(np.argmax(amap)), IMG_SIZE)
                            ed = min(py, IMG_SIZE - 1 - py, px, IMG_SIZE - 1 - px)
                            peaks.append({
                                "test_idx": int(idx_val),
                                "score": round(float(sc_arr[int(idx_val)]), 5),
                                "peak_yx": [int(py), int(px)],
                                "edge_dist_px": int(ed),
                                "is_border_lt16px": bool(ed < 16),
                            })
                        entry["top5_highest_normal_clean"] = peaks
                        entry["border_locked_top5_count"] = int(sum(1 for p in peaks if p["is_border_lt16px"]))
                    g_cond[mname] = entry
                grid_reflect_detail[cond] = g_cond

            del te_d, mk_d, sp_te, opt_te, comb_te, eb_s, eb_m, v3_s, v3_m

        per_cat_24[ck] = cat_res
        print(
            f"  [Reflect {ck:18s}] EB: {cat_res['Edge_Base_Zeros_ref']['image_auroc']:5.2f}->{cat_res['Edge_Base_Reflect']['image_auroc']:5.2f} | "
            f"v3: {cat_res['RI_SpecAD_v3_Zeros_ref']['image_auroc']:5.2f}->{cat_res['RI_SpecAD_v3_Reflect']['image_auroc']:5.2f} "
            f"(PRO {cat_res['RI_SpecAD_v3_Zeros_ref']['aupro_30']:5.2f}->{cat_res['RI_SpecAD_v3_Reflect']['aupro_30']:5.2f})",
            flush=True,
        )
        del tr, te, mk, lb, opt_tr, sp_tr, comb_tr, bank_eb, bank_v3
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del bb_ref
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    groups_b = {
        "Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_15": [f"mvtec/{c}" for c in MVTEC_CATS],
        "BTAD_3": [f"btad/{c}" for c in BTAD_CATS],
        "MPDD_6": [f"mpdd/{c}" for c in MPDD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in OVERALL_18],
        "Overall_24": [f"{ds}/{c}" for ds, c in OVERALL_24],
    }
    summary_b = {}
    for gname, keys in groups_b.items():
        summary_b[gname] = {
            m: macro_avg([per_cat_24[k][m] for k in keys])
            for m in ["Edge_Base_Zeros_ref", "Edge_Base_Reflect", "RI_SpecAD_v3_Zeros_ref", "RI_SpecAD_v3_Reflect"]
        }

    # Include zeros grid reference from diagnostic_4item_audit_v3.json for immediate comparison
    zeros_grid_ref = diag_v3["item3_mvtec_grid_paradox"]["models"]
    return {
        "n_conv2d_switched_to_reflect": n_ref_convs,
        "summary_clean_groups": summary_b,
        "mvtec_grid_comparison": {
            "zeros_ref": {
                m: {
                    cond: {
                        "overall_I_AUROC": zeros_grid_ref[m][cond]["overall_I_AUROC"],
                        "per_subtype_AUROC": {k: v["I_AUROC"] for k, v in zeros_grid_ref[m][cond]["per_subtype_AUROC"].items()},
                        **({"top5_highest_normal_clean": zeros_grid_ref[m][cond]["top5_highest_normal_clean"]} if cond == "clean" else {}),
                    }
                    for cond in ["clean", "sensor_noise"]
                }
                for m in ["Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18"]
            },
            "reflect": grid_reflect_detail,
        },
        "per_category_24": per_cat_24,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__}", flush=True)

    mech_a, mech_c, parity_diff = run_mechanisms_a_and_c(device)
    mech_b = run_mechanism_b(device)

    payload = {
        "experiment": "Pilot Verification of 3 First-Principles Mechanisms (A: Manifold-Anchored Coreset, B: Reflect Conv2d Padding, C: Single-Img Floor Calibration)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "parity_diff_vs_v3_frozen": round(parity_diff, 4),
        "elapsed_sec": round(time.time() - t0, 2),
        "mechanism_A_manifold_anchored_coreset": mech_a,
        "mechanism_B_reflect_padding": mech_b,
        "mechanism_C_single_image_floor_mvtec15": mech_c,
    }
    payload["has_nan_or_inf"] = check_nan_inf(payload)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDone in {payload['elapsed_sec']}s | parity_diff={parity_diff} | has_nan_or_inf={payload['has_nan_or_inf']}", flush=True)
    print("\n--- MECHANISM A SUMMARY ---")
    print(json.dumps(mech_a["summary"], indent=2))
    print("\n--- MECHANISM B CLEAN SUMMARY ---")
    print(json.dumps(mech_b["summary_clean_groups"], indent=2))
    print("\n--- MECHANISM B GRID PARADOX COMPARISON ---")
    print(json.dumps(mech_b["mvtec_grid_comparison"], indent=2))
    print("\n--- MECHANISM C FLOOR CALIBRATION (MVTec-15) ---")
    print(json.dumps(mech_c, indent=2))


if __name__ == "__main__":
    main()
