from __future__ import annotations

import gc
import importlib.util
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


def _load_mod(name: str, filename: str):
    p = THIS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


mod05 = _load_mod("phase2_mod05", "05_run_optical_robustness_and_latency.py")
mod25 = _load_mod("pilot_v4_25", "25_pilot_v4_structural_and_floor.py")
mod27 = _load_mod("pilot_v4_27", "27_pilot_v4_joint_fastp2_and_geom_stats.py")

apply_optical_degradation = mod05.apply_optical_degradation
score_images_with_raw32 = mod25.score_images_with_raw32
_make_fast_p2_kernels = mod27._make_fast_p2_kernels
estimate_fast_p2_train_baselines = mod27.estimate_fast_p2_train_baselines
fast_p2_dichromatic_single = mod27.fast_p2_dichromatic_single
_hypersphere_variance_stats = mod27._hypersphere_variance_stats
raw32_sub_p25_scores = mod27.raw32_sub_p25_scores

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "pilot_v4_task28_cache"
RESULTS_DIR = ROOT / "05_实验结果"

GEOM_JSON = RESULTS_DIR / "hypersphere_train_geom_stats_24cats.json"
BENCH_V3_JSON = RESULTS_DIR / "full_benchmark_v3_overall24.json"
ROB_V3_JSON = RESULTS_DIR / "robustness_fewshot_latency_v3.json"
OUT_JSON = RESULTS_DIR / "pilot_v4_zero_constant_gate_and_btad01.json"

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
CONDS_DEG = ["clean", "specular_glare", "defocus_blur", "sensor_noise"]
METRICS = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]
GAMMA_ENPHOT = 4.0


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


def _atomic_save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _valid_cache(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return None if check_nan_inf(d) else d
    except Exception:
        return None


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


def eval_full(img_s: np.ndarray, maps: np.ndarray, masks: np.ndarray, lb: np.ndarray, device: torch.device) -> dict:
    iauc = exact_auroc_np(lb, img_s) * 100.0
    pauc, pap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    return {
        "image_auroc": round(float(iauc), 2),
        "pixel_auroc": round(float(pauc * 100.0), 2),
        "pixel_ap": round(float(pap * 100.0), 2),
        "aupro_30": round(float(aupro), 2),
    }


def macro_avg(dicts: list[dict], keys: list[str] = METRICS) -> dict:
    return {m: round(float(np.mean([d[m] for d in dicts])), 2) for m in keys}


def safe_wilcoxon(vals_a: list[float], vals_b: list[float]) -> dict:
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)
    if np.all(np.abs(diff) <= 1e-12):
        p = 1.0
    else:
        try:
            _, p = wilcoxon(vals_a, vals_b, zero_method="zsplit")
        except Exception:
            _, p = wilcoxon(vals_a, vals_b)
    return {
        "n": int(len(diff)),
        "mean_diff": round(float(np.mean(diff)), 2),
        "wins_a": wins,
        "losses_a": losses,
        "ties": ties,
        "p_value": round(float(p), 5),
    }


def compute_gate_alphas(geom_row: dict) -> dict[str, float]:
    s_sp = float(geom_row["S_sp"])
    h_sp = float(geom_row["H_intra_sp"])
    v_opt = float(geom_row["V_opt"])
    v_sp = float(geom_row["V_sp"])
    d_sp = float(geom_row["d_nn_sp_cos_med"])
    d_opt = float(geom_row["d_nn_opt_cos_med"])

    rho1 = s_sp * h_sp
    alpha_t1 = (rho1 ** 2) / max(1e-12, 2.0 - rho1 ** 2)

    rho2 = s_sp * h_sp * (1.0 - v_opt)
    alpha_t2 = (rho2 ** 2) / max(1e-12, 2.0 - rho2 ** 2)

    return {
        "v3_emp_060": round(0.60 * (rho1 ** 2), 6),
        "Theory_T1": round(alpha_t1, 6),
        "Theory_T2": round(alpha_t2, 6),
        "Counter_VarMatch": round(v_sp / (v_opt + 1e-8), 6),
        "Counter_NNMatch": round(d_sp / (d_opt + 1e-8), 6),
    }


# ---------------------------------------------------------------------------
# Part 1A: Zero-Constant Gating + Dimensional-Mismatch Counter-Examples (Clean 24)
# ---------------------------------------------------------------------------
def run_part1a_clean24(device: torch.device) -> dict:
    print("\n=== Part 1A: Zero-Constant Gating & Counter-Examples on Overall_24 Clean (3 Backbones) ===", flush=True)
    geom_all = json.loads(GEOM_JSON.read_text("utf-8"))["by_backbone"]
    bench_v3 = json.loads(BENCH_V3_JSON.read_text("utf-8"))["per_category"]

    backbone_ref_names = {
        "resnet18": ("Edge_Base_ResNet18", "RI_SpecAD_v3_ResNet18"),
        "mobilenet_v3": ("Edge_Base_MobileNetV3", "RI_SpecAD_v3_MobileNetV3"),
        "wide_resnet50": ("Heavy_PatchCore_WRN50", "Heavy_RISpecAD_v3_WRN50"),
    }

    groups = {
        "Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_15": [f"mvtec/{c}" for c in MVTEC_CATS],
        "BTAD_3": [f"btad/{c}" for c in BTAD_CATS],
        "MPDD_6": [f"mpdd/{c}" for c in MPDD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in OVERALL_18],
        "Overall_24": [f"{ds}/{c}" for ds, c in OVERALL_24],
    }

    results_by_arch = {}
    parity_checks = {}

    for arch in ["resnet18", "mobilenet_v3", "wide_resnet50"]:
        eb_ref_key, v3_ref_key = backbone_ref_names[arch]
        gate_names = ["Theory_T1", "Theory_T2"]
        if arch == "resnet18":
            gate_names.extend(["Counter_VarMatch", "Counter_NNMatch"])

        per_cat = {}
        bb = BackboneExtractor(arch, device)
        print(f"  -- Evaluating {arch} across 24 Clean categories --", flush=True)

        for ds, cat in OVERALL_24:
            ck = f"{ds}/{cat}"
            alphas = compute_gate_alphas(geom_all[arch][ck])
            tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
            lb_np, mk_np = _to_np(lb), _to_np(mk)

            sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
            opt_tr = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                tr, device,
            )
            opt_te = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                te, device,
            )
            sp_tr = batched_extract(bb, tr, device)
            sp_te = batched_extract(bb, te, device)

            # Parity check vs frozen full_benchmark_v3_overall24.json on bottle & grid
            if ck in ("mvtec/bottle", "mvtec/grid"):
                comb_chk_tr = combine_spatial_optical(sp_tr, opt_tr, alphas["v3_emp_060"])
                bk_chk = sample_patches_and_coreset(comb_chk_tr, target_n=2048, seed=42, device=device)
                comb_chk_te = combine_spatial_optical(sp_te, opt_te, alphas["v3_emp_060"])
                sc_c, mp_c = score_images(comb_chk_te, bk_chk, device)
                chk_met = eval_full(sc_c, mp_c, mk_np, lb_np, device)
                ref_met = bench_v3[ck]["metrics"][v3_ref_key]
                parity_checks[f"{arch}__{ck}"] = {
                    m: round(abs(chk_met[m] - ref_met[m]), 4) for m in METRICS
                }
                del comb_chk_tr, bk_chk, comb_chk_te, sc_c, mp_c

            cat_entry = {
                "alphas": alphas,
                "Edge_Base_ref": bench_v3[ck]["metrics"][eb_ref_key],
                "v3_emp_060_ref": bench_v3[ck]["metrics"][v3_ref_key],
            }

            for gname in gate_names:
                a_val = alphas[gname]
                comb_tr = combine_spatial_optical(sp_tr, opt_tr, a_val)
                bank = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)
                del comb_tr
                comb_te = combine_spatial_optical(sp_te, opt_te, a_val)
                img_s, maps = score_images(comb_te, bank, device)
                cat_entry[gname] = eval_full(img_s, maps, mk_np, lb_np, device)
                del bank, comb_te, img_s, maps

            per_cat[ck] = cat_entry
            if arch == "resnet18":
                print(
                    f"  [R18 {ck:18s}] EB={cat_entry['Edge_Base_ref']['image_auroc']:5.2f} "
                    f"060={cat_entry['v3_emp_060_ref']['image_auroc']:5.2f} "
                    f"T1={cat_entry['Theory_T1']['image_auroc']:5.2f} "
                    f"T2={cat_entry['Theory_T2']['image_auroc']:5.2f} | "
                    f"VarM={cat_entry['Counter_VarMatch']['image_auroc']:5.2f} "
                    f"NNM={cat_entry['Counter_NNMatch']['image_auroc']:5.2f}",
                    flush=True,
                )
            else:
                print(
                    f"  [{arch[:6]:6s} {ck:18s}] EB={cat_entry['Edge_Base_ref']['image_auroc']:5.2f} "
                    f"060={cat_entry['v3_emp_060_ref']['image_auroc']:5.2f} "
                    f"T1={cat_entry['Theory_T1']['image_auroc']:5.2f} "
                    f"T2={cat_entry['Theory_T2']['image_auroc']:5.2f}",
                    flush=True,
                )
            del tr, te, mk, lb, opt_tr, opt_te, sp_tr, sp_te
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del bb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        all_model_keys = ["Edge_Base_ref", "v3_emp_060_ref"] + gate_names
        macro_groups = {
            gn: {mk_name: macro_avg([per_cat[k][mk_name] for k in keys]) for mk_name in all_model_keys}
            for gn, keys in groups.items()
        }
        all24_k = groups["Overall_24"]
        wilcoxon_24 = {}
        for tname in ["Theory_T1", "Theory_T2"]:
            for bname in ["v3_emp_060_ref", "Edge_Base_ref"]:
                wilcoxon_24[f"{tname}_vs_{bname}"] = {
                    met: safe_wilcoxon(
                        [per_cat[k][tname][met] for k in all24_k],
                        [per_cat[k][bname][met] for k in all24_k],
                    )
                    for met in ["image_auroc", "aupro_30", "pixel_ap"]
                }

        results_by_arch[arch] = {
            "macro_summary": macro_groups,
            "wilcoxon_overall_24": wilcoxon_24,
            "per_category_24": per_cat,
        }

    return {
        "parity_checks_vs_v3": parity_checks,
        "by_backbone": results_by_arch,
    }


# ---------------------------------------------------------------------------
# Part 1B: Optical Degradations (Overall_18, ResNet-18)
# ---------------------------------------------------------------------------
def run_part1b_degradations_18(device: torch.device) -> dict:
    print("\n=== Part 1B: Zero-Constant Gating on Overall_18 Optical Degradations (ResNet-18) ===", flush=True)
    geom_r18 = json.loads(GEOM_JSON.read_text("utf-8"))["by_backbone"]["resnet18"]
    rob_v3 = json.loads(ROB_V3_JSON.read_text("utf-8"))["per_category_robustness"]
    bb_r18 = BackboneExtractor("resnet18", device)
    gates = ["v3_emp_060", "Theory_T1", "Theory_T2"]

    records = {g: {c: {} for c in CONDS_DEG} for g in gates}
    max_rob_parity = 0.0

    for ds, cat in OVERALL_18:
        ck = f"{ds}/{cat}"
        alphas = compute_gate_alphas(geom_r18[ck])
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        lb_np, mk_np = _to_np(lb), _to_np(mk)

        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        sp_tr = batched_extract(bb_r18, tr, device)

        banks = {}
        for g in gates:
            comb_tr = combine_spatial_optical(sp_tr, opt_tr, alphas[g])
            banks[g] = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)
            del comb_tr
        del opt_tr, sp_tr

        tc_map = {}
        for cond in CONDS_DEG:
            te_d, mk_d = apply_optical_degradation(te, mk_np, cond, device)
            sp_te = batched_extract(bb_r18, te_d, device)
            opt_te = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                te_d, device,
            )
            for g in gates:
                comb_te = combine_spatial_optical(sp_te, opt_te, alphas[g])
                sm_s, maps_sm, d32 = score_images_with_raw32(comb_te, banks[g], device)
                sc_cal = raw32_sub_p25_scores(d32)
                if cond == "clean":
                    tc_map[g] = float(np.percentile(sc_cal[lb_np == 0], 95.0))
                tc = tc_map[g]
                std_met = eval_full(sm_s, maps_sm, mk_d, lb_np, device)
                records[g][cond][ck] = {
                    "I_AUROC_sm": std_met["image_auroc"],
                    "pixel_auroc": std_met["pixel_auroc"],
                    "pixel_ap": std_met["pixel_ap"],
                    "aupro_30": std_met["aupro_30"],
                    "I_AUROC_cal": round(float(exact_auroc_np(lb_np, sc_cal) * 100.0), 2),
                    "FPR_pct": round(float(np.mean(sc_cal[lb_np == 0] > tc) * 100.0), 2),
                    "FNR_pct": round(float(np.mean(sc_cal[lb_np == 1] <= tc) * 100.0), 2),
                }
                if g == "v3_emp_060":
                    ref_i = rob_v3[ck]["conditions"][cond]["RI_SpecAD_v3_ResNet18"]["image_auroc"]
                    max_rob_parity = max(max_rob_parity, round(abs(std_met["image_auroc"] - ref_i), 3))
                del comb_te, sm_s, maps_sm, d32, sc_cal
            del te_d, sp_te, opt_te

        print(
            f"  [Deg18 {ck:13s}] Glare(060/T1/T2)={records['v3_emp_060']['specular_glare'][ck]['I_AUROC_sm']:.1f}/"
            f"{records['Theory_T1']['specular_glare'][ck]['I_AUROC_sm']:.1f}/"
            f"{records['Theory_T2']['specular_glare'][ck]['I_AUROC_sm']:.1f} | "
            f"Noise={records['v3_emp_060']['sensor_noise'][ck]['I_AUROC_sm']:.1f}/"
            f"{records['Theory_T1']['sensor_noise'][ck]['I_AUROC_sm']:.1f}/"
            f"{records['Theory_T2']['sensor_noise'][ck]['I_AUROC_sm']:.1f}",
            flush=True,
        )
        del tr, te, mk, lb, banks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del bb_r18
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sum_keys = ["I_AUROC_sm", "pixel_auroc", "pixel_ap", "aupro_30", "I_AUROC_cal", "FPR_pct", "FNR_pct"]
    macro_18 = {
        g: {c: macro_avg(list(records[g][c].values()), keys=sum_keys) for c in CONDS_DEG}
        for g in gates
    }
    wilcoxon_18 = {}
    o18_keys = [f"{ds}/{c}" for ds, c in OVERALL_18]
    for cond in ["specular_glare", "defocus_blur", "sensor_noise"]:
        for tname in ["Theory_T1", "Theory_T2"]:
            wilcoxon_18[f"{cond}__{tname}_vs_v3_emp_060"] = {
                met: safe_wilcoxon(
                    [records[tname][cond][k][met] for k in o18_keys],
                    [records["v3_emp_060"][cond][k][met] for k in o18_keys],
                )
                for met in ["I_AUROC_sm", "aupro_30"]
            }

    return {
        "max_parity_diff_vs_rob_v3_I_sm": round(max_rob_parity, 4),
        "macro_overall_18": macro_18,
        "wilcoxon_degradations_18": wilcoxon_18,
    }


# ---------------------------------------------------------------------------
# Part 1C: D4 Invariance Audit of H_opt = 1 - V_opt and alpha_T2
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_part1c_d4_invariance(device: torch.device) -> dict:
    print("\n=== Part 1C: D4 Invariance Audit of H_opt and alpha_T1/T2 ===", flush=True)
    bb_r18 = BackboneExtractor("resnet18", device)
    audit = {}

    for ds, cat in [("mvtec", "grid"), ("mpdd", "metal_plate")]:
        ck = f"{ds}/{cat}"
        tr, _, _, _, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        xb = tr[:8]
        sigma_c = estimate_train_noise_baseline(xb, device, q=0.90, batch_size=8)

        def _eval_batch(imgs_cur: torch.Tensor) -> dict:
            sp = batched_extract(bb_r18, imgs_cur, device, batch_size=8)
            opt = batched_extract(
                lambda z: extract_optical_minimal_enphot(z, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                imgs_cur, device, batch_size=8,
            )
            vs_sp = _hypersphere_variance_stats(sp)
            vs_op = _hypersphere_variance_stats(opt)
            h_opt = 1.0 - vs_op["V_tot"]
            rho1 = vs_sp["S_stationarity"] * vs_sp["H_intra"]
            rho2 = rho1 * h_opt
            return {
                "S_sp": vs_sp["S_stationarity"],
                "H_intra": vs_sp["H_intra"],
                "V_opt": vs_op["V_tot"],
                "H_opt": h_opt,
                "alpha_T1": (rho1 ** 2) / max(1e-12, 2.0 - rho1 ** 2),
                "alpha_T2": (rho2 ** 2) / max(1e-12, 2.0 - rho2 ** 2),
            }

        ref_e2e = _eval_batch(xb)
        max_e2e_diff = {k: 0.0 for k in ref_e2e}

        sp_ref = batched_extract(bb_r18, xb, device, batch_size=8)
        opt_ref = batched_extract(
            lambda z: extract_optical_minimal_enphot(z, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            xb, device, batch_size=8,
        )
        ref_perm = {
            "S_sp": _hypersphere_variance_stats(sp_ref)["S_stationarity"],
            "H_intra": _hypersphere_variance_stats(sp_ref)["H_intra"],
            "H_opt": 1.0 - _hypersphere_variance_stats(opt_ref)["V_tot"],
        }
        max_perm_diff = {k: 0.0 for k in ref_perm}

        for k_rot in range(4):
            for flip in (False, True):
                xt = torch.rot90(xb, k=k_rot, dims=(-2, -1))
                sp_p = torch.rot90(sp_ref, k=k_rot, dims=(-2, -1))
                op_p = torch.rot90(opt_ref, k=k_rot, dims=(-2, -1))
                if flip:
                    xt = torch.flip(xt, dims=(-1,))
                    sp_p = torch.flip(sp_p, dims=(-1,))
                    op_p = torch.flip(op_p, dims=(-1,))

                cur_e2e = _eval_batch(xt)
                for k_m, v_m in cur_e2e.items():
                    max_e2e_diff[k_m] = max(max_e2e_diff[k_m], abs(v_m - ref_e2e[k_m]))

                vs_spp = _hypersphere_variance_stats(sp_p)
                vs_opp = _hypersphere_variance_stats(op_p)
                cur_perm = {
                    "S_sp": vs_spp["S_stationarity"],
                    "H_intra": vs_spp["H_intra"],
                    "H_opt": 1.0 - vs_opp["V_tot"],
                }
                for k_m, v_m in cur_perm.items():
                    max_perm_diff[k_m] = max(max_perm_diff[k_m], abs(v_m - ref_perm[k_m]))

        audit[ck] = {
            "ref_values": {k: round(v, 6) for k, v in ref_e2e.items()},
            "e2e_8action_max_abs_diff": {k: float(f"{v:.2e}") for k, v in max_e2e_diff.items()},
            "feature_grid_8action_max_abs_diff": {k: float(f"{v:.2e}") for k, v in max_perm_diff.items()},
        }
        print(f"  [D4 {ck}] H_opt max_e2e_diff={max_e2e_diff['H_opt']:.2e}, alpha_T2 max_e2e_diff={max_e2e_diff['alpha_T2']:.2e}", flush=True)
        del tr, xb, sp_ref, opt_ref

    del bb_r18
    gc.collect()
    return audit


# ---------------------------------------------------------------------------
# Part 2: Diagnostic Autopsy of btad/01, mvtec/cable, mpdd/tubes under Fast_P2
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_part2_fastp2_failure_autopsy(device: torch.device) -> dict:
    print("\n=== Part 2: Diagnostic Autopsy of btad/01, mvtec/cable, mpdd/tubes under Fast_P2 + specular_glare ===", flush=True)
    bb_r18 = BackboneExtractor("resnet18", device)
    kernels = _make_fast_p2_kernels(device)
    targets = [("btad", "01"), ("mvtec", "cable"), ("mpdd", "tubes")]
    autopsy = {}

    for ds, cat in targets:
        ck = f"{ds}/{cat}"
        tr, te, mk, lb, _ = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        lb_np, mk_np = _to_np(lb), _to_np(mk)

        p2_base = estimate_fast_p2_train_baselines(tr, device)
        sigma_c = estimate_train_noise_baseline(tr, device, q=0.90, batch_size=16)
        opt_tr = batched_extract(
            lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
            tr, device,
        )
        sp_tr = batched_extract(bb_r18, tr, device)
        _, _, alpha_c = compute_adaptive_alpha_details(sp_tr, mode="coh_h2_060")
        comb_tr = combine_spatial_optical(sp_tr, opt_tr, alpha_c)
        bank_v3 = sample_patches_and_coreset(comb_tr, target_n=2048, seed=42, device=device)
        del opt_tr, sp_tr, comb_tr

        # Lock Tc on Clean (same pipeline as Task 27: Fast_P2 on Clean baseline vs raw)
        def _run_imgs(img_t: torch.Tensor):
            sp_f = batched_extract(bb_r18, img_t, device)
            opt_f = batched_extract(
                lambda x: extract_optical_minimal_enphot(x, sigma_base=sigma_c, gamma=GAMMA_ENPHOT, phot_mode="en_phot", grid_hw=(32, 32)),
                img_t, device,
            )
            cb_f = combine_spatial_optical(sp_f, opt_f, alpha_c)
            sm_s, maps_sm, d32 = score_images_with_raw32(cb_f, bank_v3, device)
            del sp_f, opt_f, cb_f
            return sm_s, maps_sm, d32

        sm_cl, _, d32_cl = _run_imgs(te)
        sc_cl = raw32_sub_p25_scores(d32_cl)
        tc_cal = float(np.percentile(sc_cl[lb_np == 0], 95.0))
        tc_sm = float(np.percentile(sm_cl[lb_np == 0], 95.0))

        te_gl, _ = apply_optical_degradation(te, mk_np, "specular_glare", device)
        te_gl_dev = te_gl.to(device)
        te_fp2_list, gates = [], []
        for i in range(len(te_gl_dev)):
            y1, g = fast_p2_dichromatic_single(te_gl_dev[i:i + 1], p2_base, kernels)
            te_fp2_list.append(y1.cpu())
            gates.append(g)
        te_fp2 = torch.cat(te_fp2_list, dim=0)
        gates_np = np.asarray(gates, dtype=np.float64)
        del te_gl_dev, te_fp2_list

        # Pixel modification stats on normal, anomalous, GT defect pixels, and GT bg pixels
        diff_signed = (te_fp2 - te_gl).numpy()  # [N, 3, H, W]
        diff_abs = np.abs(diff_signed)
        norm_idx = lb_np == 0
        anom_idx = lb_np == 1
        mk_bool = mk_np > 0.5  # [N, H, W]

        anom_mk = mk_bool[anom_idx]
        anom_diff_s = diff_signed[anom_idx].mean(axis=1)  # [N_anom, H, W] luminance/channel-avg shift
        anom_diff_a = diff_abs[anom_idx].mean(axis=1)

        pixel_stats = {
            "normal_trigger_rate_pct": round(float(np.mean(gates_np[norm_idx] > 1e-6) * 100.0), 1),
            "anom_trigger_rate_pct": round(float(np.mean(gates_np[anom_idx] > 1e-6) * 100.0), 1),
            "normal_gate_mean": round(float(np.mean(gates_np[norm_idx])), 3),
            "anom_gate_mean": round(float(np.mean(gates_np[anom_idx])), 3),
            "normal_mean_abs_shift": round(float(np.mean(diff_abs[norm_idx])), 5),
            "normal_mean_signed_shift": round(float(np.mean(diff_signed[norm_idx])), 5),
            "anom_bg_mean_abs_shift": round(float(np.mean(anom_diff_a[~anom_mk])), 5),
            "anom_bg_mean_signed_shift": round(float(np.mean(anom_diff_s[~anom_mk])), 5),
            "gt_defect_pixels_mean_abs_shift": round(float(np.mean(anom_diff_a[anom_mk])), 5),
            "gt_defect_pixels_mean_signed_shift": round(float(np.mean(anom_diff_s[anom_mk])), 5),
            "gt_defect_mean_intensity_before": round(float(te_gl.numpy()[anom_idx].mean(axis=1)[anom_mk].mean()), 4),
            "gt_defect_mean_intensity_after": round(float(te_fp2.numpy()[anom_idx].mean(axis=1)[anom_mk].mean()), 4),
        }

        def _full_glare_stats(img_t: torch.Tensor) -> dict:
            sm_s, maps_sm, d32 = _run_imgs(img_t)
            sc_cal = raw32_sub_p25_scores(d32)
            flat32 = d32.reshape(len(d32), -1)
            q25 = np.percentile(flat32, 25.0, axis=1)
            dmax = flat32.max(axis=1)
            met = eval_full(sm_s, maps_sm, mk_np, lb_np, device)
            return {
                "I_cal": round(float(exact_auroc_np(lb_np, sc_cal) * 100.0), 2),
                "I_sm": met["image_auroc"],
                "pixel_auroc": met["pixel_auroc"],
                "pixel_ap": met["pixel_ap"],
                "aupro_30": met["aupro_30"],
                "FPR_cal_pct": round(float(np.mean(sc_cal[norm_idx] > tc_cal) * 100.0), 2),
                "FNR_cal_pct": round(float(np.mean(sc_cal[anom_idx] <= tc_cal) * 100.0), 2),
                "FPR_sm_pct": round(float(np.mean(sm_s[norm_idx] > tc_sm) * 100.0), 2),
                "d32_stats": {
                    "norm_q25_med": round(float(np.median(q25[norm_idx])), 5),
                    "anom_q25_med": round(float(np.median(q25[anom_idx])), 5),
                    "norm_max_med": round(float(np.median(dmax[norm_idx])), 5),
                    "anom_max_med": round(float(np.median(dmax[anom_idx])), 5),
                    "norm_cal_med": round(float(np.median(sc_cal[norm_idx])), 5),
                    "anom_cal_med": round(float(np.median(sc_cal[anom_idx])), 5),
                },
            }

        before = _full_glare_stats(te_gl)
        after = _full_glare_stats(te_fp2)

        autopsy[ck] = {
            "p2_train_baselines": p2_base,
            "before_FastP2": before,
            "after_FastP2": after,
            "pixel_suppression_stats": pixel_stats,
        }
        print(
            f"  [Autopsy {ck:12s}] I_cal:{before['I_cal']:5.2f}->{after['I_cal']:5.2f} | "
            f"I_sm:{before['I_sm']:5.2f}->{after['I_sm']:5.2f} | "
            f"P-AP:{before['pixel_ap']:5.2f}->{after['pixel_ap']:5.2f} | "
            f"PRO:{before['aupro_30']:5.2f}->{after['aupro_30']:5.2f} | "
            f"FPR_cal:{before['FPR_cal_pct']:5.1f}->{after['FPR_cal_pct']:5.1f}% | "
            f"gt_shift={pixel_stats['gt_defect_pixels_mean_signed_shift']:+.4f} "
            f"bg_shift={pixel_stats['anom_bg_mean_signed_shift']:+.4f}",
            flush=True,
        )
        del tr, te, mk, lb, bank_v3, te_gl, te_fp2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del bb_r18
    gc.collect()
    return autopsy


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch {torch.__version__}", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    c1a, c1b, c1c, c2 = (CACHE_DIR / f for f in ("p1a.json", "p1b.json", "p1c.json", "p2.json"))
    p1a = _valid_cache(c1a)
    if p1a is None:
        p1a = run_part1a_clean24(device)
        _atomic_save(c1a, p1a)

    p1b = _valid_cache(c1b)
    if p1b is None:
        p1b = run_part1b_degradations_18(device)
        _atomic_save(c1b, p1b)

    p1c = _valid_cache(c1c)
    if p1c is None:
        p1c = run_part1c_d4_invariance(device)
        _atomic_save(c1c, p1c)

    p2 = _valid_cache(c2)
    if p2 is None:
        p2 = run_part2_fastp2_failure_autopsy(device)
        _atomic_save(c2, p2)

    payload = {
        "experiment": "Task 28: Zero-Constant Hypersphere Equipartition Gating Verification & btad/01 Fast_P2 Autopsy",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.time() - t0, 2),
        "part1a_clean24_three_backbones": p1a,
        "part1b_degradations18_resnet18": p1b,
        "part1c_d4_invariance_audit": p1c,
        "part2_fastp2_failure_autopsy": p2,
    }
    payload["has_nan_or_inf"] = check_nan_inf(payload)
    _atomic_save(OUT_JSON, payload)

    print(f"\n=== ALL COMPLETED in {payload['elapsed_sec']}s | has_nan_or_inf={payload['has_nan_or_inf']} ===", flush=True)
    print("\n--- PARITY CHECKS ---")
    print(json.dumps(p1a["parity_checks_vs_v3"], indent=2))
    print(f"Part1B max_rob_parity_diff = {p1b['max_parity_diff_vs_rob_v3_I_sm']}")
    print("\n--- PART 1A MACRO SUMMARY (3 BACKBONES) ---")
    for arch, blk in p1a["by_backbone"].items():
        print(f"Backbone={arch}:", json.dumps(blk["macro_summary"], indent=2))
        print(f"Wilcoxon24 ({arch}):", json.dumps(blk["wilcoxon_overall_24"], indent=2))
    print("\n--- PART 1B DEGRADATIONS 18 (RESNET18) ---")
    print(json.dumps(p1b, indent=2))
    print("\n--- PART 1C D4 INVARIANCE ---")
    print(json.dumps(p1c, indent=2))
    print("\n--- PART 2 FAST_P2 AUTOPSY ---")
    print(json.dumps(p2, indent=2))


if __name__ == "__main__":
    main()
