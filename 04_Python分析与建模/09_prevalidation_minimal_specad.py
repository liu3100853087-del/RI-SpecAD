from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    _gaussian_kernel2d,
    combine_spatial_optical,
    load_ad_category,
)


def _load_mod(fname: str, mname: str):
    p = THIS_DIR / fname
    spec = importlib.util.spec_from_file_location(mname, str(p))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


mod05 = _load_mod("05_run_optical_robustness_and_latency.py", "phase2_mod05")
mod08 = _load_mod("08_prevalidation_looo_and_hypotheses.py", "preval_mod08")

apply_optical_degradation = mod05.apply_optical_degradation
compute_homomorphic_refl = mod08.compute_homomorphic_refl
estimate_immerkaer_sigma = mod08.estimate_immerkaer_sigma
extract_optical_configurable = mod08.extract_optical_configurable
batched_extract_simple = mod08.batched_extract_simple
batched_extract_optical = mod08.batched_extract_optical
eval_single_bank_3cond = mod08.eval_single_bank_3cond
safe_wilcoxon = mod08.safe_wilcoxon

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "preval_minimal_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)] + [("btad", c) for c in BTAD_CATS]

CONDITIONS = ["clean", "specular_glare", "sensor_noise"]
ALPHA_FIXED = 0.25

MODELS_ORDER = [
    "Edge_Base_ResNet18",
    "Full_RI_SpecAD_ResNet18",
    "Minimal_Fixed_StdPHOT",
    "Minimal_Fixed_ENPHOT_g4",
    "Minimal_Fixed_ENPHOT_g16",
    "Minimal_Adapt_SpStat_StdPHOT",
    "Minimal_Adapt_SpStat_ENPHOT_g4",
    "Minimal_Adapt_SpStat_ENPHOT_g16",
    "Minimal_Adapt_JointStat_ENPHOT_g4",
    "Minimal_Adapt_JointStat_ENPHOT_g16",
]


def compute_spatial_stationarity_index(feat_tr: torch.Tensor) -> float:
    """
    Law of Total Variance (Spatial Translation-Stationarity ANOVA) computed strictly on clean normal train grid.
    S = 1 - Var_pos(E_N[F]) / Var_total(F) in [0, 1].
    High S (~1.0): translation-stationary textures; Low S: spatially anchored semantic objects.
    """
    global_mean = feat_tr.mean(dim=(0, 2, 3))  # [C]
    pos_mean = feat_tr.mean(dim=0)  # [C, H, W]
    gm2 = float((global_mean ** 2).sum().item())
    e_norm2 = float((feat_tr ** 2).sum(dim=1).mean().item())
    v_tot = max(0.0, e_norm2 - gm2)
    v_pos = max(0.0, float((pos_mean ** 2).sum(dim=0).mean().item()) - gm2)
    return float(np.clip(1.0 - v_pos / (v_tot + 1e-12), 0.0, 1.0))


def process_category(dataset: str, cat: str, bb: BackboneExtractor, device: torch.device) -> dict:
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks_clean = mk.numpy()

    # Train-only clean noise baseline (90th percentile across normal train images)
    tr_sigmas = []
    for i in range(0, len(tr), 16):
        refl_b = compute_homomorphic_refl(tr[i:i + 16].to(device), use_homo=True)
        tr_sigmas.append(estimate_immerkaer_sigma(refl_b).cpu().numpy())
    sigma_base_c = float(np.quantile(np.concatenate(tr_sigmas, axis=0), 0.90))

    # Extract ResNet-18 spatial features ONCE
    sp_tr = batched_extract_simple(bb, tr, device)
    te_by_cond, masks_by_cond, sp_te_by_cond = {}, {}, {}
    for cond in CONDITIONS:
        te_c, mk_c = apply_optical_degradation(te, masks_clean, cond, device)
        te_by_cond[cond] = te_c
        masks_by_cond[cond] = mk_c
        sp_te_by_cond[cond] = batched_extract_simple(bb, te_c, device)

    results_by_model = {m: {} for m in MODELS_ORDER}

    # 1. Edge_Base_ResNet18
    res_base = eval_single_bank_3cond(sp_tr, sp_te_by_cond, masks_by_cond, lb, device)
    for c in CONDITIONS:
        results_by_model["Edge_Base_ResNet18"][c] = res_base[c]

    # 2. Full_RI_SpecAD_ResNet18 (16-d reference)
    full_spec = dict(use_homo=True, use_fft=True, use_phot=True, use_st=True, use_lap=True, phot_mode="standard")
    full_opt_tr, _ = batched_extract_optical(tr, device, **full_spec)
    full_opt_te = {c: batched_extract_optical(te_by_cond[c], device, **full_spec)[0] for c in CONDITIONS}
    comb_full_tr = combine_spatial_optical(sp_tr, full_opt_tr, ALPHA_FIXED)
    comb_full_te = {c: combine_spatial_optical(sp_te_by_cond[c], full_opt_te[c], ALPHA_FIXED) for c in CONDITIONS}
    res_full = eval_single_bank_3cond(comb_full_tr, comb_full_te, masks_by_cond, lb, device)
    for c in CONDITIONS:
        results_by_model["Full_RI_SpecAD_ResNet18"][c] = res_full[c]
    del full_opt_tr, full_opt_te, comb_full_tr, comb_full_te

    # 3. Extract Minimal (8-d, No ST & No Lap) optical branches once for std, g4, g16
    min_feats = {}
    for tag, pmode, gamma_val in [("std", "standard", 4.0), ("g4", "en_phot", 4.0), ("g16", "en_phot", 16.0)]:
        mspec = dict(
            use_homo=True, use_fft=True, use_phot=True, use_st=False, use_lap=False,
            phot_mode=pmode, sigma_base=sigma_base_c, gamma=gamma_val,
        )
        o_tr, _ = batched_extract_optical(tr, device, **mspec)
        o_te = {c: batched_extract_optical(te_by_cond[c], device, **mspec)[0] for c in CONDITIONS}
        min_feats[tag] = (o_tr, o_te)

    # 4. Compute strictly train-only closed-form stationarity indices & adaptive alpha_c
    s_sp = compute_spatial_stationarity_index(sp_tr)
    s_opt_std = compute_spatial_stationarity_index(min_feats["std"][0])
    s_opt_g4 = compute_spatial_stationarity_index(min_feats["g4"][0])
    s_opt_g16 = compute_spatial_stationarity_index(min_feats["g16"][0])

    alpha_spstat = round(float(0.60 * (s_sp ** 2)), 6)
    alpha_joint_g4 = round(float(0.60 * ((s_sp * s_opt_g4) ** 2)), 6)
    alpha_joint_g16 = round(float(0.60 * ((s_sp * s_opt_g16) ** 2)), 6)

    # 5. Evaluate all 8 Minimal_SpecAD variants (same alpha_c in bank & all test conditions)
    min_configs = [
        ("Minimal_Fixed_StdPHOT", "std", ALPHA_FIXED),
        ("Minimal_Fixed_ENPHOT_g4", "g4", ALPHA_FIXED),
        ("Minimal_Fixed_ENPHOT_g16", "g16", ALPHA_FIXED),
        ("Minimal_Adapt_SpStat_StdPHOT", "std", alpha_spstat),
        ("Minimal_Adapt_SpStat_ENPHOT_g4", "g4", alpha_spstat),
        ("Minimal_Adapt_SpStat_ENPHOT_g16", "g16", alpha_spstat),
        ("Minimal_Adapt_JointStat_ENPHOT_g4", "g4", alpha_joint_g4),
        ("Minimal_Adapt_JointStat_ENPHOT_g16", "g16", alpha_joint_g16),
    ]
    for m_name, tag, alpha_c in min_configs:
        o_tr, o_te = min_feats[tag]
        c_tr = combine_spatial_optical(sp_tr, o_tr, alpha_c)
        c_te = {c: combine_spatial_optical(sp_te_by_cond[c], o_te[c], alpha_c) for c in CONDITIONS}
        res_m = eval_single_bank_3cond(c_tr, c_te, masks_by_cond, lb, device)
        for c in CONDITIONS:
            results_by_model[m_name][c] = res_m[c]
        del c_tr, c_te

    diagnostics = {
        "sigma_base_c": round(sigma_base_c, 6),
        "S_sp": round(s_sp, 5),
        "S_opt_std": round(s_opt_std, 5),
        "S_opt_g4": round(s_opt_g4, 5),
        "S_opt_g16": round(s_opt_g16, 5),
        "alpha_spstat": round(alpha_spstat, 5),
        "alpha_joint_g4": round(alpha_joint_g4, 5),
        "alpha_joint_g16": round(alpha_joint_g16, 5),
    }

    rec = {
        "dataset": dataset,
        "category": cat,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_anom": int(lb.sum()),
        "conditions": {c: {m: results_by_model[m][c] for m in MODELS_ORDER} for c in CONDITIONS},
        "diagnostics": diagnostics,
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    cl = rec["conditions"]["clean"]
    gl = rec["conditions"]["specular_glare"]
    ns = rec["conditions"]["sensor_noise"]
    print(
        f"  [{cat_key:15s}] a_sp={alpha_spstat:.3f} a_jt={alpha_joint_g4:.3f} "
        f"| Clean B/RI/MinA={cl['Edge_Base_ResNet18']['image_auroc']:5.2f}/{cl['Full_RI_SpecAD_ResNet18']['image_auroc']:5.2f}/{cl['Minimal_Adapt_SpStat_ENPHOT_g4']['image_auroc']:5.2f} "
        f"| Glare={gl['Edge_Base_ResNet18']['image_auroc']:5.2f}/{gl['Minimal_Adapt_SpStat_ENPHOT_g4']['image_auroc']:5.2f} "
        f"| Noise={ns['Edge_Base_ResNet18']['image_auroc']:5.2f}/{ns['Minimal_Adapt_SpStat_ENPHOT_g4']['image_auroc']:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks_clean, te_by_cond, masks_by_cond, sp_tr, sp_te_by_cond, min_feats
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def verify_minimal_d4_equivariance(device: torch.device) -> dict:
    _, te_imgs, _, _, _ = load_ad_category("mvtec", RAW_DIR, "screw", IMG_SIZE)
    sample = te_imgs[:20].to(device)

    def apply_d4(t: torch.Tensor, gid: int) -> torch.Tensor:
        if gid == 0:
            return t
        if gid in (1, 2, 3):
            return torch.rot90(t, gid, (-2, -1))
        tf = torch.flip(t, (-1,))
        return tf if gid == 4 else torch.rot90(tf, gid - 4, (-2, -1))

    d4_names = ["id", "rot90", "rot180", "rot270", "hflip", "hflip_rot90", "hflip_rot180", "hflip_rot270"]

    def fwd_min(x: torch.Tensor) -> torch.Tensor:
        f, _ = extract_optical_configurable(
            x, use_homo=True, use_fft=True, use_phot=True, use_st=False, use_lap=False,
            phot_mode="en_phot", sigma_base=0.01, gamma=4.0, grid_hw=(32, 32),
        )
        return f

    base = fwd_min(sample)
    worst_err = 0.0
    worst_cos = 1.0
    per_d4 = {}
    for gid in range(1, 8):
        xr = apply_d4(sample, gid)
        f_in = fwd_min(xr)
        f_out = apply_d4(base, gid)
        diff = f_in - f_out
        rel_err = float(torch.linalg.norm(diff) / (torch.linalg.norm(f_out) + 1e-12))
        cos_sim = float(torch.sum(f_in * f_out, dim=1).mean().item())
        worst_err = max(worst_err, rel_err)
        worst_cos = min(worst_cos, cos_sim)
        per_d4[d4_names[gid]] = {"rel_l2_err": round(rel_err, 8), "cos_sim": round(cos_sim, 8)}

    return {
        "n_images": len(sample),
        "feat_dim": int(base.shape[1]),
        "worst_rel_l2_err": round(worst_err, 8),
        "worst_cos_sim": round(worst_cos, 8),
        "per_d4": per_d4,
    }


@torch.no_grad()
def benchmark_minimal_idle_latency(device: torch.device) -> dict:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    x_dummy = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    blur_gpu = _gaussian_kernel2d(15, 4.0, device)
    blur_cpu = _gaussian_kernel2d(15, 4.0, torch.device("cpu"))
    orig_threads = torch.get_num_threads()

    bb_gpu = BackboneExtractor("resnet18", device)
    bb_cpu = BackboneExtractor("resnet18", torch.device("cpu"))

    def make_runner(mode: str, bb: BackboneExtractor, dev: torch.device, blur_k: torch.Tensor):
        if mode == "Edge_Base_ResNet18":
            c_dim = 384
        elif mode == "Full_RI_SpecAD_ResNet18":
            c_dim = 400
        else:
            c_dim = 392  # Minimal 8-d optical + 384-d ResNet-18

        bank = F.normalize(torch.randn(2048, c_dim, device=dev), p=2, dim=1)
        bank_t = bank.t().contiguous()
        bn2 = (bank ** 2).sum(dim=1).unsqueeze(0)
        bank_mb = round(2048 * c_dim * 4 / 1048576.0, 4)

        def fn(x):
            f_sp = bb(x)
            if mode == "Edge_Base_ResNet18":
                f = f_sp
            elif mode == "Full_RI_SpecAD_ResNet18":
                f_opt, _ = extract_optical_configurable(
                    x, use_homo=True, use_fft=True, use_phot=True, use_st=True, use_lap=True,
                    phot_mode="standard", grid_hw=(32, 32),
                )
                f = combine_spatial_optical(f_sp, f_opt, ALPHA_FIXED)
            elif mode == "Minimal_Fixed_StdPHOT":
                f_opt, _ = extract_optical_configurable(
                    x, use_homo=True, use_fft=True, use_phot=True, use_st=False, use_lap=False,
                    phot_mode="standard", grid_hw=(32, 32),
                )
                f = combine_spatial_optical(f_sp, f_opt, ALPHA_FIXED)
            elif mode == "Minimal_Adapt_ENPHOT":
                f_opt, _ = extract_optical_configurable(
                    x, use_homo=True, use_fft=True, use_phot=True, use_st=False, use_lap=False,
                    phot_mode="en_phot", sigma_base=0.01, gamma=4.0, grid_hw=(32, 32),
                )
                f = combine_spatial_optical(f_sp, f_opt, 0.45)
            else:
                raise ValueError(mode)
            flat = f.permute(0, 2, 3, 1).reshape(-1, c_dim)
            d2 = torch.clamp((flat ** 2).sum(dim=1, keepdim=True) + bn2 - 2.0 * (flat @ bank_t), min=0.0)
            md = torch.sqrt(d2.min(dim=1).values).view(1, 1, 32, 32)
            up = F.interpolate(md, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).flatten().max()

        return fn, c_dim, bank_mb

    modes = [
        "Edge_Base_ResNet18",
        "Full_RI_SpecAD_ResNet18",
        "Minimal_Fixed_StdPHOT",
        "Minimal_Adapt_ENPHOT",
    ]
    out = {}
    for m in modes:
        fn_g, c_dim, bank_mb = make_runner(m, bb_gpu, device, blur_gpu)
        xg = x_dummy.to(device)
        for _ in range(10):
            fn_g(xg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            fn_g(xg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

        fn_c, _, _ = make_runner(m, bb_cpu, torch.device("cpu"), blur_cpu)
        cpu_stats = {}
        for nth in [8, 1]:
            torch.set_num_threads(nth)
            for _ in range(5):
                fn_c(x_dummy)
            t0 = time.perf_counter()
            for _ in range(25):
                fn_c(x_dummy)
            ms = (time.perf_counter() - t0) * 1000.0 / 25.0
            cpu_stats[f"cpu_{nth}t_ms"] = round(ms, 2)
            cpu_stats[f"cpu_{nth}t_fps"] = round(1000.0 / ms, 2)

        out[m] = {
            "feat_dim": c_dim,
            "bank_mb": bank_mb,
            "gpu_ms": round(gpu_ms, 2),
            "gpu_fps": round(1000.0 / gpu_ms, 1),
            **cpu_stats,
        }

    base_8t = out["Edge_Base_ResNet18"]["cpu_8t_ms"]
    ri_8t = out["Full_RI_SpecAD_ResNet18"]["cpu_8t_ms"]
    base_1t = out["Edge_Base_ResNet18"]["cpu_1t_ms"]
    ri_1t = out["Full_RI_SpecAD_ResNet18"]["cpu_1t_ms"]
    for m in modes:
        out[m]["delta_vs_base_cpu_8t_ms"] = round(out[m]["cpu_8t_ms"] - base_8t, 2)
        out[m]["delta_vs_ri_cpu_8t_ms"] = round(out[m]["cpu_8t_ms"] - ri_8t, 2)
        out[m]["delta_vs_base_cpu_1t_ms"] = round(out[m]["cpu_1t_ms"] - base_1t, 2)
        out[m]["delta_vs_ri_cpu_1t_ms"] = round(out[m]["cpu_1t_ms"] - ri_1t, 2)

    torch.set_num_threads(orig_threads)
    del bb_gpu, bb_cpu
    return out


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Minimal_SpecAD Pre-Validation on {device}", flush=True)

    bb = BackboneExtractor("resnet18", device)
    per_cat = {}
    for ds, cat in ALL_ITEMS:
        per_cat[f"{ds}/{cat}"] = process_category(ds, cat, bb, device)
    del bb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    groups = {
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "MVTec_All_15": [f"mvtec/{c}" for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
    }
    metrics_keys = ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]

    macro = {}
    for g_name, keys in groups.items():
        macro[g_name] = {}
        for cond in CONDITIONS:
            macro[g_name][cond] = {}
            for m_name in MODELS_ORDER:
                macro[g_name][cond][m_name] = {
                    met: round(float(np.mean([per_cat[ck]["conditions"][cond][m_name][met] for ck in keys])), 2)
                    for met in metrics_keys
                }

    all_keys = groups["Overall_18"]
    compare_models = [m for m in MODELS_ORDER if m != "Edge_Base_ResNet18"]
    wilcoxon_18 = {"vs_Edge_Base_ResNet18": {}, "vs_Full_RI_SpecAD_ResNet18": {}}
    for cond in CONDITIONS:
        wilcoxon_18["vs_Edge_Base_ResNet18"][cond] = {}
        wilcoxon_18["vs_Full_RI_SpecAD_ResNet18"][cond] = {}
        for hm in compare_models:
            wilcoxon_18["vs_Edge_Base_ResNet18"][cond][hm] = {
                met: safe_wilcoxon(
                    [per_cat[k]["conditions"][cond][hm][met] for k in all_keys],
                    [per_cat[k]["conditions"][cond]["Edge_Base_ResNet18"][met] for k in all_keys],
                )
                for met in metrics_keys
            }
            if hm != "Full_RI_SpecAD_ResNet18":
                wilcoxon_18["vs_Full_RI_SpecAD_ResNet18"][cond][hm] = {
                    met: safe_wilcoxon(
                        [per_cat[k]["conditions"][cond][hm][met] for k in all_keys],
                        [per_cat[k]["conditions"][cond]["Full_RI_SpecAD_ResNet18"][met] for k in all_keys],
                    )
                    for met in metrics_keys
                }

    d4_audit = verify_minimal_d4_equivariance(device)
    idle_latency = benchmark_minimal_idle_latency(device)

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "conditions": CONDITIONS,
        "models": MODELS_ORDER,
        "macro_summary": macro,
        "wilcoxon_overall_18": wilcoxon_18,
        "d4_equivariance_audit": d4_audit,
        "idle_latency_benchmark": idle_latency,
        "per_category": per_cat,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = RESULTS_DIR / "prevalidation_minimal_specad.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (Peak VRAM={out['peak_vram_mb']} MB, elapsed={out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
