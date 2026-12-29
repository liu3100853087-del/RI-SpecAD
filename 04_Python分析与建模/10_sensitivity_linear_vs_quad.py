from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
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
mod09 = _load_mod("09_prevalidation_minimal_specad.py", "preval_mod09")

apply_optical_degradation = mod05.apply_optical_degradation
compute_homomorphic_refl = mod08.compute_homomorphic_refl
estimate_immerkaer_sigma = mod08.estimate_immerkaer_sigma
batched_extract_simple = mod08.batched_extract_simple
batched_extract_optical = mod08.batched_extract_optical
eval_single_bank_3cond = mod08.eval_single_bank_3cond
safe_wilcoxon = mod08.safe_wilcoxon
compute_spatial_stationarity_index = mod09.compute_spatial_stationarity_index

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "preval_linear_cat_cache"
RESULTS_DIR = ROOT / "05_实验结果"
MINIMAL_REF_JSON = RESULTS_DIR / "prevalidation_minimal_specad.json"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)] + [("btad", c) for c in BTAD_CATS]

CONDITIONS = ["clean", "specular_glare", "sensor_noise"]

REF_MODELS = [
    "Edge_Base_ResNet18",
    "Full_RI_SpecAD_ResNet18",
    "Minimal_Fixed_StdPHOT",
    "Minimal_Fixed_ENPHOT_g4",
    "Minimal_Adapt_SpStat_StdPHOT",
    "Minimal_Adapt_SpStat_ENPHOT_g4",
    "Minimal_Adapt_SpStat_ENPHOT_g16",
]

LINEAR_MODELS = [
    "Minimal_Adapt_Lin050_StdPHOT",
    "Minimal_Adapt_Lin050_ENPHOT_g4",
    "Minimal_Adapt_Lin050_ENPHOT_g16",
]

ALL_MODELS = REF_MODELS + LINEAR_MODELS


def process_category_linear(
    dataset: str,
    cat: str,
    bb: BackboneExtractor,
    ref_cat_rec: dict,
    device: torch.device,
) -> dict:
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks_clean = mk.numpy()

    tr_sigmas = []
    for i in range(0, len(tr), 16):
        refl_b = compute_homomorphic_refl(tr[i:i + 16].to(device), use_homo=True)
        tr_sigmas.append(estimate_immerkaer_sigma(refl_b).cpu().numpy())
    sigma_base_c = float(np.quantile(np.concatenate(tr_sigmas, axis=0), 0.90))

    sp_tr = batched_extract_simple(bb, tr, device)
    s_sp = compute_spatial_stationarity_index(sp_tr)
    ref_s_sp = float(ref_cat_rec["diagnostics"]["S_sp"])
    if abs(s_sp - ref_s_sp) > 1e-4:
        raise RuntimeError(f"S_sp mismatch on {cat_key}: new={s_sp:.6f} vs ref={ref_s_sp:.6f}")

    alpha_lin = round(float(0.50 * s_sp), 6)

    te_by_cond, masks_by_cond, sp_te_by_cond = {}, {}, {}
    for cond in CONDITIONS:
        te_c, mk_c = apply_optical_degradation(te, masks_clean, cond, device)
        te_by_cond[cond] = te_c
        masks_by_cond[cond] = mk_c
        sp_te_by_cond[cond] = batched_extract_simple(bb, te_c, device)

    lin_res = {m: {} for m in LINEAR_MODELS}
    specs = [
        ("Minimal_Adapt_Lin050_StdPHOT", "standard", 4.0),
        ("Minimal_Adapt_Lin050_ENPHOT_g4", "en_phot", 4.0),
        ("Minimal_Adapt_Lin050_ENPHOT_g16", "en_phot", 16.0),
    ]
    for m_name, pmode, g_val in specs:
        mspec = dict(
            use_homo=True, use_fft=True, use_phot=True, use_st=False, use_lap=False,
            phot_mode=pmode, sigma_base=sigma_base_c, gamma=g_val,
        )
        o_tr, _ = batched_extract_optical(tr, device, **mspec)
        o_te = {c: batched_extract_optical(te_by_cond[c], device, **mspec)[0] for c in CONDITIONS}
        c_tr = combine_spatial_optical(sp_tr, o_tr, alpha_lin)
        c_te = {c: combine_spatial_optical(sp_te_by_cond[c], o_te[c], alpha_lin) for c in CONDITIONS}
        res_m = eval_single_bank_3cond(c_tr, c_te, masks_by_cond, lb, device)
        for c in CONDITIONS:
            lin_res[m_name][c] = res_m[c]
        del o_tr, o_te, c_tr, c_te

    rec = {
        "dataset": dataset,
        "category": cat,
        "S_sp": round(s_sp, 5),
        "alpha_quad_060": float(ref_cat_rec["diagnostics"]["alpha_spstat"]),
        "alpha_lin_050": round(alpha_lin, 5),
        "sigma_base_c": round(sigma_base_c, 6),
        "conditions": {c: {m: lin_res[m][c] for m in LINEAR_MODELS} for c in CONDITIONS},
        "elapsed_sec": round(time.time() - t_c, 2),
    }

    tmp = cache_file.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    cl_q = ref_cat_rec["conditions"]["clean"]["Minimal_Adapt_SpStat_ENPHOT_g4"]
    cl_l = rec["conditions"]["clean"]["Minimal_Adapt_Lin050_ENPHOT_g4"]
    gl_l = rec["conditions"]["specular_glare"]["Minimal_Adapt_Lin050_ENPHOT_g4"]
    ns_l = rec["conditions"]["sensor_noise"]["Minimal_Adapt_Lin050_ENPHOT_g4"]
    print(
        f"  [{cat_key:15s}] S_sp={s_sp:.3f} a_q={rec['alpha_quad_060']:.3f} a_l={alpha_lin:.3f} "
        f"| Clean Q/L(I/AP)={cl_q['image_auroc']:5.2f}/{cl_q['pixel_ap']:5.2f} -> {cl_l['image_auroc']:5.2f}/{cl_l['pixel_ap']:5.2f} "
        f"| GlareL={gl_l['image_auroc']:5.2f} | NoiseL={ns_l['image_auroc']:5.2f} ({rec['elapsed_sec']}s)",
        flush=True,
    )

    del tr, te, mk, masks_clean, te_by_cond, masks_by_cond, sp_tr, sp_te_by_cond
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not MINIMAL_REF_JSON.exists():
        raise FileNotFoundError(f"Missing reference JSON: {MINIMAL_REF_JSON}")

    ref_data = json.loads(MINIMAL_REF_JSON.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Linear (0.50*S_sp) vs Quad (0.60*S_sp^2) Sensitivity on {device}", flush=True)

    bb = BackboneExtractor("resnet18", device)
    merged_per_cat = {}
    per_cat_alphas = {}
    for ds, cat in ALL_ITEMS:
        ck = f"{ds}/{cat}"
        ref_rec = ref_data["per_category"][ck]
        lin_rec = process_category_linear(ds, cat, bb, ref_rec, device)
        merged_conds = {}
        for cond in CONDITIONS:
            merged_conds[cond] = {m: ref_rec["conditions"][cond][m] for m in REF_MODELS}
            for m in LINEAR_MODELS:
                merged_conds[cond][m] = lin_rec["conditions"][cond][m]
        merged_per_cat[ck] = {
            "dataset": ds,
            "category": cat,
            "S_sp": lin_rec["S_sp"],
            "alpha_quad_060": lin_rec["alpha_quad_060"],
            "alpha_lin_050": lin_rec["alpha_lin_050"],
            "conditions": merged_conds,
        }
        per_cat_alphas[ck] = {
            "S_sp": lin_rec["S_sp"],
            "alpha_quad_060": lin_rec["alpha_quad_060"],
            "alpha_lin_050": lin_rec["alpha_lin_050"],
        }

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
            for m_name in ALL_MODELS:
                macro[g_name][cond][m_name] = {
                    met: round(float(np.mean([merged_per_cat[ck]["conditions"][cond][m_name][met] for ck in keys])), 2)
                    for met in metrics_keys
                }

    all_keys = groups["Overall_18"]
    eval_models = [
        "Minimal_Adapt_SpStat_StdPHOT",
        "Minimal_Adapt_SpStat_ENPHOT_g4",
        "Minimal_Adapt_SpStat_ENPHOT_g16",
        "Minimal_Adapt_Lin050_StdPHOT",
        "Minimal_Adapt_Lin050_ENPHOT_g4",
        "Minimal_Adapt_Lin050_ENPHOT_g16",
    ]
    wilcoxon_18 = {
        "vs_Edge_Base_ResNet18": {},
        "vs_Full_RI_SpecAD_ResNet18": {},
        "Linear_vs_Quad": {},
    }
    for cond in CONDITIONS:
        wilcoxon_18["vs_Edge_Base_ResNet18"][cond] = {}
        wilcoxon_18["vs_Full_RI_SpecAD_ResNet18"][cond] = {}
        wilcoxon_18["Linear_vs_Quad"][cond] = {}
        for hm in eval_models:
            wilcoxon_18["vs_Edge_Base_ResNet18"][cond][hm] = {
                met: safe_wilcoxon(
                    [merged_per_cat[k]["conditions"][cond][hm][met] for k in all_keys],
                    [merged_per_cat[k]["conditions"][cond]["Edge_Base_ResNet18"][met] for k in all_keys],
                )
                for met in metrics_keys
            }
            wilcoxon_18["vs_Full_RI_SpecAD_ResNet18"][cond][hm] = {
                met: safe_wilcoxon(
                    [merged_per_cat[k]["conditions"][cond][hm][met] for k in all_keys],
                    [merged_per_cat[k]["conditions"][cond]["Full_RI_SpecAD_ResNet18"][met] for k in all_keys],
                )
                for met in metrics_keys
            }
        for pname, m_lin, m_quad in [
            ("Lin050_vs_Quad060_StdPHOT", "Minimal_Adapt_Lin050_StdPHOT", "Minimal_Adapt_SpStat_StdPHOT"),
            ("Lin050_vs_Quad060_ENPHOT_g4", "Minimal_Adapt_Lin050_ENPHOT_g4", "Minimal_Adapt_SpStat_ENPHOT_g4"),
            ("Lin050_vs_Quad060_ENPHOT_g16", "Minimal_Adapt_Lin050_ENPHOT_g16", "Minimal_Adapt_SpStat_ENPHOT_g16"),
        ]:
            wilcoxon_18["Linear_vs_Quad"][cond][pname] = {
                met: safe_wilcoxon(
                    [merged_per_cat[k]["conditions"][cond][m_lin][met] for k in all_keys],
                    [merged_per_cat[k]["conditions"][cond][m_quad][met] for k in all_keys],
                )
                for met in metrics_keys
            }

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "conditions": CONDITIONS,
        "models": ALL_MODELS,
        "per_category_alphas": per_cat_alphas,
        "macro_summary": macro,
        "wilcoxon_overall_18": wilcoxon_18,
        "per_category": merged_per_cat,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = RESULTS_DIR / "sensitivity_alpha_mapping.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (Peak VRAM={out['peak_vram_mb']} MB, elapsed={out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
