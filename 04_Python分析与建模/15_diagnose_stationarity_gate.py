from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from ri_specad import (
    BackboneExtractor,
    IMAGENET_EXTS,
    IMG_SIZE,
    _find_matching_mask,
    combine_spatial_optical,
    compute_aupro_30,
    compute_spatial_stationarity_index,
    estimate_train_noise_baseline,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_minimal_enphot,
    load_ad_category,
    sample_patches_and_coreset,
    score_images,
)

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
RESULTS_DIR = ROOT / "05_实验结果"
DIAG_JSON = RESULTS_DIR / "diag_stationarity_24cats.json"
EVAL_JSON = RESULTS_DIR / "diag_stationarity_gate_eval.json"
REF_18_JSON = RESULTS_DIR / "full_benchmark_v2_mvtec15_btad3.json"
REF_MPDD_JSON = RESULTS_DIR / "benchmark_mpdd_v2.json"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
BTAD_CATS = ["01", "02", "03"]
MPDD_CATS = ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"]

ALL_24_ITEMS = (
    [("mvtec", c) for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)]
    + [("btad", c) for c in BTAD_CATS]
    + [("mpdd", c) for c in MPDD_CATS]
)

FAST_12_ITEMS = (
    [("mvtec", c) for c in MVTEC_TEXTURES]
    + [("mvtec", "screw")]
    + [("mpdd", c) for c in MPDD_CATS]
)

GAMMA_ENPHOT = 4.0


def load_category_flex(dataset: str, cat: str, train_only: bool = False):
    if dataset != "mpdd":
        tr, te, mk, lb, sub = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
        return (tr,) if train_only else (tr, te, mk, lb, sub)

    cdir = RAW_DIR / "mpdd" / cat
    tf_img = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    train_dir = cdir / "train"
    train_sub = next((p for p in sorted(train_dir.iterdir()) if p.is_dir()), train_dir)
    train_paths = sorted([p for p in train_sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGENET_EXTS])
    train_imgs = []
    for p in train_paths:
        with Image.open(p) as im:
            train_imgs.append(tf_img(im.convert("RGB")))
    tr = torch.stack(train_imgs, dim=0)
    if train_only:
        return (tr,)

    tf_mask = transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.NEAREST)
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
                m = torch.zeros((IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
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
    return tr, torch.stack(test_imgs, dim=0), torch.stack(test_masks, dim=0), np.array(test_labels, dtype=np.int64), test_subtypes


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def compute_train_only_factors(sp_tr: torch.Tensor) -> dict:
    """
    Strictly D4-invariant, parameter-free, closed-form spatial homogeneity metrics
    computed solely on clean normal training spatial features sp_tr [N, C, 32, 32] (unit L2 per pixel).
    """
    n_img, _, h, w = sp_tr.shape
    assert h == 32 and w == 32
    s_sp = compute_spatial_stationarity_index(sp_tr)

    # Per-image mean vector [N, C]
    mu_img = sp_tr.mean(dim=(2, 3))
    mu_norm2 = (mu_img ** 2).sum(dim=1)  # [N]
    v_intra = torch.clamp(1.0 - mu_norm2, min=0.0)  # because each pixel feature has ||f||^2 = 1
    h_intra = float(mu_norm2.mean().item())

    # 2x2 Quadrant ergodic homogeneity [N, C, 2, 2] -> 16x16 blocks
    q2 = F.avg_pool2d(sp_tr, kernel_size=16, stride=16)
    q2_norm2 = (q2 ** 2).sum(dim=1).mean(dim=(1, 2))
    v_b2 = torch.clamp(q2_norm2 - mu_norm2, min=0.0)
    e_erg2 = float(torch.clamp(1.0 - v_b2 / (v_intra + 1e-12), 0.0, 1.0).mean().item())

    # 4x4 Macro-block ergodic homogeneity [N, C, 4, 4] -> 8x8 blocks
    q4 = F.avg_pool2d(sp_tr, kernel_size=8, stride=8)
    q4_norm2 = (q4 ** 2).sum(dim=1).mean(dim=(1, 2))
    v_b4 = torch.clamp(q4_norm2 - mu_norm2, min=0.0)
    e_erg4 = float(torch.clamp(1.0 - v_b4 / (v_intra + 1e-12), 0.0, 1.0).mean().item())

    # Center [5:27, 5:27] (22x22 = 484) vs outer border ring (540) homogeneity (exact D4-invariant)
    center_mask = torch.zeros((1, 1, 32, 32), dtype=torch.bool)
    center_mask[:, :, 5:27, 5:27] = True
    n_in = float(center_mask.sum().item())
    n_tot = float(32 * 32)
    n_out = n_tot - n_in
    p_in = n_in / n_tot
    p_out = n_out / n_tot
    mu_in = sp_tr[:, :, 5:27, 5:27].mean(dim=(2, 3))
    mu_out = (sp_tr.sum(dim=(2, 3)) - mu_in * n_in) / n_out
    v_cb = p_in * ((mu_in - mu_img) ** 2).sum(dim=1) + p_out * ((mu_out - mu_img) ** 2).sum(dim=1)
    e_cb = float(torch.clamp(1.0 - v_cb / (v_intra + 1e-12), 0.0, 1.0).mean().item())

    # 1D Otsu bimodality on cosine projection to image mean (D4-invariant over unordered pixel set)
    mu_unit = F.normalize(mu_img, p=2, dim=1).view(n_img, -1, 1)  # [N, C, 1]
    flat = sp_tr.flatten(2)  # [N, C, 1024]
    proj = torch.bmm(mu_unit.transpose(1, 2), flat).squeeze(1).cpu().numpy()  # [N, 1024]
    otsu_etas = []
    for i in range(n_img):
        vals = np.sort(proj[i])
        var_tot = float(np.var(vals))
        if var_tot < 1e-12:
            otsu_etas.append(0.0)
            continue
        m = len(vals)
        csum = np.cumsum(vals)
        tot_sum = csum[-1]
        k = np.arange(1, m, dtype=np.float64)
        w0 = k / m
        w1 = 1.0 - w0
        mu0 = csum[:-1] / k
        mu1 = (tot_sum - csum[:-1]) / (m - k)
        between = w0 * w1 * (mu0 - mu1) ** 2
        otsu_etas.append(float(np.max(between) / (var_tot + 1e-12)))
    mean_eta = float(np.mean(otsu_etas))
    u_otsu = float(np.clip(1.0 - mean_eta, 0.0, 1.0))

    return {
        "n_train": int(n_img),
        "S_sp": round(s_sp, 5),
        "E_erg2": round(e_erg2, 5),
        "E_erg4": round(e_erg4, 5),
        "E_cb": round(e_cb, 5),
        "H_intra": round(h_intra, 5),
        "U_otsu": round(u_otsu, 5),
        "alpha_cur_v2": round(0.60 * (s_sp ** 2), 5),
    }


def run_stage_diag(device: torch.device) -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bb_r18 = BackboneExtractor("resnet18", device)
    bb_wrn = BackboneExtractor("wide_resnet50", device)

    records = {}
    print(
        f"{'Category':18s} | {'S_sp':>5s} {'Erg2':>5s} {'Erg4':>5s} {'E_cb':>5s} {'Hint':>5s} {'Uots':>5s} "
        f"| {'a_v2':>5s} | {'WRN S_sp':>8s} {'Erg2':>5s} {'Erg4':>5s}",
        flush=True,
    )
    print("-" * 100, flush=True)
    for ds, cat in ALL_24_ITEMS:
        ck = f"{ds}/{cat}"
        (tr,) = load_category_flex(ds, cat, train_only=True)
        sp_r18 = batched_extract(bb_r18, tr, device)
        sp_wrn = batched_extract(bb_wrn, tr, device)
        d_r18 = compute_train_only_factors(sp_r18)
        d_wrn = compute_train_only_factors(sp_wrn)
        records[ck] = {"dataset": ds, "category": cat, "resnet18": d_r18, "wide_resnet50": d_wrn}
        print(
            f"{ck:18s} | {d_r18['S_sp']:5.3f} {d_r18['E_erg2']:5.3f} {d_r18['E_erg4']:5.3f} "
            f"{d_r18['E_cb']:5.3f} {d_r18['H_intra']:5.3f} {d_r18['U_otsu']:5.3f} "
            f"| {d_r18['alpha_cur_v2']:5.3f} |    {d_wrn['S_sp']:5.3f} {d_wrn['E_erg2']:5.3f} {d_wrn['E_erg4']:5.3f}",
            flush=True,
        )
        del tr, sp_r18, sp_wrn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {"experiment": "train_only_stationarity_diagnostic_24cats", "elapsed_sec": round(time.time() - t0, 2), "categories": records}
    DIAG_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DIAG DONE] Saved {DIAG_JSON} ({out['elapsed_sec']}s)", flush=True)


def score_variant(tr_f: torch.Tensor, te_f: torch.Tensor, masks: np.ndarray, lb: np.ndarray, device: torch.device) -> dict:
    bank = sample_patches_and_coreset(tr_f, target_n=2048, seed=42, device=device)
    img_s, maps = score_images(te_f, bank, device)
    i_auc = exact_auroc_np(lb, img_s) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    del bank, maps
    return {
        "image_auroc": round(i_auc, 2),
        "pixel_auroc": round(p_auc * 100.0, 2),
        "pixel_ap": round(p_ap * 100.0, 2),
        "aupro_30": round(aupro, 2),
    }


def run_stage_eval(device: torch.device, candidates_spec: list[tuple[str, str]]) -> None:
    """
    candidates_spec: list of (name, formula_tag) matching natural closed-form train-only rules.
    Evaluates on MVTec Textures-5 + screw + MPDD-6 for BOTH ResNet-18 and WideResNet-50.
    """
    t0 = time.time()
    diag_data = json.loads(DIAG_JSON.read_text(encoding="utf-8"))["categories"]
    bb_r18 = BackboneExtractor("resnet18", device)
    bb_wrn = BackboneExtractor("wide_resnet50", device)

    def eval_formula(f_dict: dict, tag: str) -> float:
        s = f_dict["S_sp"]
        e2 = f_dict["E_erg2"]
        e4 = f_dict["E_erg4"]
        ecb = f_dict["E_cb"]
        hi = f_dict["H_intra"]
        if tag == "cur_v2":
            return 0.60 * (s ** 2)
        if tag == "cand_erg2":
            return 0.60 * ((s * e2) ** 2)
        if tag == "cand_erg4":
            return 0.60 * ((s * e4) ** 2)
        if tag == "cand_erg4_ec":
            return 0.60 * ((s * e4 * ecb) ** 2)
        if tag == "cand_erg2_pow2":
            return 0.60 * (s ** 2) * (e2 ** 4)
        if tag == "cand_erg4_pow2":
            return 0.60 * (s ** 2) * (e4 ** 4)
        if tag == "cand_erg2_hintra":
            return 0.60 * ((s * e2 * min(1.0, hi * 2.0)) ** 2)
        if tag == "cand_coh_h2":
            return 0.60 * ((s * hi) ** 2)
        if tag == "cand_coh_h4":
            return 0.60 * ((s * (hi ** 2)) ** 2)
        if tag == "cand_coh_margin2":
            return 0.60 * ((s * max(0.0, 2.0 * hi - 1.0)) ** 2)
        raise ValueError(f"Unknown formula tag: {tag}")

    per_cat = {}
    for ds, cat in FAST_12_ITEMS:
        ck = f"{ds}/{cat}"
        tr, te, mk, lb, _ = load_category_flex(ds, cat, train_only=False)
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

        cat_res = {"alphas": {"resnet18": {}, "wide_resnet50": {}}, "resnet18": {}, "wide_resnet50": {}}
        for arch_name, bb in [("resnet18", bb_r18), ("wide_resnet50", bb_wrn)]:
            sp_tr = batched_extract(bb, tr, device)
            sp_te = batched_extract(bb, te, device)
            factors = diag_data[ck][arch_name]

            # Edge Base
            cat_res[arch_name]["Edge_Base"] = score_variant(sp_tr, sp_te, masks, lb, device)
            # Current v2 + Candidates
            for cname, ctag in [("Current_v2", "cur_v2")] + candidates_spec:
                ac = eval_formula(factors, ctag)
                cat_res["alphas"][arch_name][cname] = round(ac, 5)
                tr_f = combine_spatial_optical(sp_tr, opt_tr, ac)
                te_f = combine_spatial_optical(sp_te, opt_te, ac)
                cat_res[arch_name][cname] = score_variant(tr_f, te_f, masks, lb, device)
                del tr_f, te_f
            del sp_tr, sp_te

        per_cat[ck] = cat_res
        r_b = cat_res["resnet18"]["Edge_Base"]
        r_v = cat_res["resnet18"]["Current_v2"]
        c1_name = candidates_spec[0][0]
        r_c = cat_res["resnet18"][c1_name]
        print(
            f"  [{ck:18s}] R18 Base={r_b['image_auroc']:6.2f}/{r_b['pixel_ap']:5.2f} | "
            f"v2(a={cat_res['alphas']['resnet18']['Current_v2']:.3f})={r_v['image_auroc']:6.2f}/{r_v['pixel_ap']:5.2f} | "
            f"{c1_name}(a={cat_res['alphas']['resnet18'][c1_name]:.3f})={r_c['image_auroc']:6.2f}/{r_c['pixel_ap']:5.2f}",
            flush=True,
        )
        del tr, te, mk, masks, opt_tr, opt_te
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Summarize subsets + acceptance red-line check
    all_models = ["Edge_Base", "Current_v2"] + [c[0] for c in candidates_spec]
    tex_keys = [f"mvtec/{c}" for c in MVTEC_TEXTURES]
    mpdd_keys = [f"mpdd/{c}" for c in MPDD_CATS]
    summary = {}
    for arch_name in ["resnet18", "wide_resnet50"]:
        summary[arch_name] = {}
        for grp_name, keys in [("Textures_5", tex_keys), ("Screw_1", ["mvtec/screw"]), ("MPDD_6", mpdd_keys)]:
            summary[arch_name][grp_name] = {}
            for m_name in all_models:
                summary[arch_name][grp_name][m_name] = {
                    met: round(float(np.mean([per_cat[ck][arch_name][m_name][met] for ck in keys])), 2)
                    for met in ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]
                }

    out = {
        "experiment": "fast_12cat_stationarity_gate_prevalidation",
        "candidates": candidates_spec,
        "summary": summary,
        "per_category": per_cat,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    EVAL_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[EVAL DONE] Saved {EVAL_JSON} ({out['elapsed_sec']}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["diag", "eval"], required=True)
    parser.add_argument("--candidates", type=str, default="Erg2:cand_erg2,Erg4:cand_erg4,Erg4_Pow2:cand_erg4_pow2")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.stage == "diag":
        run_stage_diag(device)
    else:
        specs = [tuple(item.split(":")) for item in args.candidates.split(",")]
        run_stage_eval(device, specs)


if __name__ == "__main__":
    main()
