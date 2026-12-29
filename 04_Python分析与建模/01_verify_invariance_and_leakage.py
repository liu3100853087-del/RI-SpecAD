from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ri_specad import (
    BackboneExtractor,
    combine_spatial_optical,
    compute_adaptive_alpha,
    estimate_train_noise_baseline,
    extract_optical_freq_v1_cartesian,
    extract_optical_freq_v2_ri,
    extract_optical_minimal_enphot,
    greedy_coreset_subsample,
    load_ad_category,
    score_images,
    set_seed,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
RESULTS_DIR = ROOT / "05_实验结果"


def _apply_d4(t: torch.Tensor, gid: int) -> torch.Tensor:
    if gid == 0:
        return t
    if gid in (1, 2, 3):
        return torch.rot90(t, gid, (-2, -1))
    tf = torch.flip(t, (-1,))
    return tf if gid == 4 else torch.rot90(tf, gid - 4, (-2, -1))


def run_rotation_equivariance_audit(device: torch.device) -> dict:
    _, te_imgs, _, _, _ = load_ad_category("mvtec", RAW_DIR, "screw", img_size=256)
    sample = te_imgs[:20].to(device)
    d4_names = ["id", "rot_90", "rot_180", "rot_270", "hflip", "hflip_rot90", "hflip_rot180", "hflip_rot270"]

    out = {}
    configs = [
        ("v1_cartesian", lambda x: extract_optical_freq_v1_cartesian(x, (32, 32))),
        ("legacy_v2_with_st_lap", lambda x: extract_optical_freq_v2_ri(x, (32, 32))),
        ("ri_specad_v2_enphot", lambda x: extract_optical_minimal_enphot(x, sigma_base=0.01, gamma=4.0, phot_mode="en_phot", grid_hw=(32, 32))),
    ]
    for name, fn in configs:
        base_f = fn(sample)
        per_d4 = {}
        max_rel_errs = []
        min_cos_sims = []
        for gid in range(1, 8):
            x_rot = _apply_d4(sample, gid)
            f_rot_in = fn(x_rot)
            f_rot_out = _apply_d4(base_f, gid)

            diff = f_rot_in - f_rot_out
            rel_err = float(torch.linalg.norm(diff) / (torch.linalg.norm(f_rot_out) + 1e-12))
            cos_sim = float(torch.sum(f_rot_in * f_rot_out, dim=1).mean().item())
            max_abs = float(diff.abs().max().item())
            per_d4[d4_names[gid]] = {
                "rel_l2_err": round(rel_err, 8),
                "max_abs_err": round(max_abs, 8),
                "mean_patch_cos_sim": round(cos_sim, 8),
            }
            max_rel_errs.append(rel_err)
            min_cos_sims.append(cos_sim)
        # Keep backward-compatible per_angle aliases + full per_d4 breakdown
        out[name] = {
            "n_images": len(sample),
            "feat_dim": int(base_f.shape[1]),
            "per_d4": per_d4,
            "per_angle": {k: per_d4[k] for k in ["rot_90", "rot_180", "rot_270"]},
            "worst_rel_l2_err": round(max(max_rel_errs), 8),
            "worst_patch_cos_sim": round(min(min_cos_sims), 8),
        }
    return out


@torch.no_grad()
def run_differential_leakage_probe(device: torch.device) -> dict:
    set_seed(42)
    tr_imgs, te_imgs, _, _, _ = load_ad_category("mvtec", RAW_DIR, "metal_nut", img_size=256)
    tr_sub = tr_imgs[:24]
    te_sub = te_imgs[:16].clone()

    bb = BackboneExtractor("resnet18", device)

    def extract_grid_v2(imgs: torch.Tensor, sigma_b: float, alpha_c: float, sp_pre: torch.Tensor | None = None):
        sp = bb(imgs.to(device)) if sp_pre is None else sp_pre.to(device)
        opt = extract_optical_minimal_enphot(imgs.to(device), sigma_base=sigma_b, gamma=4.0, phot_mode="en_phot", grid_hw=(32, 32))
        return combine_spatial_optical(sp, opt, alpha_c)

    def run_once(te_tensor: torch.Tensor):
        sigma_base_c = estimate_train_noise_baseline(tr_sub, device, q=0.90, batch_size=16)
        sp_tr = bb(tr_sub.to(device))
        s_sp, alpha_c = compute_adaptive_alpha(sp_tr, mode="quad_060")
        tr_f = extract_grid_v2(tr_sub, sigma_base_c, alpha_c, sp_pre=sp_tr)
        all_p = tr_f.permute(0, 2, 3, 1).reshape(-1, tr_f.shape[1])
        bank = greedy_coreset_subsample(all_p, target_n=1024, seed=42)

        te_f = extract_grid_v2(te_tensor, sigma_base_c, alpha_c)
        img_s, maps = score_images(te_f, bank, device)
        return sigma_base_c, s_sp, alpha_c, bank.cpu().numpy(), img_s, maps

    sig_a, ssp_a, alp_a, bank_a, s_a, m_a = run_once(te_sub)

    te_pert = te_sub.clone()
    te_pert[0] = torch.clamp(1.0 - te_pert[0] * 0.5 + 0.25, 0.0, 1.0)
    sig_b, ssp_b, alp_b, bank_b, s_b, m_b = run_once(te_pert)

    max_diff_sigma = float(abs(sig_b - sig_a))
    max_diff_ssp = float(abs(ssp_b - ssp_a))
    max_diff_alpha = float(abs(alp_b - alp_a))
    max_diff_bank = float(np.max(np.abs(bank_b - bank_a)))
    max_diff_other_scores = float(np.max(np.abs(s_b[1:] - s_a[1:])))
    max_diff_other_maps = float(np.max(np.abs(m_b[1:] - m_a[1:])))
    probe_target_delta = float(np.abs(s_b[0] - s_a[0]))

    passed = (
        max_diff_sigma == 0.0
        and max_diff_ssp == 0.0
        and max_diff_alpha == 0.0
        and max_diff_bank == 0.0
        and max_diff_other_scores == 0.0
        and max_diff_other_maps == 0.0
        and probe_target_delta > 0.0
    )
    return {
        "train_only_sigma_base": round(sig_a, 6),
        "train_only_S_sp": round(ssp_a, 6),
        "train_only_alpha_c": round(alp_a, 6),
        "max_diff_sigma_base": max_diff_sigma,
        "max_diff_s_sp": max_diff_ssp,
        "max_diff_alpha_c": max_diff_alpha,
        "max_diff_bank": max_diff_bank,
        "max_diff_other_test_scores": max_diff_other_scores,
        "max_diff_other_test_maps": max_diff_other_maps,
        "perturbed_sample0_score_delta": round(probe_target_delta, 6),
        "passed": passed,
    }


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Upgraded Phase 1 Invariance & Leakage Audit on {device}", flush=True)

    rot_res = run_rotation_equivariance_audit(device)
    print("\n[Test 1: Full D4 Equivariance (7 transforms x 20 MVTec screw images)]", flush=True)
    for k in ["v1_cartesian", "legacy_v2_with_st_lap", "ri_specad_v2_enphot"]:
        print(f"  {k:22s}: worst_rel_l2_err={rot_res[k]['worst_rel_l2_err']:.8f}, min_cos={rot_res[k]['worst_patch_cos_sim']:.8f}", flush=True)

    leak_res = run_differential_leakage_probe(device)
    print("\n[Test 2: Full-Pipeline Differential Perturbation Leakage Probe on metal_nut]", flush=True)
    print(
        f"  max_diff_sigma_base={leak_res['max_diff_sigma_base']:.1e}, "
        f"max_diff_s_sp={leak_res['max_diff_s_sp']:.1e}, "
        f"max_diff_alpha_c={leak_res['max_diff_alpha_c']:.1e}, "
        f"max_diff_bank={leak_res['max_diff_bank']:.1e}, "
        f"max_diff_other_scores={leak_res['max_diff_other_test_scores']:.1e}, "
        f"max_diff_other_maps={leak_res['max_diff_other_test_maps']:.1e}, "
        f"passed={leak_res['passed']}",
        flush=True,
    )

    assert rot_res["ri_specad_v2_enphot"]["worst_rel_l2_err"] < 1e-3, f"ri_specad_v2_enphot failed D4: {rot_res['ri_specad_v2_enphot']}"
    assert leak_res["passed"], f"Differential leakage probe failed: {leak_res}"

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "rotation_equivariance": rot_res,
        "differential_leakage_probe": leak_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "invariance_and_leakage_audit.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Audit saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
