from __future__ import annotations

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
    apply_p1_guided_purify,
    combine_spatial_optical,
    compute_adaptive_alpha_details,
    compute_floor_calibrated_score,
    estimate_pixel_immerkaer_sigma,
    estimate_train_noise_baseline,
    estimate_train_pixel_noise_baseline,
    extract_optical_minimal_enphot,
    greedy_coreset_subsample,
    guided_filter_5x5_single,
    load_ad_category,
    score_images_v4,
    set_seed,
)

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
RESULTS_DIR = ROOT / "05_实验结果"


def _apply_d4(t: torch.Tensor, gid: int) -> torch.Tensor:
    if gid == 0:
        return t
    if gid in (1, 2, 3):
        return torch.rot90(t, gid, (-2, -1))
    tf = torch.flip(t, (-1,))
    return tf if gid == 4 else torch.rot90(tf, gid - 4, (-2, -1))


@torch.no_grad()
def run_d4_audit(device: torch.device) -> dict:
    _, te_imgs, _, _, _ = load_ad_category("mvtec", RAW_DIR, "screw", img_size=256)
    sample = te_imgs[:20].to(device)
    g = torch.Generator(device=device).manual_seed(42)
    sample_noisy = torch.clamp(sample + 0.05 * torch.randn(sample.shape, generator=g, device=device), 0.0, 1.0)
    d4_names = ["id", "rot_90", "rot_180", "rot_270", "hflip", "hflip_rot90", "hflip_rot180", "hflip_rot270"]

    bb = BackboneExtractor("resnet18", device)
    sp_base = bb(sample)
    s0, h0, a0 = compute_adaptive_alpha_details(sp_base, mode="theory_t1")
    opt_base = extract_optical_minimal_enphot(sample, sigma_base=0.01, gamma=4.0, phot_mode="en_phot", grid_hw=(32, 32))
    sig_pix0 = estimate_pixel_immerkaer_sigma(sample_noisy)
    p1_base = torch.cat([guided_filter_5x5_single(sample_noisy[i:i + 1], 0.05) for i in range(len(sample_noisy))], dim=0)

    torch.manual_seed(42)
    d32_base = np.random.rand(len(sample), 32, 32).astype(np.float32)
    sc_cal0 = compute_floor_calibrated_score(d32_base, q=25.0)

    per_d4 = {}
    max_s_diff = 0.0
    max_h_diff = 0.0
    max_a_diff = 0.0
    max_sig_pix_diff = 0.0
    max_p1_rel_l2 = 0.0
    max_opt_rel_l2 = 0.0
    min_opt_cos = 1.0
    max_mechc_diff = 0.0

    for gid in range(1, 8):
        s_g, h_g, a_g = compute_adaptive_alpha_details(_apply_d4(sp_base, gid), mode="theory_t1")
        max_s_diff = max(max_s_diff, abs(s_g - s0))
        max_h_diff = max(max_h_diff, abs(h_g - h0))
        max_a_diff = max(max_a_diff, abs(a_g - a0))

        x_rot = _apply_d4(sample, gid)
        opt_rot_in = extract_optical_minimal_enphot(x_rot, sigma_base=0.01, gamma=4.0, phot_mode="en_phot", grid_hw=(32, 32))
        opt_rot_out = _apply_d4(opt_base, gid)
        rel_err_opt = float(torch.linalg.norm(opt_rot_in - opt_rot_out) / (torch.linalg.norm(opt_rot_out) + 1e-12))
        cos_sim_opt = float(torch.sum(opt_rot_in * opt_rot_out, dim=1).mean().item())
        max_opt_rel_l2 = max(max_opt_rel_l2, rel_err_opt)
        min_opt_cos = min(min_opt_cos, cos_sim_opt)

        xn_rot = _apply_d4(sample_noisy, gid)
        sig_pix_g = estimate_pixel_immerkaer_sigma(xn_rot)
        sig_diff = float(torch.max(torch.abs(sig_pix_g - sig_pix0)).item())
        max_sig_pix_diff = max(max_sig_pix_diff, sig_diff)

        p1_rot_in = torch.cat([guided_filter_5x5_single(xn_rot[i:i + 1], 0.05) for i in range(len(xn_rot))], dim=0)
        p1_rot_out = _apply_d4(p1_base, gid)
        rel_err_p1 = float(torch.linalg.norm(p1_rot_in - p1_rot_out) / (torch.linalg.norm(p1_rot_out) + 1e-12))
        max_p1_rel_l2 = max(max_p1_rel_l2, rel_err_p1)

        d32_rot = _apply_d4(torch.from_numpy(d32_base), gid).numpy()
        sc_cal_g = compute_floor_calibrated_score(d32_rot, q=25.0)
        mechc_diff = float(np.max(np.abs(sc_cal_g - sc_cal0)))
        max_mechc_diff = max(max_mechc_diff, mechc_diff)

        per_d4[d4_names[gid]] = {
            "opt_rel_l2_err": round(rel_err_opt, 8),
            "opt_cos_sim": round(cos_sim_opt, 8),
            "p1_guided_rel_l2_err": round(rel_err_p1, 9),
            "sig_pix_max_abs_diff": float(f"{sig_diff:.2e}"),
            "mechc_score_max_abs_diff": float(mechc_diff),
            "h_intra_abs_diff": round(abs(h_g - h0), 10),
            "alpha_t1_abs_diff": round(abs(a_g - a0), 10),
        }

    del bb
    return {
        "n_images": len(sample),
        "baseline_s_sp": round(s0, 6),
        "baseline_h_intra": round(h0, 6),
        "baseline_alpha_theory_t1": round(a0, 6),
        "h_intra_feature_grid_max_abs_diff": round(max_h_diff, 10),
        "s_sp_feature_grid_max_abs_diff": round(max_s_diff, 10),
        "alpha_t1_feature_grid_max_abs_diff": round(max_a_diff, 10),
        "pixel_immerkaer_max_abs_diff": float(f"{max_sig_pix_diff:.2e}"),
        "p1_guided_worst_rel_l2_err": float(f"{max_p1_rel_l2:.2e}"),
        "mechc_raw32_p25_max_abs_diff": float(max_mechc_diff),
        "opt_worst_rel_l2_err": round(max_opt_rel_l2, 8),
        "opt_worst_patch_cos_sim": round(min_opt_cos, 8),
        "passed": bool(
            max_h_diff < 1e-6
            and max_a_diff < 1e-6
            and max_sig_pix_diff < 1e-6
            and max_p1_rel_l2 < 1e-5
            and max_mechc_diff == 0.0
            and max_opt_rel_l2 <= 1e-4
        ),
        "per_d4": per_d4,
    }


@torch.no_grad()
def run_leakage_probe(device: torch.device) -> dict:
    set_seed(42)
    tr_imgs, te_imgs, _, _, _ = load_ad_category("mvtec", RAW_DIR, "metal_nut", img_size=256)
    tr_sub = tr_imgs[:24]
    te_sub = te_imgs[:16].clone()
    bb = BackboneExtractor("resnet18", device)

    def run_once(te_tensor: torch.Tensor):
        sig_pix_b = estimate_train_pixel_noise_baseline(tr_sub, device, q=0.95, batch_size=16)
        sig_b = estimate_train_noise_baseline(tr_sub, device, q=0.90, batch_size=16)
        sp_tr = bb(tr_sub.to(device))
        ssp, hin, alp = compute_adaptive_alpha_details(sp_tr, mode="theory_t1")
        opt_tr = extract_optical_minimal_enphot(tr_sub.to(device), sigma_base=sig_b, gamma=4.0, phot_mode="en_phot", grid_hw=(32, 32))
        tr_f = combine_spatial_optical(sp_tr, opt_tr, alp)
        all_p = tr_f.permute(0, 2, 3, 1).reshape(-1, tr_f.shape[1])
        bank = greedy_coreset_subsample(all_p, target_n=1024, seed=42)

        te_pur, trig_r = apply_p1_guided_purify(te_tensor.to(device), sigma_base_pix=sig_pix_b, gate_mult=1.25)
        sp_te = bb(te_pur)
        opt_te = extract_optical_minimal_enphot(te_pur, sigma_base=sig_b, gamma=4.0, phot_mode="en_phot", grid_hw=(32, 32))
        te_f = combine_spatial_optical(sp_te, opt_te, alp)
        s_sm, s_cal, maps, _ = score_images_v4(te_f, bank, device)
        return sig_pix_b, sig_b, ssp, hin, alp, bank.cpu().numpy(), trig_r, s_sm, s_cal, maps

    spix_a, sig_a, ssp_a, hin_a, alp_a, bank_a, trig_a, sm_a, cal_a, m_a = run_once(te_sub)
    te_pert = te_sub.clone()
    g = torch.Generator().manual_seed(99)
    te_pert[0] = torch.clamp(te_pert[0] + 0.06 * torch.randn(te_pert[0].shape, generator=g), 0.0, 1.0)
    spix_b, sig_b, ssp_b, hin_b, alp_b, bank_b, trig_b, sm_b, cal_b, m_b = run_once(te_pert)

    del bb
    out = {
        "train_only_sigma_base_pix": round(spix_a, 6),
        "train_only_sigma_base": round(sig_a, 6),
        "train_only_S_sp": round(ssp_a, 6),
        "train_only_H_intra": round(hin_a, 6),
        "train_only_alpha_t1": round(alp_a, 6),
        "p1_trig_rate_clean_sub": round(trig_a, 4),
        "p1_trig_rate_perturbed_sample0": round(trig_b, 4),
        "max_diff_sigma_base_pix": float(abs(spix_b - spix_a)),
        "max_diff_sigma_base": float(abs(sig_b - sig_a)),
        "max_diff_s_sp": float(abs(ssp_b - ssp_a)),
        "max_diff_h_intra": float(abs(hin_b - hin_a)),
        "max_diff_alpha_t1": float(abs(alp_b - alp_a)),
        "max_diff_bank": float(np.max(np.abs(bank_b - bank_a))),
        "max_diff_other_test_scores_sm": float(np.max(np.abs(sm_b[1:] - sm_a[1:]))),
        "max_diff_other_test_scores_cal": float(np.max(np.abs(cal_b[1:] - cal_a[1:]))),
        "max_diff_other_test_maps": float(np.max(np.abs(m_b[1:] - m_a[1:]))),
        "perturbed_sample0_score_sm_delta": round(float(abs(sm_b[0] - sm_a[0])), 6),
        "perturbed_sample0_score_cal_delta": round(float(abs(cal_b[0] - cal_a[0])), 6),
    }
    out["passed"] = bool(
        out["max_diff_sigma_base_pix"] == 0.0
        and out["max_diff_sigma_base"] == 0.0
        and out["max_diff_s_sp"] == 0.0
        and out["max_diff_h_intra"] == 0.0
        and out["max_diff_alpha_t1"] == 0.0
        and out["max_diff_bank"] == 0.0
        and out["max_diff_other_test_scores_sm"] == 0.0
        and out["max_diff_other_test_scores_cal"] == 0.0
        and out["max_diff_other_test_maps"] == 0.0
        and out["perturbed_sample0_score_sm_delta"] > 0.0
        and out["perturbed_sample0_score_cal_delta"] > 0.0
    )
    return out


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Mainline v4 (Theory_T1 + P1_Guided + Mech C) D4 & Zero-Leakage Audit on {device}", flush=True)

    d4_res = run_d4_audit(device)
    leak_res = run_leakage_probe(device)
    assert d4_res["passed"], f"D4 audit failed: {d4_res}"
    assert leak_res["passed"], f"Leakage audit failed: {leak_res}"

    out = {
        "experiment": "RI_SpecAD_v4 (Theory_T1 + P1_Guided + Mech C) invariance & differential leakage audit",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "d4_audit": d4_res,
        "differential_leakage_probe": leak_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "invariance_and_leakage_audit_v4.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] opt_rel_l2={d4_res['opt_worst_rel_l2_err']:.8f} | p1_rel_l2={d4_res['p1_guided_worst_rel_l2_err']} "
        f"| mechc_diff={d4_res['mechc_raw32_p25_max_abs_diff']} | leakage_passed={leak_res['passed']} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
