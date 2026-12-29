# RI-SpecAD v4: Zero-Constant Hypersphere Equipartition & Physics-Gated Spectral-Phase Edge Anomaly Detection

Official reproducible repository for our *Optics and Lasers in Engineering* (Elsevier) manuscript evaluating **RI-SpecAD v4** across **24 industrial optical surface categories (9,240 images)** from MVTec AD (15), BTAD (3), and MPDD (6).

## Key Features (Mainline v4)
- **Zero-Parameter D₄-Equivariant Optical Kernel (8-d):** LOOO-pruned log-homomorphic reflectance + 3-band annular FFT + excess-noise regularized phase-only transform (`EN-PHOT`, `γ = 4.0`). Worst relative D₄ error: `7.34×10⁻⁵`; differential test-leakage probe: `0.00`.
- **Zero-Constant Unit-Hypersphere Equipartition Gate (`Theory_T1`):** $\rho_c = S_{\text{sp}} H_{\text{intra}},\;\alpha_c^* = \rho_c^2 / (2 - \rho_c^2)$ balancing 8-d optical and 384-d/72-d spatial features strictly from normal training images (zero labels, zero empirical constants).
- **Physics-Gated Noise Purification (`P1_Guided`):** Train-calibrated Immerkaer ceiling gating a reflect-padded 5×5 self-guided filter (`100%` noise trigger, `0.0%–1.1%` clean zero-copy bypass, `+2.85 ms` CPU-8T overhead, `+0.0 MB` extra weights).
- **Single-Image Floor Self-Calibration (`Mech C: raw32_sub_p25`):** Cuts fixed Clean-p95 threshold false-positive rates from `78.9% -> 13.8%` (defocus blur), `77.9% -> 16.9%` (sensor noise), and `94.3% -> 23.6%` (unseen OOD Gaussian `σ = 0.06`).
- **Real-Time Edge CPU Throughput (Idle, 256×256 Full-Map):** `50.42 FPS` (`19.83 ms`, `4.29 MB`) on MobileNetV3-Small and `29.43 FPS` (`33.98 ms`, `13.72 MB`) on ResNet-18, with `1.13–2.02 s` per-category GPU setup.

## Repository Structure
- `03_数据审计与质控/` — Dataset downloaders, CRC/MD5 zero-leakage audits, and provenance table.
- `04_Python分析与建模/` — Core `ri_specad.py` engine, invariance/leakage audits (`29`), Overall-24 benchmark (`30`), degradation/OOD/few-shot benchmark (`31`), clean idle latency benchmark (`32`), publication figure generator (`33`), and automated Elsevier OLE `.docx` builder (`34`).
- `05_实验结果/` — Locked machine-readable JSON result logs (all verified `has_nan_or_inf = False`).
- `06_论文写作/Submission_Figures_v4/` — 300 DPI PNG and vector PDF publication figures plus mandatory `Graphical_Abstract.png`.
- `06_论文写作/OLE_Submission_v4/` — Synchronized submission `.docx` files (`Manuscript_EN_Submission.docx`, `Title_Page_Editable.docx`, `Highlights.docx`, `Supplementary_Material.docx`, `Cover_Letter.docx`, `Manuscript_ZH_Chinese.docx`, `Manuscript_Bilingual_Reference.docx`).

## Quick Reproduction
```powershell
# 1. Core v4 invariance & zero-leakage audit
python 04_Python分析与建模/29_verify_invariance_and_leakage_v4.py

# 2. Overall-24 clean benchmark, 3-seed stability, & 200-perm Y-scrambling
python 04_Python分析与建模/30_run_v4_overall24_benchmark.py

# 3. Robustness (5 std + 2 unseen OOD noises), fixed-threshold drift & few-shot
python 04_Python分析与建模/31_run_v4_robustness_ood_fewshot_latency.py

# 4. Pure idle latency & 200-image build audit
python 04_Python分析与建模/32_benchmark_v4_idle_latency.py

# 5. Regenerate all figures & OLE submission package
python 04_Python分析与建模/33_generate_v4_ole_figures.py
python 04_Python分析与建模/34_build_ole_submission_package.py
```

## Extensibility Hook (Future External Micro-Capture Dataset)
To integrate a real camera micro-capture validation cohort later with zero code refactoring, write summary results to `05_实验结果/external_microcapture_v4.json` (`summary_en`, `summary_zh`, `table_headers`, `table_rows`, `col_widths`) and re-run `34_build_ole_submission_package.py` to automatically insert Section 3.6 and Table 6 across all manuscript versions.
