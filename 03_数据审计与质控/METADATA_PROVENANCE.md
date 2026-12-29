# Experimental Metadata & Provenance Audit (Phase 0 / Gate 0)

Generated automatically by `03_数据审计与质控/01_audit_datasets.py`.

## 1. Study Population vs. Sampling Frame (REFORMS 1a–1b, 3b)
- **Target Population**: Real-world industrial optical surface inspection under specular glare, anisotropic textures, fine scratches/cracks, and arbitrary object rotation on CPU/edge hardware.
- **Actual Sampling Frame**: Public MVTec AD (15 object/texture categories) and BTech Anomaly Detection (BTAD, 3 real industrial RGB products) fixed train/test benchmarks evaluated at `256x256` spatial grid (`32x32` patch resolution).

## 2. Three-Tier Metadata & Provenance Audit Table

| Category | Recorded / Adopted Value | Evidence Source / Verification Basis | Certainty Tier |
| :--- | :--- | :--- | :--- |
| MVTec AD cohort (15 categories) | `5354` images (`3629` train good, `467` test good, `1258` test defect) | Directly scanned via PIL + MD5 in `dataset_audit.json` (`0` corrupt, `0` MD5 overlaps) | ✅ Verified/Measured |
| BTAD cohort (3 categories: 01, 02, 03) | `2540` images (`1799` train ok, `451` test ok, `290` test defect) | Directly scanned via PIL + MD5 in `dataset_audit.json` (`0` corrupt, `0` MD5 overlaps) | ✅ Verified/Measured |
| Ground-truth mask pairing | 100% 1-to-1 pixel mask pairing for every defective test image (`0` missing masks) | Verified across `.png`/`.bmp` filenames in `ground_truth/` | ✅ Verified/Measured |
| Image resolution & normalization | Resized to `256x256` RGB `[0, 1]`; purely per-image homomorphic + median/MAD scale normalization | Enforced identically in `ri_specad.py`; verified by differential probe (`0.00e+00`) | ✅ Verified/Measured |
| Backbones (WideResNet50 / ResNet18 / MobileNetV3) | Frozen ImageNet-1K pretrained weights (`layer2` + `layer3`), zero fine-tuning on AD images | Local torchvision checkpoints verified | ✅ Verified/Measured |
| Optical illumination / camera lens parameters | Controlled lab / conveyor lighting in public releases; exact lux/NA/exposure metadata absent | Not bundled in MVTec AD / BTAD public archives; stress-tested synthetically in Phase 2 (`blur/glare/rot`) | ❌ Unrecorded in Public Release |
| Public split representativeness | Standard benchmark train/test splits; no unseen factory shift within same category | Mitigated via cross-benchmark evaluation (MVTec + BTAD) & synthetic optical degradations | ⚠️ Public Benchmark Assumed |

## 3. Category Inventory Summary

| Dataset | Category | Native H×W | Mode | Train Good | Test Good | Test Defect | MD5 Overlap |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| MVTec AD | `bottle` | 900x900 | RGB | 209 | 20 | 63 | 0 |
| MVTec AD | `cable` | 1024x1024 | RGB | 224 | 58 | 92 | 0 |
| MVTec AD | `capsule` | 1000x1000 | RGB | 219 | 23 | 109 | 0 |
| MVTec AD | `carpet` | 1024x1024 | RGB | 280 | 28 | 89 | 0 |
| MVTec AD | `grid` | 1024x1024 | L | 264 | 21 | 57 | 0 |
| MVTec AD | `hazelnut` | 1024x1024 | RGB | 391 | 40 | 70 | 0 |
| MVTec AD | `leather` | 1024x1024 | RGB | 245 | 32 | 92 | 0 |
| MVTec AD | `metal_nut` | 700x700 | RGB | 220 | 22 | 93 | 0 |
| MVTec AD | `pill` | 800x800 | RGB | 267 | 26 | 141 | 0 |
| MVTec AD | `screw` | 1024x1024 | L | 320 | 41 | 119 | 0 |
| MVTec AD | `tile` | 840x840 | RGB | 230 | 33 | 84 | 0 |
| MVTec AD | `toothbrush` | 1024x1024 | RGB | 60 | 12 | 30 | 0 |
| MVTec AD | `transistor` | 1024x1024 | RGB | 213 | 60 | 40 | 0 |
| MVTec AD | `wood` | 1024x1024 | RGB | 247 | 19 | 60 | 0 |
| MVTec AD | `zipper` | 1024x1024 | L | 240 | 32 | 119 | 0 |
| BTAD | `01` | 1600x1600 | RGB | 400 | 21 | 49 | 0 |
| BTAD | `02` | 600x600 | RGB | 399 | 30 | 200 | 0 |
| BTAD | `03` | 600x800 | RGB | 1000 | 400 | 41 | 0 |
