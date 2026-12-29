from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
RESULTS_DIR = ROOT / "05_实验结果"
PROVENANCE_MD = ROOT / "03_数据审计与质控" / "METADATA_PROVENANCE.md"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

MVTEC_CATS = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]
BTAD_CATS = ["01", "02", "03"]


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def find_mask(gt_dir: Path, defect_name: str, stem: str) -> Path | None:
    d_sub = gt_dir / defect_name
    if not d_sub.exists():
        return None
    for cand in [f"{stem}_mask.png", f"{stem}.png", f"{stem}_mask.bmp", f"{stem}.bmp"]:
        p = d_sub / cand
        if p.exists():
            return p
    matches = sorted([p for p in d_sub.iterdir() if p.is_file() and p.stem.startswith(stem) and p.suffix.lower() in IMG_EXTS])
    return matches[0] if matches else None


def audit_category(dataset: str, cat_dir: Path) -> dict:
    train_dir = cat_dir / "train"
    train_sub = next((p for p in sorted(train_dir.iterdir()) if p.is_dir()), train_dir)
    train_files = sorted([p for p in train_sub.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])

    corrupt_files: list[str] = []
    sizes: set[tuple[int, int]] = set()
    modes: set[str] = set()
    train_md5: set[str] = set()
    test_md5: set[str] = set()

    for p in train_files:
        try:
            with Image.open(p) as im:
                im.load()
                sizes.add((im.height, im.width))
                modes.add(im.mode)
            train_md5.add(md5_file(p))
        except Exception:
            corrupt_files.append(str(p.relative_to(ROOT)))

    test_good_cnt = 0
    defect_types: dict[str, dict] = {}
    missing_masks: list[str] = []
    gt_dir = cat_dir / "ground_truth"

    for sub in sorted((cat_dir / "test").iterdir()):
        if not sub.is_dir():
            continue
        files = sorted([p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
        is_good = sub.name.lower() in ("good", "ok")
        if is_good:
            test_good_cnt += len(files)
        else:
            mask_ok = 0
            for p in files:
                mp = find_mask(gt_dir, sub.name, p.stem)
                if mp is None:
                    missing_masks.append(str(p.relative_to(ROOT)))
                else:
                    try:
                        with Image.open(mp) as mim:
                            mim.load()
                        mask_ok += 1
                    except Exception:
                        corrupt_files.append(str(mp.relative_to(ROOT)))
            defect_types[sub.name] = {"test_images": len(files), "gt_masks_valid": mask_ok}

        for p in files:
            try:
                with Image.open(p) as im:
                    im.load()
                    sizes.add((im.height, im.width))
                    modes.add(im.mode)
                test_md5.add(md5_file(p))
            except Exception:
                corrupt_files.append(str(p.relative_to(ROOT)))

    md5_overlap = len(train_md5 & test_md5)
    total_defect = sum(v["test_images"] for v in defect_types.values())
    return {
        "dataset": dataset,
        "category": cat_dir.name,
        "native_sizes_hw": [list(s) for s in sorted(sizes)],
        "color_modes": sorted(modes),
        "train_good": len(train_files),
        "test_good": test_good_cnt,
        "test_defect_total": total_defect,
        "defects": defect_types,
        "missing_masks": missing_masks,
        "corrupt_files": corrupt_files,
        "train_test_md5_overlap": md5_overlap,
        "total_images": len(train_files) + test_good_cnt + total_defect,
    }


def write_provenance_markdown(audit: dict) -> None:
    mv = audit["mvtec_ad"]
    bt = audit["btad"]
    lines = [
        "# Experimental Metadata & Provenance Audit (Phase 0 / Gate 0)",
        "",
        "Generated automatically by `03_数据审计与质控/01_audit_datasets.py`.",
        "",
        "## 1. Study Population vs. Sampling Frame (REFORMS 1a–1b, 3b)",
        "- **Target Population**: Real-world industrial optical surface inspection under specular glare, anisotropic textures, fine scratches/cracks, and arbitrary object rotation on CPU/edge hardware.",
        "- **Actual Sampling Frame**: Public MVTec AD (15 object/texture categories) and BTech Anomaly Detection (BTAD, 3 real industrial RGB products) fixed train/test benchmarks evaluated at `256x256` spatial grid (`32x32` patch resolution).",
        "",
        "## 2. Three-Tier Metadata & Provenance Audit Table",
        "",
        "| Category | Recorded / Adopted Value | Evidence Source / Verification Basis | Certainty Tier |",
        "| :--- | :--- | :--- | :--- |",
        f"| MVTec AD cohort (15 categories) | `{mv['total_images']}` images (`{mv['total_train']}` train good, `{mv['total_test_good']}` test good, `{mv['total_test_defect']}` test defect) | Directly scanned via PIL + MD5 in `dataset_audit.json` (`0` corrupt, `{mv['total_md5_overlaps']}` MD5 overlaps) | ✅ Verified/Measured |",
        f"| BTAD cohort (3 categories: 01, 02, 03) | `{bt['total_images']}` images (`{bt['total_train']}` train ok, `{bt['total_test_good']}` test ok, `{bt['total_test_defect']}` test defect) | Directly scanned via PIL + MD5 in `dataset_audit.json` (`0` corrupt, `{bt['total_md5_overlaps']}` MD5 overlaps) | ✅ Verified/Measured |",
        "| Ground-truth mask pairing | 100% 1-to-1 pixel mask pairing for every defective test image (`0` missing masks) | Verified across `.png`/`.bmp` filenames in `ground_truth/` | ✅ Verified/Measured |",
        "| Image resolution & normalization | Resized to `256x256` RGB `[0, 1]`; purely per-image homomorphic + median/MAD scale normalization | Enforced identically in `ri_specad.py`; verified by differential probe (`0.00e+00`) | ✅ Verified/Measured |",
        "| Backbones (WideResNet50 / ResNet18 / MobileNetV3) | Frozen ImageNet-1K pretrained weights (`layer2` + `layer3`), zero fine-tuning on AD images | Local torchvision checkpoints verified | ✅ Verified/Measured |",
        "| Optical illumination / camera lens parameters | Controlled lab / conveyor lighting in public releases; exact lux/NA/exposure metadata absent | Not bundled in MVTec AD / BTAD public archives; stress-tested synthetically in Phase 2 (`blur/glare/rot`) | ❌ Unrecorded in Public Release |",
        "| Public split representativeness | Standard benchmark train/test splits; no unseen factory shift within same category | Mitigated via cross-benchmark evaluation (MVTec + BTAD) & synthetic optical degradations | ⚠️ Public Benchmark Assumed |",
        "",
        "## 3. Category Inventory Summary",
        "",
        "| Dataset | Category | Native H×W | Mode | Train Good | Test Good | Test Defect | MD5 Overlap |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for grp_name, grp in [("MVTec AD", mv["categories"]), ("BTAD", bt["categories"])]:
        for cat, info in grp.items():
            hw_str = ", ".join(f"{h}x{w}" for h, w in info["native_sizes_hw"])
            mode_str = "/".join(info["color_modes"])
            lines.append(
                f"| {grp_name} | `{cat}` | {hw_str} | {mode_str} | {info['train_good']} | {info['test_good']} | {info['test_defect_total']} | {info['train_test_md5_overlap']} |"
            )
    PROVENANCE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    mvtec_cats = {}
    for cat in MVTEC_CATS:
        cdir = RAW_DIR / "mvtec_ad" / cat
        assert cdir.exists(), f"Missing MVTec category: {cdir}"
        mvtec_cats[cat] = audit_category("mvtec_ad", cdir)

    btad_root = RAW_DIR / "btad" / "BTech_Dataset_transformed"
    if not btad_root.exists():
        btad_root = RAW_DIR / "btad"
    btad_cats = {}
    for cat in BTAD_CATS:
        cdir = btad_root / cat
        assert cdir.exists(), f"Missing BTAD category: {cdir}"
        btad_cats[cat] = audit_category("btad", cdir)

    def summarize_group(cats_dict: dict) -> dict:
        corrupt = sum(len(v["corrupt_files"]) for v in cats_dict.values())
        missing = sum(len(v["missing_masks"]) for v in cats_dict.values())
        overlaps = sum(v["train_test_md5_overlap"] for v in cats_dict.values())
        assert corrupt == 0, f"Corrupt files found: {corrupt}"
        assert missing == 0, f"Missing GT masks found: {missing}"
        assert overlaps == 0, f"Train/Test MD5 leakage found: {overlaps}"
        return {
            "num_categories": len(cats_dict),
            "total_images": sum(v["total_images"] for v in cats_dict.values()),
            "total_train": sum(v["train_good"] for v in cats_dict.values()),
            "total_test_good": sum(v["test_good"] for v in cats_dict.values()),
            "total_test_defect": sum(v["test_defect_total"] for v in cats_dict.values()),
            "total_corrupt": corrupt,
            "total_missing_masks": missing,
            "total_md5_overlaps": overlaps,
            "categories": cats_dict,
        }

    audit = {
        "mvtec_ad": summarize_group(mvtec_cats),
        "btad": summarize_group(btad_cats),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = RESULTS_DIR / "dataset_audit.json"
    out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    write_provenance_markdown(audit)
    print(f"[DONE] Dataset audit verified 0 corrupt / 0 missing masks / 0 MD5 overlaps.", flush=True)
    print(f"  MVTec AD (15 cats): {audit['mvtec_ad']['total_images']} images", flush=True)
    print(f"  BTAD (3 cats):      {audit['btad']['total_images']} images", flush=True)
    print(f"  Saved {out_json} and {PROVENANCE_MD}", flush=True)


if __name__ == "__main__":
    main()
