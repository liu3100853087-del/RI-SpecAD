from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import threading
import time
import zipfile
from pathlib import Path

for _k in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
    os.environ.pop(_k, None)

import requests
from PIL import Image
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
ZIP_PATH = RAW_DIR / "MPDD.zip"
CHUNKS_DIR = RAW_DIR / "_mpdd_chunks"
MPDD_DIR = RAW_DIR / "mpdd"
RESULTS_DIR = ROOT / "05_实验结果"
AUDIT_JSON = RESULTS_DIR / "mpdd_dataset_audit.json"

MPDD_URL = "https://hf-mirror.com/datasets/meksamiao/mpdd/resolve/main/MPDD.zip"
EXPECTED_BYTES = 1825041283
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB
NUM_WORKERS = 14  # within 12-16 threads limit
MAX_RETRIES = 10

MPDD_CATS = ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

_tls = threading.local()
_lock = threading.Lock()


def get_session() -> requests.Session:
    if not hasattr(_tls, "sess"):
        s = requests.Session()
        s.trust_env = False
        adapter = HTTPAdapter(pool_connections=NUM_WORKERS + 4, pool_maxsize=NUM_WORKERS + 4)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _tls.sess = s
    return _tls.sess


def download_chunk(task: tuple[int, int, int]) -> tuple[int, int, bool]:
    idx, start, end = task
    expected_len = end - start + 1
    part_path = CHUNKS_DIR / f"chunk_{idx:04d}.part"
    if part_path.exists() and part_path.stat().st_size == expected_len:
        return idx, expected_len, True

    headers = {
        "Range": f"bytes={start}-{end}",
        "User-Agent": "Mozilla/5.0",
    }
    for attempt in range(MAX_RETRIES):
        try:
            sess = get_session()
            with sess.get(MPDD_URL, headers=headers, stream=True, timeout=45) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code}")
                tmp_path = CHUNKS_DIR / f"chunk_{idx:04d}.tmp"
                written = 0
                with open(tmp_path, "wb") as fh:
                    for block in resp.iter_content(chunk_size=262144):
                        if not block:
                            continue
                        fh.write(block)
                        written += len(block)
                        if written > expected_len and resp.status_code == 200:
                            break
                if resp.status_code == 200 and written >= expected_len:
                    # Handle servers ignoring Range on some edge cases
                    with open(tmp_path, "rb") as src_f:
                        src_f.seek(start)
                        data = src_f.read(expected_len)
                    if len(data) == expected_len:
                        tmp_path.write_bytes(data)
                        written = expected_len
                if written != expected_len:
                    raise RuntimeError(f"Length mismatch: got {written}, expected {expected_len}")
                tmp_path.replace(part_path)
                return idx, expected_len, False
        except Exception as exc:
            sleep_sec = min(15.0, 1.0 * (1.5 ** attempt))
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(f"Chunk {idx} failed after {MAX_RETRIES} retries: {exc}") from exc
            time.sleep(sleep_sec)
    raise RuntimeError(f"Chunk {idx} unreachable")


def download_mpdd_zip() -> None:
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size == EXPECTED_BYTES:
        print(f"[DOWNLOAD] Existing MPDD.zip already matches {EXPECTED_BYTES:,} bytes.", flush=True)
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[int, int, int]] = []
    idx = 0
    pos = 0
    while pos < EXPECTED_BYTES:
        end = min(pos + CHUNK_SIZE - 1, EXPECTED_BYTES - 1)
        tasks.append((idx, pos, end))
        idx += 1
        pos = end + 1

    print(
        f"[DOWNLOAD] Starting {NUM_WORKERS}-thread resumable download: {len(tasks)} chunks "
        f"({EXPECTED_BYTES:,} bytes total) from hf-mirror...",
        flush=True,
    )
    t0 = time.time()
    done_bytes = 0
    done_chunks = 0
    last_log_t = t0

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
        futures = [ex.submit(download_chunk, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futures):
            _, clen, skipped = fut.result()
            with _lock:
                done_bytes += clen
                done_chunks += 1
                now = time.time()
                if (now - last_log_t >= 20.0) or done_chunks == len(tasks):
                    pct = 100.0 * done_bytes / EXPECTED_BYTES
                    dt = max(0.01, now - t0)
                    mbps = (done_bytes / 1048576.0) / dt
                    print(
                        f"  [PROGRESS] {done_chunks}/{len(tasks)} chunks | "
                        f"{done_bytes / 1048576.0:.1f} / {EXPECTED_BYTES / 1048576.0:.1f} MB "
                        f"({pct:.1f}%) | avg={mbps:.2f} MB/s ({dt:.1f}s)",
                        flush=True,
                    )
                    last_log_t = now

    print("[ASSEMBLE] Merging chunks into MPDD.zip...", flush=True)
    tmp_zip = RAW_DIR / "MPDD.zip.tmp"
    with open(tmp_zip, "wb") as out_f:
        for idx, _, _ in tasks:
            part_path = CHUNKS_DIR / f"chunk_{idx:04d}.part"
            with open(part_path, "rb") as pf:
                shutil.copyfileobj(pf, out_f, length=4 * 1024 * 1024)
    tmp_zip.replace(ZIP_PATH)

    actual_bytes = ZIP_PATH.stat().st_size
    if actual_bytes != EXPECTED_BYTES:
        raise RuntimeError(f"Assembled MPDD.zip size {actual_bytes} != expected {EXPECTED_BYTES}")
    print(f"[VERIFY] MPDD.zip byte size exact match: {actual_bytes:,} bytes.", flush=True)


def verify_and_extract_zip() -> None:
    print("[VERIFY] Testing MPDD.zip CRC integrity via ZipFile.testzip()...", flush=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP entry detected: {bad}")
        names = zf.namelist()
        print(f"[VERIFY] ZipFile.testzip() passed (None = 0 CRC errors across {len(names)} entries).", flush=True)

    # Check if already extracted cleanly
    if MPDD_DIR.exists() and all((MPDD_DIR / c / "train").exists() and (MPDD_DIR / c / "test").exists() for c in MPDD_CATS):
        print(f"[EXTRACT] All 6 categories already present under {MPDD_DIR}, skipping extraction.", flush=True)
    else:
        extract_tmp = RAW_DIR / "_mpdd_extract_tmp"
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp)
        extract_tmp.mkdir(parents=True, exist_ok=True)
        print(f"[EXTRACT] Extracting MPDD.zip to {extract_tmp}...", flush=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(extract_tmp)

        # Locate parent folder containing the 6 categories
        cand_root = None
        for root_cand in [extract_tmp, extract_tmp / "MPDD", extract_tmp / "mpdd"]:
            if root_cand.exists() and all((root_cand / c).is_dir() for c in MPDD_CATS):
                cand_root = root_cand
                break
        if cand_root is None:
            for p in extract_tmp.rglob("bracket_black"):
                if p.is_dir() and all((p.parent / c).is_dir() for c in MPDD_CATS):
                    cand_root = p.parent
                    break
        if cand_root is None:
            top_items = [x.name for x in extract_tmp.iterdir()]
            raise RuntimeError(f"Could not locate 6 MPDD categories inside extracted archive. Top entries: {top_items}")

        if MPDD_DIR.exists():
            shutil.rmtree(MPDD_DIR)
        MPDD_DIR.mkdir(parents=True, exist_ok=True)
        for cat in MPDD_CATS:
            shutil.move(str(cand_root / cat), str(MPDD_DIR / cat))
        shutil.rmtree(extract_tmp, ignore_errors=True)
        print(f"[EXTRACT] Organized 6 categories under {MPDD_DIR}.", flush=True)

    if CHUNKS_DIR.exists():
        shutil.rmtree(CHUNKS_DIR, ignore_errors=True)
        print("[CLEANUP] Removed temporary _mpdd_chunks directory.", flush=True)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im2:
            im2.load()
        return True
    except Exception:
        return False


def find_mask(gt_dir: Path, defect_name: str, img_stem: str) -> Path | None:
    d_sub = gt_dir / defect_name
    if not d_sub.exists():
        return None
    for cand in [f"{img_stem}_mask.png", f"{img_stem}.png", f"{img_stem}_mask.bmp", f"{img_stem}.bmp"]:
        p = d_sub / cand
        if p.exists():
            return p
    matches = sorted([p for p in d_sub.iterdir() if p.is_file() and p.stem.startswith(img_stem) and p.suffix.lower() in IMG_EXTS])
    return matches[0] if matches else None


def audit_mpdd() -> dict:
    print("\n[AUDIT] Auditing extracted MPDD integrity, GT masks, and MD5 leakage...", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cat_reports = {}
    all_train_md5: dict[str, list[str]] = {}
    all_test_md5: dict[str, list[str]] = {}
    total_corrupt = 0
    total_missing_masks = 0
    total_train_imgs = 0
    total_test_good = 0
    total_test_anom = 0
    total_masks = 0

    for cat in MPDD_CATS:
        cdir = MPDD_DIR / cat
        if not cdir.is_dir():
            raise RuntimeError(f"Missing category directory: {cdir}")
        train_dir = cdir / "train"
        train_sub = next((p for p in sorted(train_dir.iterdir()) if p.is_dir()), train_dir)
        train_paths = sorted([p for p in train_sub.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])

        tr_hashes = set()
        cat_corrupt = 0
        for p in train_paths:
            if not verify_image(p):
                cat_corrupt += 1
            h = md5_file(p)
            tr_hashes.add(h)
            all_train_md5.setdefault(h, []).append(f"{cat}/train/{p.name}")

        test_good = 0
        test_anom = 0
        cat_masks = 0
        cat_missing_masks = 0
        te_hashes = set()
        gt_dir = cdir / "ground_truth"
        defect_types = []

        for sub in sorted((cdir / "test").iterdir()):
            if not sub.is_dir():
                continue
            is_good = sub.name.lower() in ("good", "ok")
            if not is_good:
                defect_types.append(sub.name)
            for p in sorted([q for q in sub.iterdir() if q.is_file() and q.suffix.lower() in IMG_EXTS]):
                if not verify_image(p):
                    cat_corrupt += 1
                h = md5_file(p)
                te_hashes.add(h)
                all_test_md5.setdefault(h, []).append(f"{cat}/test/{sub.name}/{p.name}")
                if is_good:
                    test_good += 1
                else:
                    test_anom += 1
                    mp = find_mask(gt_dir, sub.name, p.stem)
                    if mp is None:
                        cat_missing_masks += 1
                    else:
                        cat_masks += 1
                        if not verify_image(mp):
                            cat_corrupt += 1

        cat_md5_overlap = len(tr_hashes.intersection(te_hashes))
        total_corrupt += cat_corrupt
        total_missing_masks += cat_missing_masks
        total_train_imgs += len(train_paths)
        total_test_good += test_good
        total_test_anom += test_anom
        total_masks += cat_masks

        cat_reports[cat] = {
            "train_good": len(train_paths),
            "test_good": test_good,
            "test_anom": test_anom,
            "gt_masks": cat_masks,
            "defect_subtypes": defect_types,
            "corrupt_files": cat_corrupt,
            "missing_masks": cat_missing_masks,
            "intra_cat_train_test_md5_overlap": cat_md5_overlap,
        }
        print(
            f"  [{cat:14s}] train={len(train_paths):3d} | test_good={test_good:3d} | test_anom={test_anom:3d} "
            f"| masks={cat_masks:3d} | corrupt={cat_corrupt} | miss_mask={cat_missing_masks} | md5_ov={cat_md5_overlap}",
            flush=True,
        )

    global_overlap_hashes = set(all_train_md5.keys()).intersection(set(all_test_md5.keys()))
    audit = {
        "dataset": "MPDD",
        "source_url": MPDD_URL,
        "zip_path": str(ZIP_PATH),
        "zip_size_bytes": ZIP_PATH.stat().st_size if ZIP_PATH.exists() else 0,
        "expected_zip_bytes": EXPECTED_BYTES,
        "zip_crc_ok": True,
        "num_categories": len(MPDD_CATS),
        "total_train_images": total_train_imgs,
        "total_test_good": total_test_good,
        "total_test_anom": total_test_anom,
        "total_images": total_train_imgs + total_test_good + total_test_anom,
        "total_gt_masks": total_masks,
        "total_corrupt_files": total_corrupt,
        "total_missing_masks": total_missing_masks,
        "global_train_test_md5_overlap": len(global_overlap_hashes),
        "passed": bool(
            total_corrupt == 0
            and total_missing_masks == 0
            and len(global_overlap_hashes) == 0
            and total_train_imgs > 0
            and total_test_anom > 0
        ),
        "per_category": cat_reports,
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[AUDIT DONE] total_images={audit['total_images']} (train={total_train_imgs}, test_good={total_test_good}, "
        f"test_anom={total_test_anom}, masks={total_masks}) | corrupt={total_corrupt} | missing_masks={total_missing_masks} "
        f"| global_md5_overlap={len(global_overlap_hashes)} | passed={audit['passed']}",
        flush=True,
    )
    if not audit["passed"]:
        raise RuntimeError("MPDD dataset audit FAILED! Check mpdd_dataset_audit.json for details.")
    return audit


def main() -> None:
    t0 = time.time()
    download_mpdd_zip()
    verify_and_extract_zip()
    audit_mpdd()
    print(f"[ALL DONE] Total download + verify + extract + audit elapsed: {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
