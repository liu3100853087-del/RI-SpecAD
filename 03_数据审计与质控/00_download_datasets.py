from __future__ import annotations

import concurrent.futures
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
from requests.adapters import HTTPAdapter


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
MVTEC_DIR = RAW_DIR / "mvtec_ad"
BTAD_DIR = RAW_DIR / "btad"
RESULTS_DIR = ROOT / "05_实验结果"

PILOT_MVTEC_SRC = Path(r"e:\Gemini workspace\paper_pilot_screening\data\dir3_mvtec_optical")
PILOT_CATS = ["screw", "metal_nut", "tile", "grid"]
ALL_MVTEC_CATS = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]


def make_session(pool_size: int = 32) -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def copy_pilot_mvtec() -> int:
    copied = 0
    for cat in PILOT_CATS:
        src_cat = PILOT_MVTEC_SRC / cat
        if not src_cat.exists():
            continue
        for src_file in src_cat.rglob("*.png"):
            rel = src_file.relative_to(PILOT_MVTEC_SRC)
            dst_file = MVTEC_DIR / rel
            if dst_file.exists() and dst_file.stat().st_size == src_file.stat().st_size:
                continue
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            copied += 1
    print(f"[MVTec] Copied {copied} existing pilot PNGs from read-only pilot store.", flush=True)
    return copied


def download_mvtec_15() -> dict:
    print("\n=== Step 1/2: Downloading MVTec AD (All 15 Categories) ===", flush=True)
    MVTEC_DIR.mkdir(parents=True, exist_ok=True)
    copied = copy_pilot_mvtec()

    cache_list = ROOT / "02_清洗后缓存" / "mvtec_filelist.json"
    cache_list.parent.mkdir(parents=True, exist_ok=True)
    s = make_session(pool_size=32)
    target_files: list[str] = []
    if cache_list.exists():
        cand = json.loads(cache_list.read_text(encoding="utf-8"))
        if len(cand) >= 5000:
            target_files = cand

    if not target_files:
        for cat in ALL_MVTEC_CATS:
            for attempt in range(4):
                try:
                    url_t = f"https://hf-mirror.com/api/datasets/bhanu6969/mvtec-ad/tree/main/{cat}"
                    r = s.get(url_t, params={"recursive": "true"}, timeout=25)
                    if r.status_code == 200:
                        items = r.json()
                        pngs = [x["path"] for x in items if x.get("type") == "file" and x.get("path", "").lower().endswith(".png")]
                        target_files.extend(pngs)
                        break
                except Exception:
                    pass
                time.sleep(0.5 * (attempt + 1))
        if len(target_files) >= 5000:
            cache_list.write_text(json.dumps(sorted(target_files), indent=2), encoding="utf-8")

    assert len(target_files) >= 5000, f"Unexpectedly few MVTec files returned by API: {len(target_files)}"
    missing = [
        rf for rf in target_files
        if not ((MVTEC_DIR / rf).exists() and (MVTEC_DIR / rf).stat().st_size > 100)
    ]
    print(f"[MVTec] Total PNGs in repo across 15 cats: {len(target_files)} | Need download: {len(missing)}", flush=True)

    base = "https://hf-mirror.com/datasets/bhanu6969/mvtec-ad/resolve/main"
    hf_orig = "https://huggingface.co/datasets/bhanu6969/mvtec-ad/resolve/main"
    s_proxy = requests.Session()
    s_proxy.trust_env = True
    done_cnt = [0]
    lock = threading.Lock()
    t0 = time.time()

    def dl_one(rf: str) -> None:
        dest = MVTEC_DIR / rf
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".png.tmp")
        for attempt in range(10):
            use_orig = attempt >= 7
            url = f"{hf_orig}/{rf}" if use_orig else f"{base}/{rf}"
            sess = s_proxy if use_orig else s
            try:
                r = sess.get(url, timeout=30)
                if r.status_code == 200 and len(r.content) > 100:
                    tmp.write_bytes(r.content)
                    tmp.replace(dest)
                    with lock:
                        done_cnt[0] += 1
                        if done_cnt[0] % 300 == 0 or done_cnt[0] == len(missing):
                            spd = done_cnt[0] / max(0.1, time.time() - t0)
                            print(f"  [MVTec] {done_cnt[0]}/{len(missing)} downloaded ({spd:.1f} files/s)", flush=True)
                    return
            except Exception:
                pass
            time.sleep(min(12.0, 0.5 * (1.5 ** attempt)))
        raise RuntimeError(f"Failed downloading MVTec file: {rf}")

    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            list(ex.map(dl_one, missing))

    return {
        "total_repo_pngs": len(target_files),
        "copied_from_pilot": copied,
        "newly_downloaded": len(missing),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def download_file_robust(url: str, dest: Path, chunk_mb: int = 8, workers: int = 12) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    s = make_session(workers + 4)
    head = s.head(url, timeout=20, allow_redirects=True)
    head.raise_for_status()
    total = int(head.headers.get("content-length", 0))
    resolved_url = head.url

    if dest.exists() and total > 0 and dest.stat().st_size == total:
        print(f"[SKIP] {dest.name} already complete ({total / 1048576:.1f} MB)", flush=True)
        return dest

    # Probe byte-range support explicitly
    supports_range = False
    if total > chunk_mb * 1048576:
        try:
            probe = s.get(resolved_url, headers={"Range": "bytes=0-1023"}, timeout=15)
            supports_range = (probe.status_code == 206 and len(probe.content) == 1024)
        except Exception:
            supports_range = False

    t0 = time.time()
    if supports_range:
        chunk_size = chunk_mb * 1048576
        ranges = [(i, min(i + chunk_size - 1, total - 1)) for i in range(0, total, chunk_size)]
        part_dir = dest.parent / f".parts_{dest.name}"
        part_dir.mkdir(parents=True, exist_ok=True)
        done_bytes = [0]
        lock = threading.Lock()

        def get_chunk(idx_range):
            idx, (st, ed) = idx_range
            expected = ed - st + 1
            pfile = part_dir / f"chunk_{idx:04d}.bin"
            if pfile.exists() and pfile.stat().st_size == expected:
                with lock:
                    done_bytes[0] += expected
                return
            for attempt in range(6):
                try:
                    r = s.get(resolved_url, headers={"Range": f"bytes={st}-{ed}"}, timeout=45)
                    if r.status_code in (200, 206) and len(r.content) == expected:
                        pfile.write_bytes(r.content)
                        with lock:
                            done_bytes[0] += expected
                            if idx % 10 == 0 or done_bytes[0] == total:
                                pct = done_bytes[0] / total * 100.0
                                spd = done_bytes[0] / 1048576.0 / max(0.1, time.time() - t0)
                                print(f"  [{dest.name}] {done_bytes[0]/1048576:.1f}/{total/1048576:.1f} MB ({pct:.1f}%) @ {spd:.2f} MB/s", flush=True)
                        return
                except Exception:
                    pass
                time.sleep(0.5 * (attempt + 1))
            raise RuntimeError(f"Failed chunk {idx} ({st}-{ed}) for {dest.name}")

        print(f"[GET-RANGE {workers}T] {dest.name} ({total/1048576:.1f} MB, {len(ranges)} chunks)...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(get_chunk, enumerate(ranges)))

        tmp_out = dest.with_suffix(dest.suffix + ".tmp")
        with open(tmp_out, "wb") as fout:
            for idx in range(len(ranges)):
                fout.write((part_dir / f"chunk_{idx:04d}.bin").read_bytes())
        tmp_out.replace(dest)
        for idx in range(len(ranges)):
            (part_dir / f"chunk_{idx:04d}.bin").unlink(missing_ok=True)
        part_dir.rmdir()
    else:
        print(f"[GET-STREAM] {dest.name} ({total/1048576:.1f} MB)...", flush=True)
        tmp_out = dest.with_suffix(dest.suffix + ".tmp")
        downloaded = 0
        last_print = 0.0
        with s.get(resolved_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp_out, "wb") as fout:
                for chunk in r.iter_content(chunk_size=1048576):
                    if not chunk:
                        continue
                    fout.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_print > 5.0 or (total > 0 and downloaded == total):
                        spd = downloaded / 1048576.0 / max(0.1, now - t0)
                        pct = (downloaded / total * 100.0) if total > 0 else 0.0
                        print(f"  [{dest.name}] {downloaded/1048576:.1f}/{total/1048576:.1f} MB ({pct:.1f}%) @ {spd:.2f} MB/s", flush=True)
                        last_print = now
        tmp_out.replace(dest)

    print(f"[OK] {dest.name}: {dest.stat().st_size / 1048576:.1f} MB in {time.time()-t0:.1f}s", flush=True)
    return dest


def download_btad() -> dict:
    print("\n=== Step 2/2: Downloading & Extracting BTAD (Categories 01, 02, 03) ===", flush=True)
    BTAD_DIR.mkdir(parents=True, exist_ok=True)
    btech_dir = BTAD_DIR / "BTech_Dataset_transformed"
    if btech_dir.exists() and all((btech_dir / c).exists() for c in ["01", "02", "03"]):
        print("[BTAD] Already extracted at BTech_Dataset_transformed/{01,02,03}", flush=True)
        return {"status": "already_present", "root": str(btech_dir.relative_to(ROOT))}

    t0 = time.time()
    zip_path = BTAD_DIR / "btad.zip"
    download_file_robust("http://avires.dimi.uniud.it/papers/btad/btad.zip", zip_path, chunk_mb=8, workers=12)

    print("[BTAD] Extracting btad.zip...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(BTAD_DIR)

    # Verify extracted directories & clean up zip to preserve disk space
    top_dirs = [p.name for p in BTAD_DIR.iterdir() if p.is_dir()]
    print(f"[BTAD] Extracted directories: {top_dirs}", flush=True)
    if top_dirs:
        zip_path.unlink(missing_ok=True)
        print("[BTAD] Removed temporary btad.zip after extraction verification.", flush=True)

    return {
        "status": "downloaded_and_extracted",
        "top_dirs": top_dirs,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def probe_visa_speed() -> dict:
    url = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
    s = make_session(4)
    try:
        t0 = time.time()
        n_bytes = 0
        with s.get(url, stream=True, timeout=10) as r:
            total = int(r.headers.get("content-length", 0))
            for chunk in r.iter_content(chunk_size=262144):
                if not chunk:
                    continue
                n_bytes += len(chunk)
                if time.time() - t0 >= 3.5 or n_bytes >= 20 * 1048576:
                    break
        dt = max(0.05, time.time() - t0)
        mb_s = (n_bytes / 1048576.0) / dt
        print(f"[VisA Probe] size={total/1048576:.1f} MB | measured={mb_s:.2f} MB/s ({n_bytes/1048576:.2f} MB in {dt:.2f}s)", flush=True)
        return {"reachable": True, "size_mb": round(total / 1048576.0, 1), "speed_mb_s": round(mb_s, 2)}
    except Exception as exc:
        print(f"[VisA Probe] Failed: {exc}", flush=True)
        return {"reachable": False, "error": str(exc)}


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mvtec_info = download_mvtec_15()
    btad_info = download_btad()
    visa_probe = probe_visa_speed()
    disk = shutil.disk_usage(ROOT)
    out = {
        "mvtec": mvtec_info,
        "btad": btad_info,
        "visa_probe": visa_probe,
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    (RESULTS_DIR / "download_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[DONE] Dataset acquisition summary:", json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
