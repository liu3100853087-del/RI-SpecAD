from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ri_specad import (
    BackboneExtractor,
    IMG_SIZE,
    _gaussian_kernel2d,
    combine_spatial_optical,
    compute_aupro_30,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    extract_optical_freq_v1_cartesian,
    extract_optical_freq_v2_ri,
    greedy_coreset_subsample,
    load_ad_category,
    sample_patches_and_coreset,
    score_images,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "01_原始实验数据"
CACHE_DIR = ROOT / "02_清洗后缓存" / "robustness_cat_cache"
QUAL_NPZ = ROOT / "02_清洗后缓存" / "qualitative_examples.npz"
RESULTS_DIR = ROOT / "05_实验结果"

MVTEC_TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
MVTEC_OBJECTS = ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill", "screw", "toothbrush", "transistor", "zipper"]
BTAD_CATS = ["01", "02", "03"]
ALL_ITEMS = [("mvtec", c) for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)] + [("btad", c) for c in BTAD_CATS]

ALPHA_FREQ = 0.25
CONDITIONS = ["clean", "specular_glare", "defocus_blur", "inplane_rot90", "sensor_noise"]
ROBUST_MODELS = [
    "Heavy_PatchCore_WRN50",
    "Edge_Base_ResNet18",
    "Pilot_v1_Cartesian_ResNet18",
    "RI_SpecAD_ResNet18",
    "RI_SpecAD_ResNet18_RotAug",
]


@torch.no_grad()
def batched_extract(fn, imgs: torch.Tensor, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        outs.append(fn(imgs[i:i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def build_rotaug_bank(tr_imgs: torch.Tensor, bb: BackboneExtractor, device: torch.device) -> torch.Tensor:
    rng = np.random.default_rng(42)
    chunks = []
    for k_rot in range(4):
        rot_imgs = tr_imgs if k_rot == 0 else torch.rot90(tr_imgs, k=k_rot, dims=(-2, -1))
        sp = batched_extract(bb, rot_imgs, device)
        opt = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), rot_imgs, device)
        comb = combine_spatial_optical(sp, opt, ALPHA_FREQ)
        patches = comb.permute(0, 2, 3, 1).reshape(-1, comb.shape[1])
        if len(patches) > 6000:
            idx = rng.choice(len(patches), size=6000, replace=False)
            patches = patches[torch.from_numpy(idx)]
        chunks.append(patches)
        del rot_imgs, sp, opt, comb
    pool = torch.cat(chunks, dim=0).to(device)
    bank = greedy_coreset_subsample(pool, target_n=2048, seed=42)
    del pool, chunks
    return bank


@torch.no_grad()
def apply_optical_degradation(imgs: torch.Tensor, masks: np.ndarray, cond: str, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
    if cond == "clean":
        return imgs, masks

    n, _, h, w = imgs.shape
    if cond == "defocus_blur":
        k9 = _gaussian_kernel2d(9, 1.5, device).repeat(3, 1, 1, 1)
        out = []
        for i in range(0, n, 16):
            xb = imgs[i:i + 16].to(device)
            blurred = F.conv2d(F.pad(xb, (4, 4, 4, 4), mode="reflect"), k9, groups=3)
            out.append(torch.clamp(blurred, 0.0, 1.0).cpu())
        return torch.cat(out, dim=0), masks

    if cond == "inplane_rot90":
        out_imgs = torch.empty_like(imgs)
        out_masks = np.empty_like(masks)
        for i in range(n):
            k_rot = (i % 3) + 1
            out_imgs[i] = torch.rot90(imgs[i], k=k_rot, dims=(-2, -1))
            out_masks[i] = np.rot90(masks[i], k=k_rot, axes=(-2, -1)).copy()
        return out_imgs, out_masks

    yy = torch.linspace(-1.0, 1.0, h).view(1, h, 1).expand(1, h, w)
    xx = torch.linspace(-1.0, 1.0, w).view(1, 1, w).expand(1, h, w)
    pix_y = torch.arange(h, dtype=torch.float32).view(1, h, 1)
    pix_x = torch.arange(w, dtype=torch.float32).view(1, 1, w)
    out_imgs = torch.empty_like(imgs)

    if cond == "specular_glare":
        for i in range(n):
            rng = np.random.default_rng(42 + i)
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            u = np.cos(theta) * yy + np.sin(theta) * xx
            ramp = 1.0 + 0.35 * u
            cy = float(rng.uniform(0.25 * h, 0.75 * h))
            cx = float(rng.uniform(0.25 * w, 0.75 * w))
            spot = 0.35 * torch.exp(-(((pix_y - cy) ** 2 + (pix_x - cx) ** 2) / (2.0 * 38.0 ** 2)))
            out_imgs[i] = torch.clamp(imgs[i] * ramp + spot, 0.0, 1.0)
        return out_imgs, masks

    if cond == "sensor_noise":
        for i in range(n):
            g = torch.Generator().manual_seed(42 + i)
            noise = 0.04 * torch.randn(imgs[i].shape, generator=g)
            out_imgs[i] = torch.clamp(imgs[i] + noise, 0.0, 1.0)
        return out_imgs, masks

    raise ValueError(f"Unknown condition: {cond}")


def score_and_metrics(te_f: torch.Tensor, bank: torch.Tensor, masks: np.ndarray, labels: np.ndarray, device: torch.device) -> dict:
    img_s, maps = score_images(te_f, bank, device)
    i_auc = exact_auroc_np(labels, img_s) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    del maps
    return {
        "image_auroc": round(i_auc, 2),
        "pixel_auroc": round(p_auc * 100.0, 2),
        "pixel_ap": round(p_ap * 100.0, 2),
        "aupro_30": round(aupro, 2),
    }


def process_robustness_category(dataset: str, cat: str, backbones: dict, device: torch.device) -> dict:
    cat_key = f"{dataset}/{cat}"
    cache_file = CACHE_DIR / f"{dataset}__{cat}.json"
    if cache_file.exists():
        print(f"  [CACHE HIT] {cat_key}", flush=True)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t_c = time.time()
    tr, te, mk, lb, _ = load_ad_category(dataset, RAW_DIR, cat, IMG_SIZE)
    masks_clean = mk.numpy()

    # Build clean memory banks ONCE from unperturbed training images
    sp_wrn_tr = batched_extract(backbones["wide_resnet50"], tr, device)
    sp_r18_tr = batched_extract(backbones["resnet18"], tr, device)
    opt_v1_tr = batched_extract(lambda x: extract_optical_freq_v1_cartesian(x, (32, 32)), tr, device)
    opt_v2_tr = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), tr, device)

    def make_bank(f_tr):
        return sample_patches_and_coreset(f_tr, target_n=2048, seed=42, device=device)

    banks = {
        "Heavy_PatchCore_WRN50": make_bank(sp_wrn_tr),
        "Edge_Base_ResNet18": make_bank(sp_r18_tr),
        "Pilot_v1_Cartesian_ResNet18": make_bank(combine_spatial_optical(sp_r18_tr, opt_v1_tr, ALPHA_FREQ)),
        "RI_SpecAD_ResNet18": make_bank(combine_spatial_optical(sp_r18_tr, opt_v2_tr, ALPHA_FREQ)),
        "RI_SpecAD_ResNet18_RotAug": build_rotaug_bank(tr, backbones["resnet18"], device),
    }
    del sp_wrn_tr, sp_r18_tr, opt_v1_tr, opt_v2_tr

    cond_res = {c: {} for c in CONDITIONS}
    for cond in CONDITIONS:
        te_c, mk_c = apply_optical_degradation(te, masks_clean, cond, device)
        sp_wrn_te = batched_extract(backbones["wide_resnet50"], te_c, device)
        sp_r18_te = batched_extract(backbones["resnet18"], te_c, device)
        opt_v1_te = batched_extract(lambda x: extract_optical_freq_v1_cartesian(x, (32, 32)), te_c, device)
        opt_v2_te = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), te_c, device)

        te_ri = combine_spatial_optical(sp_r18_te, opt_v2_te, ALPHA_FREQ)
        cond_res[cond]["Heavy_PatchCore_WRN50"] = score_and_metrics(sp_wrn_te, banks["Heavy_PatchCore_WRN50"], mk_c, lb, device)
        cond_res[cond]["Edge_Base_ResNet18"] = score_and_metrics(sp_r18_te, banks["Edge_Base_ResNet18"], mk_c, lb, device)
        cond_res[cond]["Pilot_v1_Cartesian_ResNet18"] = score_and_metrics(
            combine_spatial_optical(sp_r18_te, opt_v1_te, ALPHA_FREQ), banks["Pilot_v1_Cartesian_ResNet18"], mk_c, lb, device
        )
        cond_res[cond]["RI_SpecAD_ResNet18"] = score_and_metrics(te_ri, banks["RI_SpecAD_ResNet18"], mk_c, lb, device)
        cond_res[cond]["RI_SpecAD_ResNet18_RotAug"] = score_and_metrics(te_ri, banks["RI_SpecAD_ResNet18_RotAug"], mk_c, lb, device)

        del te_c, sp_wrn_te, sp_r18_te, opt_v1_te, opt_v2_te, te_ri

    tmp = cache_file.with_suffix(".tmp.json")
    rec = {"dataset": dataset, "category": cat, "conditions": cond_res, "elapsed_sec": round(time.time() - t_c, 2)}
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(cache_file)

    r_gl = cond_res["specular_glare"]["RI_SpecAD_ResNet18"]["aupro_30"]
    r_gl_b = cond_res["specular_glare"]["Edge_Base_ResNet18"]["aupro_30"]
    r_rot = cond_res["inplane_rot90"]["RI_SpecAD_ResNet18_RotAug"]["image_auroc"]
    r_rot_b = cond_res["inplane_rot90"]["Edge_Base_ResNet18"]["image_auroc"]
    print(f"  [{cat_key:16s}] Glare AUPRO: Base={r_gl_b:5.2f}->{r_gl:5.2f} | Rot90 I-AUC: Base={r_rot_b:5.2f}->RI+Rot={r_rot:5.2f} ({rec['elapsed_sec']}s)", flush=True)

    del tr, te, mk, masks_clean, banks
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def export_qualitative_examples(backbones: dict, device: torch.device) -> list[str]:
    targets = [
        ("mvtec", "grid"),
        ("mvtec", "tile"),
        ("mvtec", "metal_nut"),
        ("mvtec", "screw"),
        ("btad", "01"),
        ("btad", "02"),
    ]
    bundle = {}
    saved_keys = []
    bb = backbones["resnet18"]
    for ds, cat in targets:
        tr, te, mk, lb, sub = load_ad_category(ds, RAW_DIR, cat, IMG_SIZE)
        masks = mk.numpy()

        sp_tr = batched_extract(bb, tr, device)
        sp_te = batched_extract(bb, te, device)
        v1_tr = batched_extract(lambda x: extract_optical_freq_v1_cartesian(x, (32, 32)), tr, device)
        v1_te = batched_extract(lambda x: extract_optical_freq_v1_cartesian(x, (32, 32)), te, device)
        v2_tr = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), tr, device)
        v2_te = batched_extract(lambda x: extract_optical_freq_v2_ri(x, (32, 32)), te, device)

        def make_b(f):
            p = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).to(device)
            return greedy_coreset_subsample(p, target_n=2048, seed=42)

        _, maps_base = score_images(sp_te, make_b(sp_tr), device)
        _, maps_v1 = score_images(combine_spatial_optical(sp_te, v1_te, ALPHA_FREQ), make_b(combine_spatial_optical(sp_tr, v1_tr, ALPHA_FREQ)), device)
        _, maps_v2 = score_images(combine_spatial_optical(sp_te, v2_te, ALPHA_FREQ), make_b(combine_spatial_optical(sp_tr, v2_tr, ALPHA_FREQ)), device)

        # Pick anomalous image with moderate-clear GT defect area (median-to-75th percentile area for clean visual contrast)
        anom_idx = np.where(lb == 1)[0]
        areas = np.array([masks[i].sum() for i in anom_idx])
        pick = int(anom_idx[int(np.argsort(areas)[int(0.65 * len(areas))])])

        x_one = te[pick:pick + 1].to(device)
        gray = 0.299 * x_one[:, 0:1] + 0.587 * x_one[:, 1:2] + 0.114 * x_one[:, 2:3]
        log_g = torch.log(gray + 1e-3)
        gk = _gaussian_kernel2d(21, 5.0, device)
        refl = log_g - F.conv2d(F.pad(log_g, (10, 10, 10, 10), mode="reflect"), gk)

        scharr_x = torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], device=device, dtype=torch.float32).view(1, 1, 3, 3) / 32.0
        scharr_y = scharr_x.transpose(-1, -2)
        r_pad = F.pad(refl, (1, 1, 1, 1), mode="reflect")
        rx = F.conv2d(r_pad, scharr_x)
        ry = F.conv2d(r_pad, scharr_y)
        g_st = _gaussian_kernel2d(5, 1.0, device)
        j_xx = F.conv2d(F.pad(rx * rx, (2, 2, 2, 2), mode="reflect"), g_st)
        j_yy = F.conv2d(F.pad(ry * ry, (2, 2, 2, 2), mode="reflect"), g_st)
        j_xy = F.conv2d(F.pad(rx * ry, (2, 2, 2, 2), mode="reflect"), g_st)
        tr_j = j_xx + j_yy
        disc = torch.sqrt((j_xx - j_yy) ** 2 + 4.0 * (j_xy ** 2) + 1e-12)
        lam1 = 0.5 * (tr_j + disc)
        lam2 = torch.clamp(0.5 * (tr_j - disc), min=0.0)
        coherency = (lam1 - lam2) / (lam1 + lam2 + 1e-5)

        k_str = f"{ds}__{cat}"
        saved_keys.append(k_str)
        bundle[f"{k_str}__rgb"] = te[pick].permute(1, 2, 0).numpy().astype(np.float32)
        bundle[f"{k_str}__gt"] = masks[pick].astype(np.uint8)
        bundle[f"{k_str}__subtype"] = np.array(str(sub[pick]))
        bundle[f"{k_str}__homo_refl"] = refl.squeeze().cpu().numpy().astype(np.float32)
        bundle[f"{k_str}__coherency"] = coherency.squeeze().cpu().numpy().astype(np.float32)
        bundle[f"{k_str}__map_base_r18"] = maps_base[pick].astype(np.float32)
        bundle[f"{k_str}__map_v1_r18"] = maps_v1[pick].astype(np.float32)
        bundle[f"{k_str}__map_rispecad_r18"] = maps_v2[pick].astype(np.float32)

        del tr, te, mk, sp_tr, sp_te, v1_tr, v1_te, v2_tr, v2_te, maps_base, maps_v1, maps_v2

    bundle["keys"] = np.array(saved_keys)
    np.savez_compressed(QUAL_NPZ, **bundle)
    print(f"[QUAL] Exported {len(saved_keys)} qualitative heatmaps to {QUAL_NPZ}", flush=True)
    return saved_keys


@torch.no_grad()
def measure_idle_latency(device: torch.device) -> dict:
    print("\n=== Part B: Strict Idle Edge Latency, Params & Bank Size Benchmark ===", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    x_dummy = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    blur_k_gpu = _gaussian_kernel2d(15, 4.0, device)
    blur_k_cpu = _gaussian_kernel2d(15, 4.0, torch.device("cpu"))

    bb_gpu = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
        "mobilenet_v3": BackboneExtractor("mobilenet_v3", device),
    }

    configs = [
        ("Heavy_PatchCore_WRN50", "wide_resnet50", "none", "patchcore"),
        ("Heavy_RISpecAD_WRN50", "wide_resnet50", "v2_ri", "patchcore"),
        ("PaDiM_ResNet18", "resnet18", "none", "padim"),
        ("Edge_Base_ResNet18", "resnet18", "none", "patchcore"),
        ("Pilot_v1_Cartesian_ResNet18", "resnet18", "v1_cartesian", "patchcore"),
        ("RI_SpecAD_ResNet18", "resnet18", "v2_ri", "patchcore"),
        ("Edge_Base_MobileNetV3", "mobilenet_v3", "none", "patchcore"),
        ("RI_SpecAD_MobileNetV3", "mobilenet_v3", "v2_ri", "patchcore"),
    ]

    orig_threads = torch.get_num_threads()
    lat_res = {}

    for name, arch, opt_mode, method in configs:
        bb_g = bb_gpu[arch]
        params_m = round(sum(p.numel() for p in bb_g.parameters()) / 1e6, 2)

        def fwd_feat(xb, bb_obj):
            f_sp = bb_obj(xb)
            if opt_mode == "v1_cartesian":
                f_opt = extract_optical_freq_v1_cartesian(xb, (32, 32))
                return combine_spatial_optical(f_sp, f_opt, ALPHA_FREQ)
            if opt_mode == "v2_ri":
                f_opt = extract_optical_freq_v2_ri(xb, (32, 32))
                return combine_spatial_optical(f_sp, f_opt, ALPHA_FREQ)
            return f_sp

        # Determine exact feature dim
        f_probe = fwd_feat(x_dummy.to(device), bb_g)
        c_dim = f_probe.shape[1]

        if method == "padim":
            d_use = min(100, c_dim)
            ch_idx_g = torch.arange(d_use, device=device)
            mu_g = torch.zeros((1024, 1, d_use), device=device)
            invc_g = torch.eye(d_use, device=device).unsqueeze(0).repeat(1024, 1, 1)
            bank_mb = round(1024 * (d_use + d_use * d_use) * 4 / 1048576.0, 2)

            def infer_gpu():
                xg = x_dummy.to(device)
                f = fwd_feat(xg, bb_g)[:, ch_idx_g].permute(2, 3, 0, 1).reshape(1024, 1, d_use)
                delta = f - mu_g
                md2 = torch.einsum("mbd,mde,mbe->mb", delta, invc_g, delta).clamp(min=0.0)
                up = F.interpolate(torch.sqrt(md2).t().view(1, 1, 32, 32), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_gpu).flatten().max()
        else:
            bank_g = F.normalize(torch.randn(2048, c_dim, device=device), p=2, dim=1)
            bank_t_g = bank_g.t().contiguous()
            bn2_g = (bank_g ** 2).sum(dim=1).unsqueeze(0)
            bank_mb = round(2048 * c_dim * 4 / 1048576.0, 2)

            def infer_gpu():
                xg = x_dummy.to(device)
                f = fwd_feat(xg, bb_g)
                flat = f.permute(0, 2, 3, 1).reshape(-1, c_dim)
                dist2 = torch.clamp((flat ** 2).sum(dim=1, keepdim=True) + bn2_g - 2.0 * (flat @ bank_t_g), min=0.0)
                min_d = torch.sqrt(dist2.min(dim=1).values).view(1, 1, 32, 32)
                up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_gpu).flatten().max()

        for _ in range(10):
            infer_gpu()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            infer_gpu()
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

        # CPU benchmarks (8 threads and 1 thread)
        cpu = torch.device("cpu")
        bb_c = BackboneExtractor(arch, cpu)
        if method == "padim":
            ch_idx_c = torch.arange(d_use, device=cpu)
            mu_c = torch.zeros((1024, 1, d_use), device=cpu)
            invc_c = torch.eye(d_use, device=cpu).unsqueeze(0).repeat(1024, 1, 1)

            def infer_cpu():
                f = fwd_feat(x_dummy, bb_c)[:, ch_idx_c].permute(2, 3, 0, 1).reshape(1024, 1, d_use)
                delta = f - mu_c
                md2 = torch.einsum("mbd,mde,mbe->mb", delta, invc_c, delta).clamp(min=0.0)
                up = F.interpolate(torch.sqrt(md2).t().view(1, 1, 32, 32), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_cpu).flatten().max()
        else:
            bank_c = F.normalize(torch.randn(2048, c_dim, device=cpu), p=2, dim=1)
            bank_t_c = bank_c.t().contiguous()
            bn2_c = (bank_c ** 2).sum(dim=1).unsqueeze(0)

            def infer_cpu():
                f = fwd_feat(x_dummy, bb_c)
                flat = f.permute(0, 2, 3, 1).reshape(-1, c_dim)
                dist2 = torch.clamp((flat ** 2).sum(dim=1, keepdim=True) + bn2_c - 2.0 * (flat @ bank_t_c), min=0.0)
                min_d = torch.sqrt(dist2.min(dim=1).values).view(1, 1, 32, 32)
                up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                _ = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k_cpu).flatten().max()

        cpu_stats = {}
        for nth in [8, 1]:
            torch.set_num_threads(nth)
            for _ in range(5):
                infer_cpu()
            t0 = time.perf_counter()
            for _ in range(25):
                infer_cpu()
            ms = (time.perf_counter() - t0) * 1000.0 / 25.0
            cpu_stats[f"cpu_{nth}t_ms"] = round(ms, 2)
            cpu_stats[f"cpu_{nth}t_fps"] = round(1000.0 / ms, 2)

        del bb_c
        lat_res[name] = {
            "params_m": params_m,
            "feat_dim": int(c_dim),
            "bank_mb": bank_mb,
            "gpu_ms": round(gpu_ms, 2),
            "gpu_fps": round(1000.0 / gpu_ms, 1),
            **cpu_stats,
        }
        print(
            f"  {name:30s} | Params={params_m:5.2f}M | Dim={c_dim:4d} | Bank={bank_mb:5.2f}MB "
            f"| GPU={lat_res[name]['gpu_ms']:5.2f}ms ({lat_res[name]['gpu_fps']:5.1f} FPS) "
            f"| CPU-8T={lat_res[name]['cpu_8t_ms']:6.2f}ms ({lat_res[name]['cpu_8t_fps']:5.2f} FPS) "
            f"| CPU-1T={lat_res[name]['cpu_1t_ms']:6.2f}ms ({lat_res[name]['cpu_1t_fps']:5.2f} FPS)",
            flush=True,
        )

    torch.set_num_threads(orig_threads)
    del bb_gpu
    return lat_res


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"Phase 2 Optical Robustness & Idle Latency on {device}", flush=True)

    backbones = {
        "wide_resnet50": BackboneExtractor("wide_resnet50", device),
        "resnet18": BackboneExtractor("resnet18", device),
    }

    per_cat = {}
    for ds, cat in ALL_ITEMS:
        per_cat[f"{ds}/{cat}"] = process_robustness_category(ds, cat, backbones, device)

    qual_keys = export_qualitative_examples(backbones, device)
    del backbones
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    groups = {
        "MVTec_Textures_5": [f"mvtec/{c}" for c in MVTEC_TEXTURES],
        "MVTec_Objects_10": [f"mvtec/{c}" for c in MVTEC_OBJECTS],
        "MVTec_All_15": [f"mvtec/{c}" for c in (MVTEC_TEXTURES + MVTEC_OBJECTS)],
        "BTAD_All_3": [f"btad/{c}" for c in BTAD_CATS],
        "Overall_18": [f"{ds}/{c}" for ds, c in ALL_ITEMS],
    }

    robust_macro = {}
    for g_name, keys in groups.items():
        robust_macro[g_name] = {}
        for cond in CONDITIONS:
            robust_macro[g_name][cond] = {}
            for m_name in ROBUST_MODELS:
                robust_macro[g_name][cond][m_name] = {
                    met: round(float(np.mean([per_cat[ck]["conditions"][cond][m_name][met] for ck in keys])), 2)
                    for met in ["image_auroc", "pixel_auroc", "pixel_ap", "aupro_30"]
                }

    latency_bench = measure_idle_latency(device)

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "conditions": CONDITIONS,
        "robust_models": ROBUST_MODELS,
        "robustness_macro": robust_macro,
        "idle_latency_benchmark": latency_bench,
        "qualitative_keys": qual_keys,
        "per_category": per_cat,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "optical_robustness_and_latency.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} (Peak VRAM={out['peak_vram_mb']} MB, elapsed={out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
