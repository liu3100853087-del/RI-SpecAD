from __future__ import annotations

import os
from pathlib import Path

for _k in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
    os.environ.pop(_k, None)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import label as cc_label
from torchvision import models, transforms


IMG_SIZE = 256
IMAGENET_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_matching_mask(gt_dir: Path, defect_name: str, img_stem: str) -> Path | None:
    d_sub = gt_dir / defect_name
    if not d_sub.exists():
        return None
    for cand_name in [f"{img_stem}_mask.png", f"{img_stem}.png", f"{img_stem}_mask.bmp", f"{img_stem}.bmp"]:
        p = d_sub / cand_name
        if p.exists():
            return p
    # Fallback prefix match
    matches = sorted([p for p in d_sub.iterdir() if p.is_file() and p.stem.startswith(img_stem) and p.suffix.lower() in IMAGENET_EXTS])
    return matches[0] if matches else None


def resolve_dataset_cat_dir(dataset: str, data_root: Path, cat: str) -> Path:
    if dataset == "mvtec":
        return data_root / "mvtec_ad" / cat
    if dataset == "btad":
        cand1 = data_root / "btad" / "BTech_Dataset_transformed" / cat
        cand2 = data_root / "btad" / cat
        return cand1 if cand1.exists() else cand2
    if dataset == "mpdd":
        return data_root / "mpdd" / cat
    raise ValueError(f"Unknown dataset: {dataset}")


def load_ad_category(dataset: str, data_root: Path, cat: str, img_size: int = IMG_SIZE):
    """Load train/good, test images, GT masks, binary labels, and defect subtypes."""
    cdir = resolve_dataset_cat_dir(dataset, data_root, cat)
    tf_img = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    tf_mask = transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST)

    train_dir = cdir / "train"
    # Support MVTec train/good or BTAD train/ok
    train_sub = next((p for p in sorted(train_dir.iterdir()) if p.is_dir()), train_dir)
    train_paths = sorted([p for p in train_sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGENET_EXTS])
    train_imgs = []
    for p in train_paths:
        with Image.open(p) as im:
            train_imgs.append(tf_img(im.convert("RGB")))
    train_tensor = torch.stack(train_imgs, dim=0)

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
                m = torch.zeros((img_size, img_size), dtype=torch.uint8)
            else:
                mp = _find_matching_mask(gt_dir, sub.name, p.stem)
                if mp is None:
                    raise FileNotFoundError(f"Missing GT mask for {dataset}/{cat}/{sub.name}/{p.name}")
                with Image.open(mp) as mim:
                    m_pil = tf_mask(mim.convert("L"))
                    m = (torch.from_numpy(np.array(m_pil)) > 127).to(torch.uint8)
            test_masks.append(m)
            test_labels.append(is_anom)
            test_subtypes.append(sub.name)

    return (
        train_tensor,
        torch.stack(test_imgs, dim=0),
        torch.stack(test_masks, dim=0),
        np.array(test_labels, dtype=np.int64),
        test_subtypes,
    )


class BackboneExtractor(nn.Module):
    def __init__(self, arch: str, device: torch.device):
        super().__init__()
        self.arch = arch
        if arch == "wide_resnet50":
            m = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
            self.layer2 = m.layer2
            self.layer3 = m.layer3
        elif arch == "resnet18":
            m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
            self.layer2 = m.layer2
            self.layer3 = m.layer3
        elif arch == "mobilenet_v3":
            m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            self.features = m.features
        else:
            raise ValueError(f"Unsupported backbone: {arch}")
        self.eval()
        self.to(device)
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.mean) / self.std
        if self.arch in ("wide_resnet50", "resnet18"):
            h = self.stem(xn)
            f2 = self.layer2(h)
            f3 = self.layer3(f2)
        else:
            f2 = f3 = None
            cur = xn
            for layer in self.features:
                cur = layer(cur)
                if cur.shape[-1] == 32:
                    f2 = cur
                elif cur.shape[-1] == 16:
                    f3 = cur
        f2_p = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3_p = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
        f3_up = F.interpolate(f3_p, size=f2_p.shape[-2:], mode="bilinear", align_corners=False)
        feat = torch.cat([F.normalize(f2_p, p=2, dim=1), F.normalize(f3_up, p=2, dim=1)], dim=1)
        return F.normalize(feat, p=2, dim=1)


_GAUSS_K_CACHE: dict[tuple[int, float, str], torch.Tensor] = {}
_IMM_K_CACHE: dict[str, torch.Tensor] = {}
_ANNULAR_MASK_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _gaussian_kernel2d(ksize: int, sigma: float, device: torch.device) -> torch.Tensor:
    ax = torch.arange(ksize, device=device, dtype=torch.float32) - (ksize - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    k = torch.outer(g, g)
    return (k / k.sum()).view(1, 1, ksize, ksize)


def _get_gaussian_kernel2d_cached(ksize: int, sigma: float, device: torch.device) -> torch.Tensor:
    key = (int(ksize), float(sigma), str(device))
    t = _GAUSS_K_CACHE.get(key)
    if t is None:
        t = _gaussian_kernel2d(ksize, sigma, device)
        _GAUSS_K_CACHE[key] = t
    return t


def _get_immerkaer_kernel(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _IMM_K_CACHE.get(key)
    if t is None:
        t = torch.tensor(
            [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        _IMM_K_CACHE[key] = t
    return t


def _get_enphot_annular_masks(h: int, w: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (int(h), int(w), str(dev))
    pair = _ANNULAR_MASK_CACHE.get(key)
    if pair is None:
        fy = torch.fft.fftfreq(h, d=1.0, device=dev)
        fx = torch.fft.rfftfreq(w, d=1.0, device=dev)
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        rr = torch.sqrt(yy ** 2 + xx ** 2)
        w_low_mid = torch.exp(-((rr - 0.09) ** 2) / (2.0 * 0.04 ** 2))
        w_mid_high = torch.exp(-((rr - 0.18) ** 2) / (2.0 * 0.06 ** 2))
        w_high = 1.0 - torch.exp(-(rr ** 2) / (2.0 * 0.22 ** 2))
        pair = (w_low_mid, w_mid_high, w_high)
        _ANNULAR_MASK_CACHE[key] = pair
    return pair


def _pool_and_norm_cues(cues: torch.Tensor, h: int, w: int, grid_hw: tuple[int, int]) -> torch.Tensor:
    b, c = cues.shape[:2]
    med = cues.flatten(2).median(dim=2).values.view(b, c, 1, 1)
    mad = (cues - med).abs().flatten(2).mean(dim=2).view(b, c, 1, 1) + 1e-5
    cues_norm = torch.clamp((cues - med) / mad, -5.0, 15.0)

    kh = h // grid_hw[0]
    kw = w // grid_hw[1]
    mean_p = F.avg_pool2d(cues_norm, kernel_size=(kh, kw), stride=(kh, kw))
    max_p = F.max_pool2d(cues_norm, kernel_size=(kh, kw), stride=(kh, kw))
    opt_feat = torch.cat([mean_p, max_p], dim=1)
    opt_feat = F.avg_pool2d(opt_feat, kernel_size=3, stride=1, padding=1)
    return F.normalize(opt_feat, p=2, dim=1)


@torch.no_grad()
def extract_optical_freq_v1_cartesian(x: torch.Tensor, grid_hw: tuple[int, int] = (32, 32)) -> torch.Tensor:
    """Pilot v1 baseline (orientation-sensitive Sobel/diagonal cues + 2 FFT rings)."""
    b, _, h, w = x.shape
    dev = x.device
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    log_g = torch.log(gray + 1e-3)
    gk = _gaussian_kernel2d(21, 5.0, dev)
    illum = F.conv2d(F.pad(log_g, (10, 10, 10, 10), mode="reflect"), gk)
    refl = log_g - illum

    F_img = torch.fft.rfft2(refl, norm="ortho")
    fy = torch.fft.fftfreq(h, d=1.0, device=dev)
    fx = torch.fft.rfftfreq(w, d=1.0, device=dev)
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    rr = torch.sqrt(yy ** 2 + xx ** 2)

    w_mid = torch.exp(-((rr - 0.16) ** 2) / (2.0 * 0.06 ** 2))
    w_high = 1.0 - torch.exp(-(rr ** 2) / (2.0 * 0.20 ** 2))
    bp_mid = torch.fft.irfft2(F_img * w_mid[None, None], s=(h, w), norm="ortho")
    bp_high = torch.fft.irfft2(F_img * w_high[None, None], s=(h, w), norm="ortho")
    phase_spec = F_img / (torch.abs(F_img) + 1e-6)
    phase_edge = torch.fft.irfft2(phase_spec * w_high[None, None], s=(h, w), norm="ortho")

    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev, dtype=torch.float32).view(1, 1, 3, 3) / 4.0
    sobel_y = sobel_x.transpose(-1, -2)
    lap_k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
    d45_k = torch.tensor([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], device=dev, dtype=torch.float32).view(1, 1, 3, 3) / 4.0
    d135_k = torch.tensor([[2, 1, 0], [1, 0, -1], [0, -1, -2]], device=dev, dtype=torch.float32).view(1, 1, 3, 3) / 4.0

    r_pad = F.pad(refl, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(r_pad, sobel_x)
    gy = F.conv2d(r_pad, sobel_y)
    g45 = F.conv2d(r_pad, d45_k)
    g135 = F.conv2d(r_pad, d135_k)
    lap = torch.abs(F.conv2d(r_pad, lap_k))
    gmag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

    cues = torch.cat([
        torch.abs(bp_mid),
        torch.abs(bp_high),
        torch.abs(phase_edge),
        torch.abs(gx),
        torch.abs(gy),
        torch.abs(g45),
        torch.abs(g135),
        lap,
        gmag,
    ], dim=1)
    return _pool_and_norm_cues(cues, h, w, grid_hw)


@torch.no_grad()
def extract_optical_modular(x: torch.Tensor, variant: str = "full_v2", grid_hw: tuple[int, int] = (32, 32)) -> torch.Tensor:
    """
    Modular rotation-invariant optical branch for systematic ablation & RI-SpecAD:
    Variants: 'homomorphic_only', 'homo_fft', 'homo_phase', 'homo_st', 'no_homo_full', 'full_v2'.
    100% intra-image computation; zero cross-image statistics.
    """
    _, _, h, w = x.shape
    dev = x.device
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    if variant == "no_homo_full":
        refl = gray - gray.mean(dim=(-2, -1), keepdim=True)
    else:
        log_g = torch.log(gray + 1e-3)
        gk = _gaussian_kernel2d(21, 5.0, dev)
        illum = F.conv2d(F.pad(log_g, (10, 10, 10, 10), mode="reflect"), gk)
        refl = log_g - illum

    if variant == "homomorphic_only":
        return _pool_and_norm_cues(torch.abs(refl), h, w, grid_hw)

    # Isotropic circularly symmetric annular FFT + phase-only residual
    F_img = torch.fft.rfft2(refl, norm="ortho")
    w_low_mid, w_mid_high, w_high = _get_enphot_annular_masks(h, w, dev)

    if variant == "homo_fft":
        bp_lm = torch.fft.irfft2(F_img * w_low_mid[None, None], s=(h, w), norm="ortho")
        bp_mh = torch.fft.irfft2(F_img * w_mid_high[None, None], s=(h, w), norm="ortho")
        bp_hi = torch.fft.irfft2(F_img * w_high[None, None], s=(h, w), norm="ortho")
        return _pool_and_norm_cues(torch.cat([torch.abs(bp_lm), torch.abs(bp_mh), torch.abs(bp_hi)], dim=1), h, w, grid_hw)

    if variant == "homo_phase":
        phase_spec = F_img / (torch.abs(F_img) + 1e-6)
        phase_edge = torch.fft.irfft2(phase_spec * w_high[None, None], s=(h, w), norm="ortho")
        return _pool_and_norm_cues(torch.abs(phase_edge), h, w, grid_hw)

    # Isotropic Scharr 3x3 gradients + 2x2 structure-tensor SO(2) invariants
    scharr_x = torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], device=dev, dtype=torch.float32).view(1, 1, 3, 3) / 32.0
    scharr_y = scharr_x.transpose(-1, -2)
    lap8_k = torch.tensor([[1, 1, 1], [1, -8, 1], [1, 1, 1]], device=dev, dtype=torch.float32).view(1, 1, 3, 3) / 8.0

    r_pad = F.pad(refl, (1, 1, 1, 1), mode="reflect")
    rx = F.conv2d(r_pad, scharr_x)
    ry = F.conv2d(r_pad, scharr_y)
    lap_iso = torch.abs(F.conv2d(r_pad, lap8_k))

    g_st = _gaussian_kernel2d(5, 1.0, dev)
    j_xx = F.conv2d(F.pad(rx * rx, (2, 2, 2, 2), mode="reflect"), g_st)
    j_yy = F.conv2d(F.pad(ry * ry, (2, 2, 2, 2), mode="reflect"), g_st)
    j_xy = F.conv2d(F.pad(rx * ry, (2, 2, 2, 2), mode="reflect"), g_st)

    tr = j_xx + j_yy
    disc = torch.sqrt((j_xx - j_yy) ** 2 + 4.0 * (j_xy ** 2) + 1e-12)
    lam1 = 0.5 * (tr + disc)
    lam2 = torch.clamp(0.5 * (tr - disc), min=0.0)

    grad_energy = torch.sqrt(tr + 1e-8)
    coherency = (lam1 - lam2) / (lam1 + lam2 + 1e-5)
    corner_det = torch.sqrt(lam1 * lam2 + 1e-10)

    if variant == "homo_st":
        return _pool_and_norm_cues(torch.cat([grad_energy, coherency, corner_det, lap_iso], dim=1), h, w, grid_hw)

    if variant in ("full_v2", "no_homo_full"):
        bp_lm = torch.fft.irfft2(F_img * w_low_mid[None, None], s=(h, w), norm="ortho")
        bp_mh = torch.fft.irfft2(F_img * w_mid_high[None, None], s=(h, w), norm="ortho")
        bp_hi = torch.fft.irfft2(F_img * w_high[None, None], s=(h, w), norm="ortho")
        phase_spec = F_img / (torch.abs(F_img) + 1e-6)
        phase_edge = torch.fft.irfft2(phase_spec * w_high[None, None], s=(h, w), norm="ortho")
        cues = torch.cat([
            torch.abs(bp_lm),
            torch.abs(bp_mh),
            torch.abs(bp_hi),
            torch.abs(phase_edge),
            grad_energy,
            coherency,
            corner_det,
            lap_iso,
        ], dim=1)
        return _pool_and_norm_cues(cues, h, w, grid_hw)

    raise ValueError(f"Unknown optical variant: {variant}")


@torch.no_grad()
def extract_optical_freq_v2_ri(x: torch.Tensor, grid_hw: tuple[int, int] = (32, 32)) -> torch.Tensor:
    """Legacy 16-d RI-SpecAD optical branch (with ST + Lap, kept for backward compatibility)."""
    return extract_optical_modular(x, variant="full_v2", grid_hw=grid_hw)


@torch.no_grad()
def compute_homomorphic_refl(x: torch.Tensor, use_homo: bool = True) -> torch.Tensor:
    """Log-domain homomorphic illumination-reflectance separation on luminance."""
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    if not use_homo:
        return gray - gray.mean(dim=(-2, -1), keepdim=True)
    log_g = torch.log(gray + 1e-3)
    gk = _get_gaussian_kernel2d_cached(21, 5.0, x.device)
    illum = F.conv2d(F.pad(log_g, (10, 10, 10, 10), mode="reflect"), gk)
    return log_g - illum


@torch.no_grad()
def estimate_immerkaer_sigma(refl: torch.Tensor) -> torch.Tensor:
    """D4-invariant per-image robust Immerkaer noise std on interior [H-2, W-2]."""
    k_imm = _get_immerkaer_kernel(refl.device)
    resp = F.conv2d(refl, k_imm)
    return resp.abs().flatten(1).median(dim=1).values / (0.6745 * 6.0)


@torch.no_grad()
def estimate_pixel_immerkaer_sigma(imgs: torch.Tensor) -> torch.Tensor:
    """D4-invariant pixel-domain Immerkaer noise std on [0,1] RGB luminance."""
    gray = 0.299 * imgs[:, 0:1] + 0.587 * imgs[:, 1:2] + 0.114 * imgs[:, 2:3]
    k_imm = _get_immerkaer_kernel(imgs.device)
    resp = F.conv2d(gray, k_imm)
    return resp.abs().flatten(1).median(dim=1).values / (0.6745 * 6.0)


@torch.no_grad()
def estimate_train_pixel_noise_baseline(
    train_imgs: torch.Tensor,
    device: torch.device,
    q: float = 0.95,
    batch_size: int = 16,
) -> float:
    """Compute clean pixel noise ceiling strictly on normal training images (for P1_Guided gate)."""
    sigmas = []
    for i in range(0, len(train_imgs), batch_size):
        sigmas.append(estimate_pixel_immerkaer_sigma(train_imgs[i:i + batch_size].to(device)).cpu().numpy())
    arr = np.concatenate(sigmas, axis=0)
    return float(np.quantile(arr, q))


@torch.no_grad()
def guided_filter_5x5_single(x1: torch.Tensor, sigma_excess: float) -> torch.Tensor:
    """Single-image [1, 3, H, W], D4-equivariant reflect-padded 5x5 self-guided edge-preserving filter."""
    eps = 2.0 * (sigma_excess ** 2)
    box5 = lambda t: F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    m_i = box5(x1)
    m_ii = box5(x1 * x1)
    var_i = torch.clamp(m_ii - m_i * m_i, min=0.0)
    a = var_i / (var_i + eps + 1e-8)
    b = (1.0 - a) * m_i
    return torch.clamp(box5(a) * x1 + box5(b), 0.0, 1.0)


@torch.no_grad()
def apply_p1_guided_purify(
    imgs: torch.Tensor,
    sigma_base_pix: float,
    gate_mult: float = 1.25,
) -> tuple[torch.Tensor, float]:
    """
    Strictly single-image, zero-batch-leakage excess-noise adaptive guided purification (Module P1).
    Returns exact identity when single-image Immerkaer noise <= gate_mult * sigma_base_pix.
    """
    sig_vals = estimate_pixel_immerkaer_sigma(imgs).detach().cpu().tolist()
    thresh_sq = (gate_mult * sigma_base_pix) ** 2
    ex_sqs = [max(0.0, s_val * s_val - thresh_sq) for s_val in sig_vals]
    if all(ex_sq <= 0.0 for ex_sq in ex_sqs):
        return imgs, 0.0
    outs = []
    trig = 0
    for i, ex_sq in enumerate(ex_sqs):
        if ex_sq <= 0.0:
            outs.append(imgs[i:i + 1])
        else:
            trig += 1
            outs.append(guided_filter_5x5_single(imgs[i:i + 1], float(np.sqrt(ex_sq))))
    return torch.cat(outs, dim=0), float(trig / max(1, len(imgs)))


@torch.no_grad()
def estimate_train_noise_baseline(
    train_imgs: torch.Tensor,
    device: torch.device,
    q: float = 0.90,
    batch_size: int = 16,
) -> float:
    """Compute nominal frame noise baseline quantile strictly on clean normal training images."""
    sigmas = []
    for i in range(0, len(train_imgs), batch_size):
        refl = compute_homomorphic_refl(train_imgs[i:i + batch_size].to(device), use_homo=True)
        sigmas.append(estimate_immerkaer_sigma(refl).cpu().numpy())
    arr = np.concatenate(sigmas, axis=0)
    return float(np.quantile(arr, q))


@torch.no_grad()
def compute_spatial_stationarity_index(sp_tr_feats: torch.Tensor) -> float:
    """
    Spatial translation-stationarity ANOVA computed strictly on clean normal training features [N, C, H, W].
    Uses Bessel-corrected scaling for 2 <= N < 20; exact total-variance ratio for N >= 20.
    """
    n_img = int(sp_tr_feats.shape[0])
    if n_img < 2:
        raise ValueError("Need at least 2 training images for inter-image stationarity ANOVA.")
    global_mean = sp_tr_feats.mean(dim=(0, 2, 3))
    pos_mean = sp_tr_feats.mean(dim=0)
    gm2 = float((global_mean ** 2).sum().item())
    e_norm2 = float((sp_tr_feats ** 2).sum(dim=1).mean().item())
    v_tot = max(0.0, e_norm2 - gm2)
    v_pos = max(0.0, float((pos_mean ** 2).sum(dim=0).mean().item()) - gm2)
    raw = 1.0 - v_pos / (v_tot + 1e-12)
    if n_img < 20:
        raw = raw * (float(n_img) / float(n_img - 1))
    return float(np.clip(raw, 0.0, 1.0))


@torch.no_grad()
def compute_intra_image_coherence(sp_tr_feats: torch.Tensor) -> float:
    """
    D4-invariant intra-image spatial directional coherence energy computed strictly on
    clean normal training spatial features [N, C, H, W] (unit L2 per patch):
      H_intra = E_n[ ||mean_u(f_{n,u})||_2^2 ] = 1 - V_intra.
    Distinguishes stationary textures (H_intra ~ 0.86-0.94) from multi-pose rigid parts (<= 0.77).
    """
    mu_img = sp_tr_feats.mean(dim=(-2, -1))
    return float(np.clip(float((mu_img ** 2).sum(dim=1).mean().item()), 0.0, 1.0))


@torch.no_grad()
def compute_adaptive_alpha_details(sp_tr_feats: torch.Tensor, mode: str = "theory_t1") -> tuple[float, float, float]:
    """
    Closed-form, label-free category optical weight (S_sp, H_intra, alpha_c) from clean normal training features.
    Default v4 mainline ('theory_t1'): zero-constant hypersphere equipartition gate
      rho_c = S_sp * H_intra,  alpha_c^* = rho_c^2 / (2 - rho_c^2).
    Preserves 'coh_h2_060' (v3), 'quad_060' (v2), 'lin_050', and 'fixed_025' for exact ablation reproducibility.
    For 1-shot (N < 2), returns neutral fixed prior (0.0, 1.0, 0.25).
    """
    n_img = int(sp_tr_feats.shape[0])
    if n_img < 2:
        return 0.0, 1.0, 0.25
    s_sp = compute_spatial_stationarity_index(sp_tr_feats)
    h_intra = compute_intra_image_coherence(sp_tr_feats)
    if mode == "theory_t1":
        rho = s_sp * h_intra
        return s_sp, h_intra, float((rho ** 2) / max(1e-12, 2.0 - (rho ** 2)))
    if mode == "coh_h2_060":
        return s_sp, h_intra, float(0.60 * ((s_sp * h_intra) ** 2))
    if mode == "quad_060":
        return s_sp, h_intra, float(0.60 * (s_sp ** 2))
    if mode == "lin_050":
        return s_sp, h_intra, float(0.50 * s_sp)
    if mode == "fixed_025":
        return s_sp, h_intra, 0.25
    raise ValueError(f"Unknown adaptive alpha mode: {mode}")


@torch.no_grad()
def compute_adaptive_alpha(sp_tr_feats: torch.Tensor, mode: str = "theory_t1") -> tuple[float, float]:
    """
    Closed-form, label-free category optical weight alpha_c from clean normal training features.
    Mainline v4 default uses zero-constant 'theory_t1'; supports v3/v2 ablation modes.
    """
    s_sp, _, alpha_c = compute_adaptive_alpha_details(sp_tr_feats, mode=mode)
    return s_sp, alpha_c


@torch.no_grad()
def extract_optical_minimal_enphot(
    x: torch.Tensor,
    sigma_base: float = 0.0,
    gamma: float = 4.0,
    phot_mode: str = "en_phot",
    grid_hw: tuple[int, int] = (32, 32),
) -> torch.Tensor:
    """
    Official Final RI-SpecAD 8-d D4-Equivariant Optical Branch (Log-Homomorphic + 3-Band Annular FFT + EN-PHOT).
    ST and Laplacian removed based on LOOO causal fault attribution. 100% intra-image computation.
    """
    _, _, h, w = x.shape
    dev = x.device
    refl = compute_homomorphic_refl(x, use_homo=True)

    F_img = torch.fft.rfft2(refl, norm="ortho")
    w_low_mid, w_mid_high, w_high = _get_enphot_annular_masks(h, w, dev)

    bp_lm = torch.fft.irfft2(F_img * w_low_mid[None, None], s=(h, w), norm="ortho")
    bp_mh = torch.fft.irfft2(F_img * w_mid_high[None, None], s=(h, w), norm="ortho")
    bp_hi = torch.fft.irfft2(F_img * w_high[None, None], s=(h, w), norm="ortho")

    if phot_mode == "standard":
        phase_spec = F_img / (torch.abs(F_img) + 1e-6)
    elif phot_mode == "en_phot":
        sigma_img = estimate_immerkaer_sigma(refl)
        sigma_exc2 = torch.clamp(sigma_img ** 2 - (sigma_base ** 2), min=0.0).view(-1, 1, 1, 1)
        phase_spec = F_img / torch.sqrt(torch.abs(F_img) ** 2 + gamma * sigma_exc2 + 1e-12)
    else:
        raise ValueError(f"Unknown phot_mode: {phot_mode}")

    phase_edge = torch.fft.irfft2(phase_spec * w_high[None, None], s=(h, w), norm="ortho")
    cues = torch.cat([torch.abs(bp_lm), torch.abs(bp_mh), torch.abs(bp_hi), torch.abs(phase_edge)], dim=1)
    return _pool_and_norm_cues(cues, h, w, grid_hw)


@torch.no_grad()
def combine_spatial_optical(f_sp: torch.Tensor | None, f_opt: torch.Tensor | None, alpha_freq: float = 0.25) -> torch.Tensor:
    """Fuse already-extracted spatial & optical feature grids cleanly without recomputing backbones."""
    if f_sp is not None and (f_opt is None or alpha_freq <= 0.0):
        return F.normalize(f_sp, p=2, dim=1)
    if f_sp is None and f_opt is not None:
        return F.normalize(f_opt, p=2, dim=1)
    assert f_sp is not None and f_opt is not None
    feat = torch.cat([f_sp, f_opt * np.sqrt(alpha_freq)], dim=1)
    return F.normalize(feat, p=2, dim=1)


@torch.no_grad()
def fit_predict_padim(
    tr_feats: torch.Tensor,
    te_feats: torch.Tensor,
    device: torch.device,
    d_sub: int = 100,
    ridge: float = 0.01,
    seed: int = 42,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Training-free PaDiM baseline (per-position Gaussian Mahalanobis distance on random channel subset).
    Statistics fit strictly on tr_feats; zero test leakage.
    """
    n_tr, c_tot, gh, gw = tr_feats.shape
    m_pos = gh * gw
    rng = np.random.default_rng(seed)
    if c_tot > d_sub:
        ch_idx = torch.from_numpy(np.sort(rng.choice(c_tot, size=d_sub, replace=False)))
        d_use = d_sub
    else:
        ch_idx = torch.arange(c_tot)
        d_use = c_tot

    tr_sub = tr_feats[:, ch_idx.to(tr_feats.device)].to(device).permute(2, 3, 0, 1).reshape(m_pos, n_tr, d_use)
    mu = tr_sub.mean(dim=1, keepdim=True)  # [M, 1, D]
    diff = tr_sub - mu
    cov = torch.einsum("mnd,mne->mde", diff, diff) / float(max(1, n_tr - 1))
    cov = cov + ridge * torch.eye(d_use, device=device, dtype=torch.float32).unsqueeze(0)
    inv_cov = torch.linalg.inv(cov)  # [M, D, D]

    blur_k = _gaussian_kernel2d(15, 4.0, device)
    maps, img_scores = [], []
    ch_idx_te = ch_idx.to(te_feats.device)
    for i in range(0, len(te_feats), batch_size):
        fb = te_feats[i:i + batch_size][:, ch_idx_te].to(device)
        bs = fb.shape[0]
        te_sub = fb.permute(2, 3, 0, 1).reshape(m_pos, bs, d_use)
        delta = te_sub - mu
        md2 = torch.einsum("mbd,mde,mbe->mb", delta, inv_cov, delta).clamp(min=0.0)
        dmap = torch.sqrt(md2).t().view(bs, 1, gh, gw)
        up = F.interpolate(dmap, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).squeeze(1)
        img_s = sm.flatten(1).max(dim=1).values
        maps.append(sm.cpu().numpy())
        img_scores.append(img_s.cpu().numpy())
    return np.concatenate(img_scores, axis=0), np.concatenate(maps, axis=0)


def compute_floor_calibrated_score(d32_maps: np.ndarray, q: float = 25.0) -> np.ndarray:
    """Mechanism C: Single-image intrinsic background floor calibration (max(D_32) - Q_q(D_32)). Zero batch leakage."""
    flat = d32_maps.reshape(len(d32_maps), -1)
    return flat.max(axis=1) - np.percentile(flat, q, axis=1)


@torch.no_grad()
def score_images_v4(
    test_feats: torch.Tensor,
    bank: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
    floor_q: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Full v4 scoring returning BOTH smoothed-peak score (`score_sm`), floor-calibrated excess score
    (`score_cal_p25`), 256x256 smoothed anomaly maps, and raw 32x32 distance grids.
    """
    blur_k = _get_gaussian_kernel2d_cached(15, 4.0, device)
    maps_sm, maps_32, img_scores_sm = [], [], []
    bank_t = bank.t().contiguous()
    bank_norm2 = (bank ** 2).sum(dim=1).unsqueeze(0)
    for i in range(0, len(test_feats), batch_size):
        fb = test_feats[i:i + batch_size].to(device)
        b, d, gh, gw = fb.shape
        flat = fb.permute(0, 2, 3, 1).reshape(-1, d)
        f_norm2 = (flat ** 2).sum(dim=1, keepdim=True)
        dist2 = torch.clamp(f_norm2 + bank_norm2 - 2.0 * (flat @ bank_t), min=0.0)
        min_d = torch.sqrt(dist2.min(dim=1).values).view(b, 1, gh, gw)
        up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).squeeze(1)
        img_s = sm.flatten(1).max(dim=1).values
        maps_sm.append(sm.cpu().numpy())
        maps_32.append(min_d.squeeze(1).cpu().numpy())
        img_scores_sm.append(img_s.cpu().numpy())
    scores_sm = np.concatenate(img_scores_sm, axis=0)
    d32_all = np.concatenate(maps_32, axis=0)
    scores_cal = compute_floor_calibrated_score(d32_all, q=floor_q)
    return scores_sm, scores_cal, np.concatenate(maps_sm, axis=0), d32_all


@torch.no_grad()
def extract_patch_grid(
    imgs: torch.Tensor,
    backbone: BackboneExtractor | None,
    optical_mode: str = "none",
    alpha_freq: float = 0.25,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 16,
) -> torch.Tensor:
    outs = []
    for i in range(0, len(imgs), batch_size):
        xb = imgs[i:i + batch_size].to(device)
        parts = []
        if backbone is not None:
            parts.append(backbone(xb))
        if optical_mode == "v1_cartesian":
            f_opt = extract_optical_freq_v1_cartesian(xb, (32, 32))
            if backbone is not None:
                f_opt = f_opt * np.sqrt(alpha_freq)
            parts.append(f_opt)
        elif optical_mode == "v2_ri":
            f_opt = extract_optical_freq_v2_ri(xb, (32, 32))
            if backbone is not None:
                f_opt = f_opt * np.sqrt(alpha_freq)
            parts.append(f_opt)
        elif optical_mode != "none":
            raise ValueError(f"Unknown optical_mode: {optical_mode}")
        feat = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        feat = F.normalize(feat, p=2, dim=1)
        outs.append(feat)
    return torch.cat(outs, dim=0)


@torch.no_grad()
def extract_kshot_augmented(
    imgs_k: torch.Tensor,
    backbone: BackboneExtractor | None,
    optical_mode: str,
    alpha_freq: float,
    device: torch.device,
    rot_aug: bool = False,
) -> torch.Tensor:
    """Strictly train-only augmentation ({0, 90, 180, 270} deg) for K-shot memory bank."""
    if not rot_aug:
        feats = extract_patch_grid(imgs_k, backbone, optical_mode, alpha_freq, device)
        return feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])

    aug_list = [torch.rot90(imgs_k, k=r, dims=(-2, -1)) for r in range(4)]
    aug_imgs = torch.cat(aug_list, dim=0)
    feats = extract_patch_grid(aug_imgs, backbone, optical_mode, alpha_freq, device)
    return feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])


@torch.no_grad()
def greedy_coreset_subsample(patches: torch.Tensor, target_n: int = 2048, seed: int = 42) -> torch.Tensor:
    n = patches.shape[0]
    if n <= target_n:
        return patches
    g = torch.Generator(device=patches.device).manual_seed(seed)
    if n > 24000:
        perm = torch.randperm(n, generator=g, device=patches.device)[:24000]
        pool = patches[perm]
    else:
        pool = patches
    m = pool.shape[0]
    if m <= target_n:
        return pool
    p_dim = min(64, pool.shape[1])
    proj = torch.randn(pool.shape[1], p_dim, generator=g, device=patches.device) / np.sqrt(p_dim)
    p_proj = pool @ proj
    idx0 = int(torch.randint(0, m, (1,), generator=g, device=patches.device).item())
    selected = [idx0]
    min_dist = torch.cdist(p_proj, p_proj[idx0:idx0 + 1]).squeeze(1)
    for _ in range(target_n - 1):
        nxt = int(torch.argmax(min_dist).item())
        selected.append(nxt)
        d_new = torch.cdist(p_proj, p_proj[nxt:nxt + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d_new)
    return pool[torch.tensor(selected, device=patches.device)]


@torch.no_grad()
def sample_patches_and_coreset(
    feat_grid: torch.Tensor,
    target_n: int = 2048,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    max_pool: int = 24000,
) -> torch.Tensor:
    """Memory-safe k-center coreset directly from [N, C, H, W] without materializing huge flattened matrices."""
    n_img, c_dim, gh, gw = feat_grid.shape
    n_tot = n_img * gh * gw
    if n_tot <= max_pool:
        patches = feat_grid.permute(0, 2, 3, 1).reshape(n_tot, c_dim).to(device)
        return greedy_coreset_subsample(patches, target_n=target_n, seed=seed)

    g = torch.Generator(device="cpu").manual_seed(seed)
    flat_idx = torch.randperm(n_tot, generator=g)[:max_pool]
    b_idx = flat_idx // (gh * gw)
    rem = flat_idx % (gh * gw)
    y_idx = rem // gw
    x_idx = rem % gw
    src = feat_grid if feat_grid.device.type == "cpu" else feat_grid.cpu()
    pool = src[b_idx, :, y_idx, x_idx].to(device)
    return greedy_coreset_subsample(pool, target_n=target_n, seed=seed)


@torch.no_grad()
def score_images(test_feats: torch.Tensor, bank: torch.Tensor, device: torch.device, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    blur_k = _get_gaussian_kernel2d_cached(15, 4.0, device)
    maps, img_scores = [], []
    bank_t = bank.t().contiguous()
    bank_norm2 = (bank ** 2).sum(dim=1).unsqueeze(0)
    for i in range(0, len(test_feats), batch_size):
        fb = test_feats[i:i + batch_size].to(device)
        b, d, gh, gw = fb.shape
        flat = fb.permute(0, 2, 3, 1).reshape(-1, d)
        f_norm2 = (flat ** 2).sum(dim=1, keepdim=True)
        dist2 = torch.clamp(f_norm2 + bank_norm2 - 2.0 * (flat @ bank_t), min=0.0)
        min_d = torch.sqrt(dist2.min(dim=1).values).view(b, 1, gh, gw)
        up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).squeeze(1)
        img_s = sm.flatten(1).max(dim=1).values
        maps.append(sm.cpu().numpy())
        img_scores.append(img_s.cpu().numpy())
    return np.concatenate(img_scores, axis=0), np.concatenate(maps, axis=0)


def compute_floor_calibrated_score(d32_maps: np.ndarray, q: float = 25.0) -> np.ndarray:
    """Mechanism C: Single-image intrinsic background floor calibration (max(D_32) - Q_q(D_32)). Zero batch leakage."""
    flat = d32_maps.reshape(len(d32_maps), -1)
    return flat.max(axis=1) - np.percentile(flat, q, axis=1)


@torch.no_grad()
def score_images_v4(
    test_feats: torch.Tensor,
    bank: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
    floor_q: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Full v4 scoring returning BOTH smoothed-peak score (`score_sm`), floor-calibrated excess score
    (`score_cal_p25`), 256x256 smoothed anomaly maps, and raw 32x32 distance grids.
    """
    blur_k = _get_gaussian_kernel2d_cached(15, 4.0, device)
    maps_sm, maps_32, img_scores_sm = [], [], []
    bank_t = bank.t().contiguous()
    bank_norm2 = (bank ** 2).sum(dim=1).unsqueeze(0)
    for i in range(0, len(test_feats), batch_size):
        fb = test_feats[i:i + batch_size].to(device)
        b, d, gh, gw = fb.shape
        flat = fb.permute(0, 2, 3, 1).reshape(-1, d)
        f_norm2 = (flat ** 2).sum(dim=1, keepdim=True)
        dist2 = torch.clamp(f_norm2 + bank_norm2 - 2.0 * (flat @ bank_t), min=0.0)
        min_d = torch.sqrt(dist2.min(dim=1).values).view(b, 1, gh, gw)
        up = F.interpolate(min_d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        sm = F.conv2d(F.pad(up, (7, 7, 7, 7), mode="reflect"), blur_k).squeeze(1)
        img_s = sm.flatten(1).max(dim=1).values
        maps_sm.append(sm.cpu().numpy())
        maps_32.append(min_d.squeeze(1).cpu().numpy())
        img_scores_sm.append(img_s.cpu().numpy())
    scores_sm = np.concatenate(img_scores_sm, axis=0)
    d32_all = np.concatenate(maps_32, axis=0)
    scores_cal = compute_floor_calibrated_score(d32_all, q=floor_q)
    return scores_sm, scores_cal, np.concatenate(maps_sm, axis=0), d32_all


def exact_auroc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sorted_s = y_score[order]
    i, n = 0, len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    pos_rank_sum = ranks[y_true == 1].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def exact_pixel_metrics_gpu(masks: np.ndarray, maps: np.ndarray, device: torch.device) -> tuple[float, float]:
    y = torch.from_numpy(masks.reshape(-1)).to(device=device, dtype=torch.bool)
    s = torch.from_numpy(maps.reshape(-1)).to(device=device, dtype=torch.float32)
    n_pos = int(y.sum().item())
    n_tot = int(y.numel())
    n_neg = n_tot - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0

    order = torch.argsort(s, descending=True)
    y_sorted = y[order].to(torch.float32)
    tp = torch.cumsum(y_sorted, dim=0)
    k = torch.arange(1, n_tot + 1, device=device, dtype=torch.float32)
    prec = tp / k
    ap = float((prec[y_sorted > 0.5].sum() / n_pos).item())

    fp = k - tp
    tpr = torch.cat([torch.zeros(1, device=device), tp / n_pos])
    fpr = torch.cat([torch.zeros(1, device=device), fp / n_neg])
    auroc = float(torch.trapezoid(tpr, fpr).item())
    return auroc, ap


@torch.no_grad()
def compute_aupro_30(masks: np.ndarray, maps: np.ndarray, device: torch.device, max_fpr: float = 0.30, n_steps: int = 200) -> float:
    """
    Fast exact connected-component Per-Region Overlap integrated over FPR in [0, 0.30].
    Uses 8-connectivity cc_label per defective image + GPU sorted negative thresholds.
    """
    neg_mask = (masks == 0)
    neg_scores = torch.from_numpy(maps[neg_mask]).to(device=device, dtype=torch.float32)
    if neg_scores.numel() == 0:
        return 0.0
    neg_sorted, _ = torch.sort(neg_scores)
    n_neg = neg_sorted.numel()

    fpr_grid = np.linspace(0.0, max_fpr, n_steps + 1)
    # idx in neg_sorted for (1 - fpr)
    idx_np = np.clip(np.round((1.0 - fpr_grid) * (n_neg - 1)).astype(np.int64), 0, n_neg - 1)
    thresh = neg_sorted[torch.from_numpy(idx_np).to(device)].cpu().numpy()
    thresh[0] = float(neg_sorted[-1].item()) + 1e-7

    comp_overlaps = []
    struct = np.ones((3, 3), dtype=np.int32)
    for img_i in range(len(masks)):
        m = masks[img_i]
        if not np.any(m > 0):
            continue
        lbl, n_comp = cc_label(m > 0, structure=struct)
        sc_img = maps[img_i]
        for cid in range(1, n_comp + 1):
            c_sc = sc_img[lbl == cid]
            if c_sc.size == 0:
                continue
            ov = (c_sc[:, None] >= thresh[None, :]).mean(axis=0)
            comp_overlaps.append(ov)

    if not comp_overlaps:
        return 0.0
    mean_pro = np.mean(comp_overlaps, axis=0)
    return float(np.trapezoid(mean_pro, fpr_grid) / max_fpr)


def build_image_histograms(masks: np.ndarray, maps: np.ndarray, n_bins: int = 1024):
    s_min = float(maps.min())
    s_max = float(maps.max())
    edges = np.linspace(s_min, s_max + 1e-8, n_bins + 1)
    n_img = len(masks)
    pos_h = np.zeros((n_img, n_bins), dtype=np.int64)
    neg_h = np.zeros((n_img, n_bins), dtype=np.int64)
    for i in range(n_img):
        m = masks[i].ravel() > 0
        sc = maps[i].ravel()
        if m.any():
            pos_h[i] = np.histogram(sc[m], bins=edges)[0]
        if (~m).any():
            neg_h[i] = np.histogram(sc[~m], bins=edges)[0]
    return pos_h, neg_h


def metrics_from_hist(pos_c: np.ndarray, neg_c: np.ndarray) -> tuple[float, float]:
    tp = np.cumsum(pos_c[::-1]).astype(np.float64)
    fp = np.cumsum(neg_c[::-1]).astype(np.float64)
    n_pos, n_neg = tp[-1], fp[-1]
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0
    tpr = np.concatenate(([0.0], tp / n_pos))
    fpr = np.concatenate(([0.0], fp / n_neg))
    auroc = float(np.trapezoid(tpr, fpr))
    denom = tp + fp
    prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    ap = float((prec * pos_c[::-1]).sum() / n_pos)
    return auroc, ap


def paired_bootstrap_ad(
    labels_all: np.ndarray,
    img_scores_a: np.ndarray,
    img_scores_b: np.ndarray,
    pos_h_a: np.ndarray,
    neg_h_a: np.ndarray,
    pos_h_b: np.ndarray,
    neg_h_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(labels_all == 1)[0]
    neg_idx = np.where(labels_all == 0)[0]
    d_img, d_pap = [], []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        y_b = labels_all[idx]
        d_img.append(exact_auroc_np(y_b, img_scores_b[idx]) - exact_auroc_np(y_b, img_scores_a[idx]))
        _, ap_a = metrics_from_hist(pos_h_a[idx].sum(axis=0), neg_h_a[idx].sum(axis=0))
        _, ap_b = metrics_from_hist(pos_h_b[idx].sum(axis=0), neg_h_b[idx].sum(axis=0))
        d_pap.append(ap_b - ap_a)

    def summarize(arr):
        a = np.asarray(arr, dtype=np.float64)
        p_pos = float(np.mean(a >= 0.0))
        p_neg = float(np.mean(a <= 0.0))
        return {
            "mean_diff": float(a.mean()),
            "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "p_two_sided": float(min(1.0, 2.0 * min(p_pos, p_neg))),
        }

    return {"delta_image_auroc": summarize(d_img), "delta_pixel_ap": summarize(d_pap)}
