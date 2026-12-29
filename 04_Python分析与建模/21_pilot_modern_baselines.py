from __future__ import annotations

import gc
import io
import itertools
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import scipy.ndimage as ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

THIS_DIR = Path(__file__).resolve().parent
TP_DIR = THIS_DIR / "third_party_baselines"
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(TP_DIR))

from ri_specad import (
    IMG_SIZE,
    compute_aupro_30,
    exact_auroc_np,
    exact_pixel_metrics_gpu,
    load_ad_category,
    set_seed,
)
import simplenet_common as sn_common
from efficientad_common import get_autoencoder, get_pdn_small

ROOT = THIS_DIR.parent
RAW_DIR = ROOT / "01_原始实验数据"
RESULTS_DIR = ROOT / "05_实验结果"
TEACHER_SMALL_PATH = TP_DIR / "teacher_small.pth"
PILOT_CATS = ["bottle", "grid"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Official SimpleNet (CVPR 2023) Faithful Wrapper on 256x256 Zero-CenterCrop
# ---------------------------------------------------------------------------
class PatchMaker:
    """Verbatim PatchMaker from DonaldRR/SimpleNet (simplenet.py)."""

    def __init__(self, patchsize, top_k=0, stride=None):
        self.patchsize = patchsize
        self.stride = stride
        self.top_k = top_k

    def patchify(self, features, return_spatial_info=False):
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(
            kernel_size=self.patchsize, stride=self.stride, padding=padding, dilation=1
        )
        unfolded_features = unfolder(features)
        number_of_total_patches = []
        for s in features.shape[-2:]:
            n_patches = (s + 2 * padding - 1 * (self.patchsize - 1) - 1) / self.stride + 1
            number_of_total_patches.append(int(n_patches))
        unfolded_features = unfolded_features.reshape(
            *features.shape[:2], self.patchsize, self.patchsize, -1
        )
        unfolded_features = unfolded_features.permute(0, 4, 1, 2, 3)
        if return_spatial_info:
            return unfolded_features, number_of_total_patches
        return unfolded_features

    def unpatch_scores(self, x, batchsize):
        return x.reshape(batchsize, -1, *x.shape[1:])


def sn_init_weight(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
    elif isinstance(m, nn.Conv2d):
        nn.init.xavier_normal_(m.weight)


class SimpleNetProjection(nn.Module):
    def __init__(self, in_planes: int, out_planes: int | None = None):
        super().__init__()
        if out_planes is None:
            out_planes = in_planes
        self.layers = nn.Sequential()
        self.layers.add_module("0fc", nn.Linear(in_planes, out_planes))
        self.apply(sn_init_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SimpleNetDiscriminator(nn.Module):
    def __init__(self, in_planes: int, n_layers: int = 2, hidden: int = 1024):
        super().__init__()
        self.body = nn.Sequential()
        _hidden = in_planes if hidden is None else hidden
        for i in range(n_layers - 1):
            _in = in_planes if i == 0 else _hidden
            self.body.add_module(
                f"block{i + 1}",
                nn.Sequential(
                    nn.Linear(_in, _hidden),
                    nn.BatchNorm1d(_hidden),
                    nn.LeakyReLU(0.2),
                ),
            )
        self.tail = nn.Linear(_hidden, 1, bias=False)
        self.apply(sn_init_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tail(self.body(x))


class SimpleNetWrapper(nn.Module):
    """Official DonaldRR/SimpleNet (CVPR 2023) modules using WRN50 layer2+layer3, 1536-d."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        self.backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1).to(device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.patch_maker = PatchMaker(patchsize=3, stride=1)
        self.feature_aggregator = sn_common.NetworkFeatureAggregator(
            self.backbone, ["layer2", "layer3"], device, train_backbone=False
        )
        feat_dims = self.feature_aggregator.feature_dimensions((3, IMG_SIZE, IMG_SIZE))
        self.preprocessing = sn_common.Preprocessing(feat_dims, 1536).to(device)
        self.preadapt_aggregator = sn_common.Aggregator(target_dim=1536).to(device)
        self.pre_projection = SimpleNetProjection(1536, 1536).to(device)
        self.discriminator = SimpleNetDiscriminator(1536, n_layers=2, hidden=1024).to(device)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def _embed(self, images: torch.Tensor):
        b = len(images)
        xn = (images - self.mean) / self.std
        self.feature_aggregator.eval()
        feats_dict = self.feature_aggregator(xn)
        features = [feats_dict["layer2"], feats_dict["layer3"]]
        features = [self.patch_maker.patchify(x, return_spatial_info=True) for x in features]
        patch_shapes = [x[1] for x in features]
        features = [x[0] for x in features]
        ref_hw = patch_shapes[0]
        for i in range(1, len(features)):
            _f = features[i]
            pdim = patch_shapes[i]
            _f = _f.reshape(_f.shape[0], pdim[0], pdim[1], *_f.shape[2:])
            _f = _f.permute(0, -3, -2, -1, 1, 2)
            perm_shape = _f.shape
            _f = _f.reshape(-1, *_f.shape[-2:])
            _f = F.interpolate(_f.unsqueeze(1), size=(ref_hw[0], ref_hw[1]), mode="bilinear", align_corners=False).squeeze(1)
            _f = _f.reshape(*perm_shape[:-2], ref_hw[0], ref_hw[1])
            _f = _f.permute(0, -2, -1, 1, 2, 3)
            _f = _f.reshape(len(_f), -1, *_f.shape[-3:])
            features[i] = _f
        features = [x.reshape(-1, *x.shape[-3:]) for x in features]
        features = self.preprocessing(features)
        features = self.preadapt_aggregator(features)
        return features, patch_shapes[0], b

    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        self.pre_projection.eval()
        self.discriminator.eval()
        feats, hw, b = self._embed(images)
        proj = self.pre_projection(feats)
        raw_scores = -self.discriminator(proj)
        unp = self.patch_maker.unpatch_scores(raw_scores, batchsize=b).reshape(b, hw[0], hw[1])
        img_scores = unp.flatten(1).max(dim=1).values.cpu().numpy()
        up = F.interpolate(unp.unsqueeze(1), size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
        maps = np.stack([ndimage.gaussian_filter(m, sigma=4) for m in up], axis=0).astype(np.float32)
        return img_scores.astype(np.float64), maps


def eval_scores_unified(img_scores: np.ndarray, maps: np.ndarray, masks: np.ndarray, labels: np.ndarray, device: torch.device) -> dict:
    i_auc = exact_auroc_np(labels, img_scores) * 100.0
    p_auc, p_ap = exact_pixel_metrics_gpu(masks, maps, device)
    aupro = compute_aupro_30(masks, maps, device) * 100.0
    return {
        "image_auroc": round(i_auc, 2),
        "pixel_auroc": round(p_auc * 100.0, 2),
        "pixel_ap": round(p_ap * 100.0, 2),
        "aupro_30": round(aupro, 2),
    }


def serialized_mb(modules: list[nn.Module]) -> float:
    buf = io.BytesIO()
    state = [m.state_dict() for m in modules]
    torch.save(state, buf)
    return round(len(buf.getvalue()) / 1048576.0, 3)


def run_simplenet_pilot(cat: str, tr: torch.Tensor, te: torch.Tensor, masks: np.ndarray, lb: np.ndarray, device: torch.device) -> dict:
    set_seed(42)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = SimpleNetWrapper(device)
    proj_opt = torch.optim.AdamW(model.pre_projection.parameters(), lr=1e-4)
    dsc_opt = torch.optim.Adam(model.discriminator.parameters(), lr=2e-4, weight_decay=1e-5)

    meta_epochs = 40
    gan_epochs = 4
    batch_size = 8
    noise_std = 0.015
    dsc_margin = 0.5
    milestones_ep = {40, 80, 120, 160}
    milestone_logs = {}

    @torch.no_grad()
    def eval_test_only() -> dict:
        all_s, all_m = [], []
        for i in range(0, len(te), 16):
            s_b, m_b = model.predict_batch(te[i:i + 16].to(device))
            all_s.append(s_b)
            all_m.append(m_b)
        return eval_scores_unified(np.concatenate(all_s), np.concatenate(all_m), masks, lb, device)

    t0 = time.time()
    n_tr = len(tr)
    raw_chunks = []
    with torch.no_grad():
        for i in range(0, n_tr, 16):
            rf, hw, b_sz = model._embed(tr[i:i + 16].to(device))
            raw_chunks.append(rf.reshape(b_sz, hw[0] * hw[1], 1536).cpu())
    raw_feats_all = torch.cat(raw_chunks, dim=0)  # [N_tr, 1024, 1536] CPU float32
    del raw_chunks
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    feat_extract_sec = time.time() - t0
    print(f"    [SimpleNet {cat:8s}] Cached frozen WRN50 patches {tuple(raw_feats_all.shape)} in {feat_extract_sec:.2f}s", flush=True)

    eval_wall = 0.0
    t_head0 = time.time()
    ep_counter = 0
    for _ in range(meta_epochs):
        for _ in range(gan_epochs):
            ep_counter += 1
            model.pre_projection.train()
            model.discriminator.train()
            perm = torch.randperm(n_tr)
            for idx_start in range(0, n_tr, batch_size):
                b_idx = perm[idx_start:idx_start + batch_size]
                if len(b_idx) < 2:
                    continue
                raw_feats = raw_feats_all[b_idx].reshape(-1, 1536).to(device)
                proj_opt.zero_grad()
                dsc_opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    true_feats = model.pre_projection(raw_feats)
                    noise = torch.randn_like(true_feats) * noise_std
                    fake_feats = true_feats + noise
                    scores = model.discriminator(torch.cat([true_feats, fake_feats], dim=0))
                    true_scores = scores[:len(true_feats)]
                    fake_scores = scores[len(true_feats):]
                    loss = torch.clamp(-true_scores + dsc_margin, min=0.0).mean() + torch.clamp(fake_scores + dsc_margin, min=0.0).mean()
                loss.backward()
                proj_opt.step()
                dsc_opt.step()
            if ep_counter in milestones_ep:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = round(feat_extract_sec + (time.time() - t_head0 - eval_wall), 2)
                te0 = time.time()
                m_res = eval_test_only()
                eval_wall += time.time() - te0
                milestone_logs[f"ep_{ep_counter}"] = {"train_sec": elapsed, **m_res}
                print(
                    f"    [SimpleNet {cat:8s} ep={ep_counter:3d} {elapsed:6.1f}s] "
                    f"I={m_res['image_auroc']:5.2f} | P-AUC={m_res['pixel_auroc']:5.2f} | P-AP={m_res['pixel_ap']:5.2f} | PRO={m_res['aupro_30']:5.2f}",
                    flush=True,
                )

    del raw_feats_all
    total_train_sec = milestone_logs["ep_160"]["train_sec"]
    peak_vram = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
    head_mb = serialized_mb([model.pre_projection, model.discriminator])
    full_mb = serialized_mb([model.backbone, model.preprocessing, model.preadapt_aggregator, model.pre_projection, model.discriminator])

    del model, proj_opt, dsc_opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "final_ep160": milestone_logs["ep_160"],
        "milestones": milestone_logs,
        "feat_extract_sec": round(feat_extract_sec, 2),
        "head_train_sec_ep160": round(total_train_sec - feat_extract_sec, 2),
        "train_sec_ep160": total_train_sec,
        "peak_vram_mb": peak_vram,
        "head_ckpt_mb": head_mb,
        "full_infer_ckpt_mb": full_mb,
    }


# ---------------------------------------------------------------------------
# Official EfficientAD-S (WACV 2024) Faithful Wrapper on 256x256 Zero-CenterCrop
# ---------------------------------------------------------------------------
@torch.no_grad()
def efficientad_teacher_norm(teacher: nn.Module, imgs: torch.Tensor, mean_b: torch.Tensor, std_b: torch.Tensor, device: torch.device):
    means = []
    for i in range(0, len(imgs), 16):
        xb = (imgs[i:i + 16].to(device) - mean_b) / std_b
        out = teacher(xb)
        means.append(out.mean(dim=(0, 2, 3)))
    c_mean = torch.stack(means).mean(dim=0).view(1, -1, 1, 1)

    vars_list = []
    for i in range(0, len(imgs), 16):
        xb = (imgs[i:i + 16].to(device) - mean_b) / std_b
        out = teacher(xb)
        vars_list.append(((out - c_mean) ** 2).mean(dim=(0, 2, 3)))
    c_std = torch.sqrt(torch.stack(vars_list).mean(dim=0).view(1, -1, 1, 1) + 1e-12)
    return c_mean, c_std


@torch.no_grad()
def efficientad_predict_raw(x_norm: torch.Tensor, teacher: nn.Module, student: nn.Module, ae: nn.Module, t_mean: torch.Tensor, t_std: torch.Tensor):
    t_out = (teacher(x_norm) - t_mean) / t_std
    s_out = student(x_norm)
    ae_out = ae(x_norm)
    map_st = torch.mean((t_out - s_out[:, :384]) ** 2, dim=1, keepdim=True)
    map_ae = torch.mean((ae_out - s_out[:, 384:]) ** 2, dim=1, keepdim=True)
    return map_st, map_ae


def fast_color_jitter(raw_img: torch.Tensor, choice: int, factor: float) -> torch.Tensor:
    """Pure-GPU tensor equivalent of RandomChoice([ColorJitter(0.2) x 3]) with 0 Python RNG sync."""
    if choice == 0:  # brightness
        return torch.clamp(raw_img * factor, 0.0, 1.0)
    gray = 0.2989 * raw_img[:, 0:1] + 0.5870 * raw_img[:, 1:2] + 0.1140 * raw_img[:, 2:3]
    if choice == 1:  # contrast
        mean_g = gray.mean(dim=(-2, -1), keepdim=True)
        return torch.clamp(factor * raw_img + (1.0 - factor) * mean_g, 0.0, 1.0)
    # saturation
    return torch.clamp(factor * raw_img + (1.0 - factor) * gray, 0.0, 1.0)


def run_efficientad_pilot(cat: str, tr: torch.Tensor, te: torch.Tensor, masks: np.ndarray, lb: np.ndarray, device: torch.device) -> dict:
    set_seed(42)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    mean_b = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_b = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    teacher = get_pdn_small(384).to(device)
    teacher.load_state_dict(torch.load(TEACHER_SMALL_PATH, map_location="cpu"))
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    student = get_pdn_small(768).to(device)
    ae = get_autoencoder(384).to(device)

    n_all = len(tr)
    n_train = max(1, int(0.9 * n_all))
    perm = torch.randperm(n_all, generator=torch.Generator().manual_seed(42))
    tr_sub = tr[perm[:n_train]]
    val_sub = tr[perm[n_train:]] if n_all - n_train > 0 else tr_sub

    t_setup0 = time.time()
    t_mean, t_std = efficientad_teacher_norm(teacher, tr_sub, mean_b, std_b, device)
    tr_gpu = tr_sub.to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    setup_sec = time.time() - t_setup0

    total_steps = 70000
    milestones = {10000, 20000, 35000, 70000}
    milestone_logs = {}

    optimizer = torch.optim.Adam(itertools.chain(student.parameters(), ae.parameters()), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(0.95 * total_steps), gamma=0.1)

    @torch.no_grad()
    def evaluate_current() -> dict:
        student.eval()
        ae.eval()
        m_sts, m_aes = [], []
        for i in range(0, len(val_sub), 16):
            xv = (val_sub[i:i + 16].to(device) - mean_b) / std_b
            mst, mae = efficientad_predict_raw(xv, teacher, student, ae, t_mean, t_std)
            m_sts.append(mst)
            m_aes.append(mae)
        m_st_val = torch.cat(m_sts, dim=0)
        m_ae_val = torch.cat(m_aes, dim=0)
        q_st_s = torch.quantile(m_st_val, 0.9)
        q_st_e = torch.quantile(m_st_val, 0.995)
        q_ae_s = torch.quantile(m_ae_val, 0.9)
        q_ae_e = torch.quantile(m_ae_val, 0.995)

        all_maps = []
        for i in range(0, len(te), 16):
            xt = (te[i:i + 16].to(device) - mean_b) / std_b
            mst, mae = efficientad_predict_raw(xt, teacher, student, ae, t_mean, t_std)
            mst = 0.1 * (mst - q_st_s) / (q_st_e - q_st_s + 1e-12)
            mae = 0.1 * (mae - q_ae_s) / (q_ae_e - q_ae_s + 1e-12)
            comb = 0.5 * mst + 0.5 * mae
            comb = F.pad(comb, (4, 4, 4, 4))
            up = F.interpolate(comb, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False).squeeze(1)
            all_maps.append(up.cpu().numpy().astype(np.float32))
        maps = np.concatenate(all_maps, axis=0)
        img_scores = maps.reshape(len(maps), -1).max(axis=1).astype(np.float64)
        student.train()
        ae.train()
        return eval_scores_unified(img_scores, maps, masks, lb, device)

    train_wall_acc = setup_sec
    student.train()
    ae.train()
    last_milestone = "step_10000"
    stop_step = total_steps

    rng_py = np.random.default_rng(42)
    rand_indices = rng_py.integers(0, len(tr_gpu), size=total_steps).tolist()
    rand_choices = rng_py.integers(0, 3, size=total_steps).tolist()
    rand_factors = (0.8 + 0.4 * rng_py.random(size=total_steps)).tolist()
    k_hard = max(1, int(round(0.001 * (384 * 56 * 56))))
    t_seg = time.time()
    for step in range(1, total_steps + 1):
        idx = rand_indices[step - 1]
        raw_img = tr_gpu[idx:idx + 1]
        img_st = (raw_img - mean_b) / std_b
        img_ae = (fast_color_jitter(raw_img, rand_choices[step - 1], rand_factors[step - 1]) - mean_b) / std_b
        x_both = torch.cat([img_st, img_ae], dim=0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                t_both = (teacher(x_both) - t_mean) / t_std
            t_out_st = t_both[0:1]
            t_out_ae = t_both[1:2]

            s_both = student(x_both)
            s_out_st = s_both[0:1, :384]
            s_out_ae = s_both[1:2, 384:]

            dist_st = (t_out_st - s_out_st) ** 2
            loss_hard = torch.topk(dist_st.reshape(-1), k=k_hard, largest=True, sorted=False).values.mean()

            ae_out = ae(img_ae)
            loss_ae = torch.mean((t_out_ae - ae_out) ** 2)
            loss_stae = torch.mean((ae_out - s_out_ae) ** 2)
            loss_total = loss_hard + loss_ae + loss_stae

        optimizer.zero_grad(set_to_none=True)
        loss_total.backward()
        optimizer.step()
        scheduler.step()

        if step in milestones:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            train_wall_acc += time.time() - t_seg
            m_res = evaluate_current()
            last_milestone = f"step_{step}"
            milestone_logs[last_milestone] = {"train_sec": round(train_wall_acc, 2), **m_res}
            print(
                f"    [EfficientAD-S {cat:8s} step={step:5d} {train_wall_acc:6.1f}s] "
                f"I={m_res['image_auroc']:5.2f} | P-AUC={m_res['pixel_auroc']:5.2f} | P-AP={m_res['pixel_ap']:5.2f} | PRO={m_res['aupro_30']:5.2f}",
                flush=True,
            )
            if step == 10000:
                if train_wall_acc > 90.0:
                    stop_step = 20000
                elif train_wall_acc > 45.0:
                    stop_step = 35000
            if step >= stop_step:
                break
            t_seg = time.time()

    peak_vram = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
    full_mb = serialized_mb([teacher, student, ae])

    del teacher, student, ae, tr_gpu, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "final": milestone_logs[last_milestone],
        "final_step": last_milestone,
        "milestones": milestone_logs,
        "train_sec_final": milestone_logs[last_milestone]["train_sec"],
        "peak_vram_mb": peak_vram,
        "full_infer_ckpt_mb": full_mb,
    }


@torch.no_grad()
def benchmark_modern_idle_latency(device: torch.device) -> dict:
    print("\n=== Strict Idle Latency: SimpleNet & EfficientAD-S (Same Runtime, PyTorch 2.13) ===", flush=True)
    x_dummy = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    orig_threads = torch.get_num_threads()
    res = {}

    # 1. SimpleNet
    sn_gpu = SimpleNetWrapper(device).eval()
    xg = x_dummy.to(device)
    for _ in range(10):
        _ = sn_gpu.predict_batch(xg)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = sn_gpu.predict_batch(xg)
    if device.type == "cuda":
        torch.cuda.synchronize()
    sn_gpu_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    del sn_gpu

    sn_cpu = SimpleNetWrapper(torch.device("cpu")).eval()
    sn_cpu_stats = {}
    for nth in [8, 1]:
        torch.set_num_threads(nth)
        for _ in range(5):
            _ = sn_cpu.predict_batch(x_dummy)
        t0 = time.perf_counter()
        for _ in range(25):
            _ = sn_cpu.predict_batch(x_dummy)
        ms = (time.perf_counter() - t0) * 1000.0 / 25.0
        sn_cpu_stats[f"cpu_{nth}t_ms"] = round(ms, 2)
        sn_cpu_stats[f"cpu_{nth}t_fps"] = round(1000.0 / ms, 2)
    del sn_cpu
    res["SimpleNet_WRN50"] = {
        "gpu_ms": round(sn_gpu_ms, 2),
        "gpu_fps": round(1000.0 / sn_gpu_ms, 1),
        **sn_cpu_stats,
    }
    print(
        f"  [LAT SimpleNet_WRN50] GPU={sn_gpu_ms:5.2f}ms | CPU-8T={sn_cpu_stats['cpu_8t_ms']:6.2f}ms ({sn_cpu_stats['cpu_8t_fps']:5.2f} FPS) "
        f"| CPU-1T={sn_cpu_stats['cpu_1t_ms']:6.2f}ms ({sn_cpu_stats['cpu_1t_fps']:5.2f} FPS)",
        flush=True,
    )

    # 2. EfficientAD-S
    def build_ead(dev):
        t = get_pdn_small(384).to(dev).eval()
        s = get_pdn_small(768).to(dev).eval()
        a = get_autoencoder(384).to(dev).eval()
        tm = torch.zeros((1, 384, 1, 1), device=dev)
        ts = torch.ones((1, 384, 1, 1), device=dev)
        mb = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        sb = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
        return t, s, a, tm, ts, mb, sb

    def ead_infer(xb, bundle):
        t, s, a, tm, ts, mb, sb = bundle
        xn = (xb - mb) / sb
        mst, mae = efficientad_predict_raw(xn, t, s, a, tm, ts)
        comb = F.pad(0.5 * mst + 0.5 * mae, (4, 4, 4, 4))
        up = F.interpolate(comb, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        _ = up.flatten().max()

    b_gpu = build_ead(device)
    for _ in range(10):
        ead_infer(xg, b_gpu)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        ead_infer(xg, b_gpu)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ead_gpu_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    del b_gpu

    b_cpu = build_ead(torch.device("cpu"))
    ead_cpu_stats = {}
    for nth in [8, 1]:
        torch.set_num_threads(nth)
        for _ in range(5):
            ead_infer(x_dummy, b_cpu)
        t0 = time.perf_counter()
        for _ in range(25):
            ead_infer(x_dummy, b_cpu)
        ms = (time.perf_counter() - t0) * 1000.0 / 25.0
        ead_cpu_stats[f"cpu_{nth}t_ms"] = round(ms, 2)
        ead_cpu_stats[f"cpu_{nth}t_fps"] = round(1000.0 / ms, 2)
    del b_cpu
    torch.set_num_threads(orig_threads)

    res["EfficientAD_S"] = {
        "gpu_ms": round(ead_gpu_ms, 2),
        "gpu_fps": round(1000.0 / ead_gpu_ms, 1),
        **ead_cpu_stats,
    }
    print(
        f"  [LAT EfficientAD_S  ] GPU={ead_gpu_ms:5.2f}ms | CPU-8T={ead_cpu_stats['cpu_8t_ms']:6.2f}ms ({ead_cpu_stats['cpu_8t_fps']:5.2f} FPS) "
        f"| CPU-1T={ead_cpu_stats['cpu_1t_ms']:6.2f}ms ({ead_cpu_stats['cpu_1t_fps']:5.2f} FPS)",
        flush=True,
    )
    return res


def check_nan_inf(obj) -> bool:
    if isinstance(obj, float):
        return not np.isfinite(obj)
    if isinstance(obj, dict):
        return any(check_nan_inf(v) for v in obj.values())
    if isinstance(obj, list):
        return any(check_nan_inf(v) for v in obj)
    return False


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Stage 3 Pilot (SimpleNet & EfficientAD-S on bottle & grid) | Device={device} | IMG_SIZE={IMG_SIZE}", flush=True)

    pilot_results = {}
    for cat in PILOT_CATS:
        print(f"\n--- Running Pilot Category: mvtec/{cat} ---", flush=True)
        tr, te, mk, lb, _ = load_ad_category("mvtec", RAW_DIR, cat, IMG_SIZE)
        masks = mk.numpy()
        sn_res = run_simplenet_pilot(cat, tr, te, masks, lb, device)
        ead_res = run_efficientad_pilot(cat, tr, te, masks, lb, device)
        pilot_results[f"mvtec/{cat}"] = {"SimpleNet_WRN50": sn_res, "EfficientAD_S": ead_res}
        del tr, te, mk, masks

    latency = benchmark_modern_idle_latency(device)

    out = {
        "experiment": "Stage3_Pilot_SimpleNet_and_EfficientAD_S",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "img_size": IMG_SIZE,
        "pilot_categories": pilot_results,
        "idle_latency": latency,
        "has_nan_or_inf": False,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out["has_nan_or_inf"] = check_nan_inf(out)
    out_path = RESULTS_DIR / "pilot_modern_baselines_v3.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} | nan_inf={out['has_nan_or_inf']} | elapsed={out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
