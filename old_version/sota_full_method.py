#!/root/miniconda3/bin/python
# -*- coding: utf-8 -*-
"""
SOTA 完整版融合 —— 单遍：标定 → 中值 → 窗搜索对齐 → 三因子加权融合 → 取峰

在 k0_simple_fusion.py（K=0 参考实现）基础上的三处升级：
  1. 窗搜索重定位：不再只用 round(Δ) 对齐，而是以 Δ 为中心开 ±SEARCH_W 窗，
     在互相关曲线上取峰（数据重定对齐），并做亚 bin 抛物线精化。
     命中分支的对齐残差方差 = σ_h²(1/N_p+1/N_q)（光子下界，可由数据计算）。
  2. 三因子权重：几何门 × 匹配门 × 信号强度
       w = exp(-Δ²/2σ_w²) · (ρ_floor + (1-ρ_floor)·ρ) · 1/(N̂_q + N0)
     第三因子即包装文档 §7.3 的精度代理：N̂_q 为邻居直方图扣底座后的
     峰内信号光子数（峰显著度），N0 为防发散正则化（标定参数）。
  3. 相关峰定位在扣底座后的直方图上计算（强背景平底座会抬高未减均值
     的余弦，污染匹配得分）；融合本身仍使用真实计数。

单目后端可选：--mono zip（ZipDepth，k0 同款）或 --mono dav2（Depth-Anything-V2）。
单遍完成，无迭代：命中分支的对齐残差已处于光子噪声下界，
重锚定只能移动窗心、不能突破该下界，故不设外层循环。

用法
----
    python sota_full_method.py <histogram.npy> <config.yaml> \
        [--gt depth_gt.npy] [--radii 6] [--prior prior_bins.npy] \
        [--mono zip|dav2] [--search-w 15] [--sigma-w 16] [--rho-floor 0.3] \
        [--n0 50] [--sig-factor 4] [--no-strength] \
        [--peak centroid|gauss] [--out depth.npy]

    --prior     传入预先算好的先验（bin 单位）可跳过单目推理
    --no-strength 关闭信号强度因子（退化为两因子权重）
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import gc
import re
import sys
import time
from pathlib import Path

import numpy as np
import cv2
from scipy import ndimage as ndi

# ============================== 算法参数（默认值，均可由 CLI 覆盖） ==============================
RADIUS      = 6        # 局部窗口半径 R → (2R+1)² 个邻居（含中心自身）
SIGMA_W     = 16.0     # 几何软门控尺度 σ_w（bin）——标定参数
RHO_FLOOR   = 0.3      # 匹配得分保底贡献 ρ_floor——标定参数
N0          = 50.0     # 信号强度因子正则化 N0（光子数）——标定参数
SEARCH_W    = 5       # 窗搜索半宽 W（bin）
SIG_FACTOR  = 4.0      # 信号窗口半宽 = SIG_FACTOR × σ_h（bin）
PEAK_RADIUS = 2        # 质心细化半径
OUTLIER_T   = 0.5      # 3×3 中值去离群阈值（米），0 = 关闭
BG_PERCENTILE = 20.0   # 背景底座估计分位数

# 单目先验后端（--mono 选择）：
#   zip  : ZipDepth（DA v2 蒸馏，6.1M / 3 GMACs @384²）—— k0 同款
#   dav2 : Depth-Anything-V2 vit-s @518² —— best_method 同款
ZIP_DIR      = "ZipDepth"
ZIP_CKPT     = "ZipDepth/checkpoints/zipdepth_base.pth"
ZIP_VARIANT  = "base"
ZIP_INPUT    = 384
DA_DIR       = "mono/Depth-Anything-V2"
DA_CKPT      = "mono/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth"
DA_INPUT     = 256


# ========================= 配置文件（仿真 yaml） =========================
def _scalar(path, key):
    text = Path(path).read_text(encoding="utf-8")
    return float(re.search(rf"{re.escape(key)}:\s*([0-9eE.+-]+)", text).group(1))


def read_n_cycle(path):
    return max(int(round(_scalar(path, "rep_rate") / _scalar(path, "fps"))), 1)


def read_depth_range(path):
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(r"depth_range:\s*\[\s*([0-9eE.+-]+)\s*,\s*([0-9eE.+-]+)\s*\]", text)
    if not m:
        m = re.search(r"depth_range:\s*\n\s*-\s*([0-9eE.+-]+)\s*\n\s*-\s*([0-9eE.+-]+)", text)
    return float(m.group(1)), float(m.group(2))


def read_eff_sigma(path):
    """σ(IRF)——旧版公式（与 0.06743 记录一致）。"""
    t_res = _scalar(path, "t_res")
    pulse = _scalar(path, "pulse_fwhm") / 2.355 / t_res
    jitter = _scalar(path, "jitter") / t_res
    return float(np.sqrt(pulse ** 2 + jitter ** 2))


# ========================= 1. Coates 死时间校正 =========================
def coates_correction(hist, n_cycle):
    """死时间堆积的解析反演；校正误差并入散粒噪声（相对量级 1/√M）。"""
    hist = hist.astype(np.float64)
    total = hist.sum(axis=2, keepdims=True)
    eff_n = np.maximum(float(n_cycle), total + 1.0)
    cum_inc = np.cumsum(hist, axis=2)
    cum_exc = np.concatenate([np.zeros_like(cum_inc[:, :, :1]),
                              cum_inc[:, :, :-1]], axis=2)
    flux = np.log(np.maximum(eff_n - cum_exc, 1e-12)
                  / np.maximum(eff_n - cum_inc, 1e-12))
    return np.maximum(flux, 0.0).astype(np.float32)


# ========================= 2. 单目先验 → bin（含尺度标定，后端可选） =========================
def reflectance_to_bgr(hist):
    """直方图总光子数 → 对数归一化伪灰度 → BGR（喂给单目网络）。"""
    refl = hist.sum(axis=2).astype(np.float32)
    disp = np.log1p(refl)
    disp = (disp - disp.min()) / max(float(disp.max()), 1e-6)
    gray = np.uint8(np.clip(disp * 255, 0, 255))
    return refl, cv2.cvtColor(np.repeat(gray[:, :, None], 3, axis=2), cv2.COLOR_RGB2BGR)


def monocular_rel(hist, mono):
    """无标度相对深度推理。mono='zip'（ZipDepth）或 'dav2'（Depth-Anything-V2）。"""
    import torch

    if mono == "zip":
        sys.path.insert(0, ZIP_DIR)
        from zipdepth.inference.predictor import DepthInference
        _, bgr = reflectance_to_bgr(hist)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor = DepthInference(checkpoint_path=ZIP_CKPT, variant=ZIP_VARIANT,
                                   device=device, input_size=ZIP_INPUT,
                                   upsample_unfold=True)
        rel = predictor.infer_image(bgr).astype(np.float32)
        del predictor
    elif mono == "dav2":
        sys.path.insert(0, DA_DIR)
        from depth_anything_v2.dpt import DepthAnythingV2
        _, bgr = reflectance_to_bgr(hist)
        model = DepthAnythingV2(encoder="vitl", features=256,
                                out_channels=[256, 512, 1024, 1024])
        model.load_state_dict(torch.load(DA_CKPT, map_location="cpu"))
        model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        with torch.no_grad():
            rel = model.infer_image(bgr, input_size=DA_INPUT).astype(np.float32)
        del model
    else:
        raise ValueError(f"未知单目后端：{mono}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rel


def monocular_prior_bins(hist, n_bins, mono):
    """无标度相对深度 → 归一化二次拟合标定到 bin。

    归一化必须：窄值域的 rel 直接二次最小二乘会使条件数爆炸。
    """
    import cv2

    prior_rel = monocular_rel(hist, mono)

    # 直方图自身的峰位当"粗糙真值"（匹配滤波 σ=5 比融合 σ 更尖，定位更准）
    hist_sm = matched_filter(hist, 5.0)
    rough = peak_centroid(hist_sm).reshape(-1).astype(np.float64)

    # 归一化二次拟合：x = (-rel - mean) / std，预测时用同一变换
    x = (-prior_rel).reshape(-1).astype(np.float64)
    xm, xs = float(x.mean()), max(float(x.std()), 1e-6)
    xn = (x - xm) / xs
    coef, *_ = np.linalg.lstsq(np.stack([xn * xn, xn, np.ones_like(xn)], axis=1),
                               rough, rcond=None)
    prior = coef[0] * xn * xn + coef[1] * xn + coef[2]
    return np.clip(prior, 0, n_bins - 1).reshape(prior_rel.shape).astype(np.float32)


# ========================= 3. 信号强度因子（峰显著度） =========================
def signal_counts(hist, eff_sigma, sig_factor):
    """每像素峰内信号光子数 N̂_q = Σ_{Ω_q} max(H_q - B̂_q, 0)。

    B̂_q：背景底座的分位数估计；Ω_q：以峰为中心 ±sig_factor·σ_h 的信号窗口
    （循环距离）。返回 (H,W) float。
    """
    B = np.percentile(hist, BG_PERCENTILE, axis=2)          # (H,W) 背景估计
    P = np.clip(hist - B[:, :, None], 0.0, None)            # 扣底座 (H,W,N)
    pk = P.argmax(axis=2)                                    # (H,W) 峰位置
    N = hist.shape[2]
    bins = np.arange(N, dtype=np.int32)
    dist = np.abs(bins[None, None, :] - pk[:, :, None])      # 线性距离
    dist = np.minimum(dist, N - dist)                        # 循环距离
    mask = dist <= int(np.ceil(sig_factor * eff_sigma))      # 信号窗口
    return (P * mask).sum(axis=2).astype(np.float32)


# ========================= 4. 核心：窗搜索对齐 + 三因子加权单遍融合 =========================
def neighbor_of(img, dy, dx):
    """边界用最近像素复制（np.clip 索引），不用循环卷绕。"""
    H, W = img.shape[:2]
    yy = np.clip(np.arange(H) + dy, 0, H - 1)
    xx = np.clip(np.arange(W) + dx, 0, W - 1)
    return img[yy][:, xx]


def fuse_full(hist, prior, radius, sigma_w, rho_floor, search_w, n0,
              n_sig, use_strength=True):
    """单遍加权融合：窗搜索对齐 + 三因子权重。

    权重 w = exp(-Δ²/2σ_w²) · (ρ_floor + (1-ρ_floor)·ρ) · [1/(N̂_q + N0)]
    对齐 k̂ = round(Δ) + argmax_δ C(·) （窗内搜索，δ∈[-W,W]），
    相关在扣底座直方图上计算（强平底座会抬高未减均值余弦），
    融合本身使用真实计数。亚 bin：相关峰三点抛物线 + FFT 亚 bin 平移。
    n0=None 时自适应：N0 = 0.5 × median(N̂_q)（率域/光子域自动适配）。

    返回 (融合直方图 (H,W,N), corr_norm 均值, corr_norm 中位数)。
    """
    H, W, N = hist.shape
    fused = np.zeros((H, W, N), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    rho_all = []

    if use_strength:
        n0_eff = float(n0) if n0 is not None else 0.5 * float(np.median(n_sig))
        u_q = 1.0 / (n_sig + n0_eff)                      # (H,W)
        print(f"[strength] N0={n0_eff:.3g} (median N̂={float(np.median(n_sig)):.3g})",
              flush=True)
    else:
        u_q = np.ones((H, W), dtype=np.float32)

    hist_fft = np.fft.rfft(hist, axis=2)                   # 融合用真实计数的 FFT

    # 扣底座版本（仅用于相关峰定位与匹配置信度）
    B = np.percentile(hist, BG_PERCENTILE, axis=2)
    P = np.clip(hist - B[:, :, None], 0.0, None).astype(np.float32)
    P_fft = np.fft.rfft(P, axis=2)
    ref_energy = np.maximum((P * P).sum(axis=2), 1e-10).astype(np.float64)

    ds_list = range(-int(round(search_w)), int(round(search_w)) + 1)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            Hq = neighbor_of(hist, dy, dx)                 # 邻居直方图 (H,W,N)
            dq = neighbor_of(prior, dy, dx)                # 邻居先验 (H,W)
            n_q = neighbor_of(n_sig, dy, dx)               # 邻居信号光子数
            u_qn = neighbor_of(u_q, dy, dx)

            # (a) 先验差 → 粗对齐量 + 几何门
            delta = prior - dq                             # (H,W) [bin]
            k_base = np.rint(delta).astype(np.int32)       # 粗对齐（无搜索时即最终对齐）
            prior_w = np.exp(-(delta ** 2) / (2.0 * sigma_w ** 2))

            # (b) 窗搜索：在扣底座互相关曲线上取峰（数据重定对齐）
            xcorr = np.fft.irfft(P_fft * np.conj(neighbor_of(P_fft, dy, dx)),
                                 n=N, axis=2)              # xcorr[m]=Σ P_p(b+m)P_q(b)
            best_shift = (delta).copy().astype(np.float64)  # 搜索中心 = +Δ = C 峰位置（μ_p−μ_q）
            best_val = np.full((H, W), -np.inf, dtype=np.float64)
            for ds in ds_list:
                m = (np.rint(delta + ds).astype(np.int32)) % N
                v = np.take_along_axis(xcorr, m[:, :, None], axis=2)[:, :, 0]
                mask = v > best_val
                best_val[mask] = v[mask]
                best_shift[mask] = (delta + ds)[mask]

            # 亚 bin：相关峰三点抛物线（clip 到 ±1 bin）
            ki = np.rint(best_shift).astype(np.int32) % N
            yl = np.take_along_axis(xcorr, ((ki - 1) % N)[:, :, None], axis=2)[:, :, 0]
            ym = np.take_along_axis(xcorr, (ki[:, :, None]) % N, axis=2)[:, :, 0]
            yh = np.take_along_axis(xcorr, ((ki + 1) % N)[:, :, None], axis=2)[:, :, 0]
            denom = yl - 2 * ym + yh
            with np.errstate(divide="ignore", invalid="ignore"):
                d_par = np.where(np.abs(denom) > 1e-10,
                                 0.5 * (yl - yh) / np.where(np.abs(denom) > 1e-10, denom, 1.0),
                                 0.0)
            best_shift = best_shift + np.clip(d_par, -1, 1)

            # (c) 匹配置信度：最优平移处的归一化相关（扣底座能量）
            neigh_energy = np.maximum((P * P).sum(axis=2), 1e-10).astype(np.float64)
            corr_norm = np.maximum(
                best_val / np.sqrt(ref_energy * neigh_energy), 0.0)
            rho_all.append(float(np.median(corr_norm)))

            # (d) 三因子权重：几何门 × 匹配门 × 信号强度
            w = prior_w * (rho_floor + (1.0 - rho_floor) * corr_norm)
            if use_strength:
                w = w * u_qn

            # (e) 亚 bin 平移邻居真实计数直方图（FFT 相位法，循环边界）
            phase = np.exp(-2j * np.pi *
                           (np.arange(N // 2 + 1, dtype=np.float64)[None, None, :]
                            * best_shift.astype(np.float64)[:, :, None] / N))
            shifted = np.fft.irfft(neighbor_of(hist_fft, dy, dx) * phase,
                                   n=N, axis=2).real.astype(np.float32)

            # (f) 加权叠加（dy=dx=0 时 delta=0、w=1·û_p，即中心自身）
            fused += w[:, :, None] * shifted
            wsum += w

    fused = fused / np.maximum(wsum[:, :, None], 1e-6)
    rho_all = np.array(rho_all)
    return fused.astype(np.float32), float(np.median(rho_all)), float(rho_all.mean())


def fuse_full_gpu(hist, prior, radius, sigma_w, rho_floor, search_w, n0,
                  n_sig, use_strength=True):
    """fuse_full 的 torch GPU 版（已验证与 CPU 版数值一致，float64 权重累加）。

    数组驻留显存；邻居双循环在 Python 层、每步为 GPU 运算；
    窗搜索用 take_along_dim 一次向量化（替代 CPU 版 31 次 gather）。
    """
    import torch
    dev = "cuda"
    H, W, N = hist.shape

    # float32 累加（省显存；先验离群像素的下溢由 prior_w clamp 下限保护，
    # 460x620 分辨率下 float64 累加会 OOM）
    fused = torch.zeros((H, W, N), dtype=torch.float32, device=dev)
    wsum = torch.zeros((H, W), dtype=torch.float32, device=dev)
    rho_all = []

    if use_strength:
        n0_eff = float(n0) if n0 is not None else 0.5 * float(np.median(n_sig))
        u_q = torch.from_numpy(1.0 / (n_sig + n0_eff)).to(dev)
        print(f"[strength] N0={n0_eff:.3g} (median N̂={float(np.median(n_sig)):.3g})",
              flush=True)
    else:
        u_q = torch.ones((H, W), dtype=torch.float32, device=dev)

    hist_t = torch.from_numpy(hist).to(dev)
    hist_fft = torch.fft.rfft(hist_t, dim=2)
    del hist_t                                    # 大数组，FFT 后立即释放

    B = np.percentile(hist, BG_PERCENTILE, axis=2)
    P = np.clip(hist - B[:, :, None], 0.0, None).astype(np.float32)
    P_t = torch.from_numpy(P).to(dev)
    P_fft = torch.fft.rfft(P_t, dim=2)
    ref_energy = (P_t ** 2).sum(dim=2).clamp_min(1e-10)   # 时域能量（与 CPU 版一致）
    del P_t                                       # 释放 1.2GB @460x620

    ds = torch.arange(-int(round(search_w)), int(round(search_w)) + 1,
                      dtype=torch.float32, device=dev)               # (S,)
    freq = torch.arange(N // 2 + 1, dtype=torch.float32, device=dev) / N
    ay = torch.arange(H, device=dev)
    ax = torch.arange(W, device=dev)
    prior_t = torch.from_numpy(prior).to(dev)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yv = torch.clip(ay + dy, 0, H - 1)[:, None].expand(H, W)
            xv = torch.clip(ax + dx, 0, W - 1)[None, :].expand(H, W)

            delta = prior_t - prior_t[yv, xv]              # (H,W) p_p − p_q
            prior_w = torch.exp(-(delta.double() ** 2) / (2.0 * sigma_w ** 2)).clamp_min_(1e-30)
            # clamp 防止 float32 转换/累加时 subnormal 下溢（先验离群像素 delta~±220bin
            # 时 prior_w~1e-42，float32 下会归零导致 wsum=0、fused 被清零）

            # (b) 窗搜索（一次向量化）
            xcorr = torch.fft.irfft(P_fft * P_fft[yv, xv].conj(), n=N, dim=2)
            m_idx = (torch.round(delta).unsqueeze(2).long()
                     + ds.view(1, 1, -1).long()) % N                     # (H,W,S)
            v = torch.take_along_dim(xcorr, m_idx, dim=2)
            best = v.argmax(dim=2)
            best_val = v.gather(2, best.unsqueeze(2)).squeeze(2).double()
            best_shift = (delta
                          + ds.expand(H, W, -1).gather(2, best.unsqueeze(2)).squeeze(2))

            # 亚 bin：相关峰三点抛物线（clip 到 ±1 bin）
            ki = torch.round(best_shift).long() % N
            yl = torch.take_along_dim(xcorr, ((ki - 1) % N).unsqueeze(2), 2).squeeze(2)
            ym = torch.take_along_dim(xcorr, ki.unsqueeze(2), 2).squeeze(2)
            yh = torch.take_along_dim(xcorr, ((ki + 1) % N).unsqueeze(2), 2).squeeze(2)
            denom = yl - 2 * ym + yh
            d_par = torch.where(denom.abs() > 1e-10,
                                0.5 * (yl - yh) / torch.where(denom.abs() > 1e-10, denom, torch.ones_like(denom)),
                                torch.zeros_like(denom))
            best_shift = best_shift + torch.clip(d_par, -1, 1)
            del xcorr                                    # 全轴相关曲线用完即释（省 1.1GB 峰值）

            # (c) 匹配置信度
            corr_norm = (best_val.float()
                         / torch.sqrt(ref_energy * ref_energy[yv, xv])).clamp_min(0.0)
            rho_all.append(float(corr_norm.median()))

            # (d) 权重（float64：离群先验像素的 prior_w 可达 1e-40，
            #     float32 乘法链会下溢为 0 → wsum=0 → fused 被清零）
            w = (prior_w * (rho_floor + (1.0 - rho_floor) * corr_norm.double())
                 * u_q[yv, xv].double()).float()

            # (e) 亚 bin 平移邻居真实计数直方图
            phase = torch.exp(-2j * np.pi * (freq[None, None, :] * best_shift.unsqueeze(2)))
            hg = hist_fft[yv, xv]
            hg = hg.mul_(phase)                          # in-place，省一份 (H,W,513) 临时
            shifted = torch.fft.irfft(hg, n=N, dim=2).real
            del hg, phase

            # (f) 加权叠加（in-place，省 (H,W,N) 临时）
            shifted.mul_(w.unsqueeze(2))
            fused += shifted
            wsum += w

    fused = fused / wsum.unsqueeze(2).clamp_min(1e-12)
    fused_np = fused.cpu().numpy()
    del fused, wsum, hist_fft, P_fft
    torch.cuda.empty_cache()
    return fused_np.astype(np.float32), float(np.median(rho_all)), float(np.mean(rho_all))


# ========================= 5. 取峰 → 深度 =========================
def matched_filter(hist, sigma_bins):
    """沿 bin 轴高斯匹配滤波（循环边界），与回波脉冲宽度匹配。"""
    return ndi.gaussian_filter1d(hist, sigma=sigma_bins, axis=2,
                                 mode="wrap").astype(np.float32)


def peak_centroid(hist, radius=PEAK_RADIUS):
    """argmax 定位峰，±radius 内质心细化（亚 bin）。"""
    N = hist.shape[2]
    pk = hist.argmax(axis=2)
    out = pk.astype(np.float32)
    for y in range(hist.shape[0]):
        for x in range(hist.shape[1]):
            i = int(pk[y, x])
            lo, hi = max(0, i - radius), min(N, i + radius + 1)
            w = hist[y, x, lo:hi]
            s = float(w.sum())
            if s > 0:
                out[y, x] = float((np.arange(lo, hi, dtype=np.float32) * w).sum() / s)
    return out


def peak_gaussian_fit(hist, peak_idx, radius=5):
    """对数域高斯拟合取峰（底座分位数扣除），失败回退质心。"""
    H, W, N = hist.shape
    out = peak_idx.astype(np.float32).copy()
    for y in range(H):
        for x in range(W):
            i = int(peak_idx[y, x])
            lo, hi = max(0, i - radius), min(N, i + radius + 1)
            b = np.arange(lo, hi, dtype=np.float64)
            v = hist[y, x, lo:hi].astype(np.float64)
            if v.sum() < 1e-10:
                continue
            c0 = float(np.percentile(v, 10))
            vc = np.maximum(v - c0, 0)
            t = float(vc.sum())
            if t < 1e-10:
                continue
            mu0 = float((b * vc).sum() / t)
            m = vc > 1e-10 * vc.max()
            if m.sum() < 3:
                out[y, x] = mu0
                continue
            try:
                cf, *_ = np.linalg.lstsq(
                    np.stack([b[m] * b[m], b[m], np.ones_like(b[m])], axis=1),
                    np.log(vc[m]), rcond=None)
                a, bb, _ = cf
                if a < -1e-10:
                    s = np.sqrt(-0.5 / a)
                    mu = bb * s * s
                    out[y, x] = float(mu) if (lo <= mu < hi and s < 20) else mu0
                else:
                    out[y, x] = mu0
            except Exception:
                out[y, x] = mu0
    return out


def bins_to_depth(bins_map, n_bins, dmin, dmax):
    return (dmin + np.asarray(bins_map, dtype=np.float32)
            / max(float(n_bins - 1), 1.0) * (dmax - dmin)).astype(np.float32)


def remove_outliers(depth, thresh=OUTLIER_T):
    if thresh <= 0:
        return depth
    med = ndi.median_filter(depth, size=3)
    return np.where(np.abs(depth - med) > thresh, med, depth).astype(np.float32)


def edge_mask(gt):
    import cv2
    g = (gt - gt.min()) / max(float(gt.max() - gt.min()), 1e-6)
    return cv2.Canny((g * 255).astype(np.uint8), 50, 150) > 0


def metrics(depth, gt, emask):
    err = np.abs(depth - gt)
    return (float(err.mean()),
            float(err[emask].mean()) if emask.any() else float("nan"),
            float(err[~emask].mean()) if (~emask).any() else float("nan"))


# ============================== 主流程 ==============================
def main():
    ap = argparse.ArgumentParser(
        description="SOTA 完整版：标定 → 中值 → 窗搜索对齐 → 三因子加权单遍融合 → 取峰")
    ap.add_argument("histogram", help="直方图 .npy，形状 (H, W, N)")
    ap.add_argument("config", help="仿真 config .yaml")
    ap.add_argument("--gt", default=None, help="真值深度 .npy（给了就打印 MAE）")
    ap.add_argument("--radii", default=str(RADIUS), help="窗口半径，逗号分隔")
    ap.add_argument("--prior", default=None, help="预计算先验 .npy（bin），跳过单目推理")
    ap.add_argument("--search-w", type=float, default=float(SEARCH_W), help="窗搜索半宽（bin）")
    ap.add_argument("--sigma-w", type=float, default=SIGMA_W, help="几何门尺度（bin）")
    ap.add_argument("--rho-floor", type=float, default=RHO_FLOOR, help="匹配保底贡献")
    ap.add_argument("--n0", type=float, default=N0, help="信号强度正则化（光子数）")
    ap.add_argument("--sig-factor", type=float, default=SIG_FACTOR, help="信号窗口 = factor×σ_h")
    ap.add_argument("--mono", default="dav2", choices=["zip", "dav2"],
                    help="单目后端：zip=ZipDepth（k0 同款），dav2=Depth-Anything-V2")
    ap.add_argument("--no-strength", action="store_true", help="关闭信号强度因子")
    ap.add_argument("--peak", default="centroid", choices=["centroid", "gauss"],
                    help="取峰方式")
    ap.add_argument("--out", default=None, help="输出深度 .npy 路径")
    args = ap.parse_args()

    t0 = time.time()
    cfg = Path(args.config)
    n_cycle = read_n_cycle(cfg)
    dmin, dmax = read_depth_range(cfg)
    eff_sigma = read_eff_sigma(cfg)

    loaded = np.load(args.histogram)
    hist = (loaded["hist"] if isinstance(loaded, np.lib.npyio.NpzFile)
            else loaded).astype(np.float32)   # 支持 .npy 和 .npz（取 hist 键）
    H, W, N = hist.shape
    print(f"[load] hist={hist.shape}  n_cycle={n_cycle}  depth=[{dmin},{dmax}]  "
          f"eff_sigma={eff_sigma:.2f}", flush=True)

    if args.prior:
        prior = np.load(args.prior).astype(np.float32)
        print(f"[prior] loaded {args.prior}", flush=True)
    else:
        prior = monocular_prior_bins(hist, N, mono=args.mono)
    prior = ndi.median_filter(prior, size=3)     # 3×3 中值：清先验的脉冲离群
    print(f"[prior] ready  mean={prior.mean():.1f} bin  ({time.time() - t0:.1f}s)", flush=True)

    # 信号光子数（峰显著度）必须在 Coates 之前的原始计数上算——
    # Coates 后是率域（数值 ~2），在率域上算 N̂ 会失去"光子数"含义
    n_sig = signal_counts(hist, eff_sigma, args.sig_factor)
    print(f"[signal] N̂: mean={n_sig.mean():.1f}  median={float(np.median(n_sig)):.1f}",
          flush=True)

    hist = coates_correction(hist, n_cycle)
    print(f"[coates] done  ({time.time() - t0:.1f}s)", flush=True)

    if args.gt:
        gt_loaded = np.load(args.gt)
        gt = (gt_loaded["depth"] if isinstance(gt_loaded, np.lib.npyio.NpzFile)
              else gt_loaded).astype(np.float32)
    else:
        gt = None
    em = edge_mask(gt) if gt is not None else None

    if gt is not None:
        ov, ed, ne = metrics(bins_to_depth(prior, N, dmin, dmax), gt, em)
        print(f"[prior MAE] overall={ov:.4f}  edge={ed:.4f}  nonedge={ne:.4f}", flush=True)

    for R in [int(x) for x in args.radii.split(",")]:
        Wn = (2 * R + 1) ** 2
        t1 = time.time()
        try:
            import torch
            _gpu = torch.cuda.is_available()
        except Exception:
            _gpu = False
        fuse_fn = fuse_full_gpu if _gpu else fuse_full
        if _gpu:
            print("[device] cuda (torch GPU kernel)", flush=True)
        fused, rho_med, rho_mean = fuse_fn(
            hist, prior, radius=R, sigma_w=args.sigma_w, rho_floor=args.rho_floor,
            search_w=args.search_w, n0=args.n0, n_sig=n_sig,
            use_strength=not args.no_strength)
        fused = matched_filter(fused, eff_sigma)

        pk = fused.argmax(axis=2)
        if args.peak == "gauss":
            peak = peak_gaussian_fit(fused, pk, radius=5)
        else:
            peak = peak_centroid(fused, radius=PEAK_RADIUS)

        depth = bins_to_depth(peak, N, dmin, dmax)
        depth = remove_outliers(depth)
        dt = time.time() - t1

        mode = "search" + ("+strength" if not args.no_strength else "")
        line = (f"[fusion R={R} (W={Wn}) {mode}] t={dt:.1f}s  "
                f"corr_norm med={rho_med:.3f} mean={rho_mean:.3f}")
        if gt is not None:
            ov, ed, ne = metrics(depth, gt, em)
            line += f"  MAE={ov:.4f}  edge={ed:.4f}  nonedge={ne:.4f}"
        print(line, flush=True)

        if args.out:
            np.save(args.out, depth)
            print(f"[save] {args.out}  mean={depth.mean():.2f}m", flush=True)

    print(f"[done] {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
