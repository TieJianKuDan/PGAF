#!/root/miniconda3/bin/python
"""消融阶梯实验（单数据集）：L0–L6 信息递增，每级只多一种信息。

L0 单像素直方图估计      （Coates→匹配滤波→取峰，无融合）
L1 不对齐 + 等权平均      （无先验、无对齐、w=1）
L2 不对齐 + 信号强度权重  （无先验、无对齐、w=1/(N̂_q+N0)）
L3 无先验 + 全轴数据对齐  （全轴互相关 argmax，w=信号强度）
L4 先验整数对齐 + 几何门  （k=round(Δ)，w=prior_w）
L5 L4 + 三因子权重        （k=round(Δ)，w=几何门×匹配门×信号强度）
L6 完整 SOTA              （窗搜索 ±W 重定对齐 + 三因子）= fuse_full_gpu

统一后处理：匹配滤波 → argmax → 质心 → 0.5m 离群清除。
指标：MAE overall/edge/nonedge + 离群率（|err|>1m 占比）。

用法:
    python ablation_ladder.py <hist.npy> <config.yaml> --gt <gt.npy> [--mono dav2]
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pure_global_t0 as pg
import sota_full_method as sf


# ---------------------------------------------------------------- 融合核（参数化变体）
def fuse_variant_gpu(hist, prior, n_sig, mode, radius=6, sigma_w=16.0,
                     rho_floor=0.3, search_w=5.0, n0=50.0):
    """mode:
         none     L1  不对齐，w=1
         signal   L2  不对齐，w=1/(N̂_q+N0)
         global   L3  全轴互相关 argmax 对齐，w=信号强度
         k0_gate  L4  k=round(Δ)，w=prior_w
         k0_full  L5  k=round(Δ)，w=三因子
    """
    import torch
    dev = "cuda"
    H, W, N = hist.shape

    # float32 累加（省显存；下溢由 prior_w clamp 保护，见下）
    fused = torch.zeros((H, W, N), dtype=torch.float32, device=dev)
    wsum = torch.zeros((H, W), dtype=torch.float32, device=dev)

    hist_t = torch.from_numpy(hist).to(dev)
    hist_fft = torch.fft.rfft(hist_t, dim=2)
    del hist_t

    B = np.percentile(hist, sf.BG_PERCENTILE, axis=2)
    P = np.clip(hist - B[:, :, None], 0.0, None).astype(np.float32)
    P_t = torch.from_numpy(P).to(dev)
    P_fft = torch.fft.rfft(P_t, dim=2)
    ref_energy = (P_t ** 2).sum(dim=2).clamp_min(1e-10)
    del P_t

    ds = torch.arange(-int(round(search_w)), int(round(search_w)) + 1,
                      dtype=torch.float32, device=dev)
    freq = torch.arange(N // 2 + 1, dtype=torch.float32, device=dev) / N
    ay = torch.arange(H, device=dev)
    ax = torch.arange(W, device=dev)
    prior_t = torch.from_numpy(prior).to(dev)
    u_q = torch.from_numpy(1.0 / (n_sig + n0)).to(dev)          # 信号强度因子

    align = mode in ("global", "k0_gate", "k0_full")
    has_prior_w = mode in ("k0_gate", "k0_full")
    has_signal = mode in ("signal", "global", "k0_full")
    has_match = mode == "k0_full"
    search = mode == "global"

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yv = torch.clip(ay + dy, 0, H - 1)[:, None].expand(H, W)
            xv = torch.clip(ax + dx, 0, W - 1)[None, :].expand(H, W)

            if has_prior_w or align:
                delta = prior_t - prior_t[yv, xv]

            # ---- 对齐量 ----
            if mode in ("none", "signal"):
                best_shift = torch.zeros((H, W), dtype=torch.float32, device=dev)
            elif mode == "global":                      # 全轴互相关 argmax
                xcorr = torch.fft.irfft(P_fft * P_fft[yv, xv].conj(), n=N, dim=2)
                ki = xcorr.argmax(dim=2).long()         # 全轴峰
                yl = torch.take_along_dim(xcorr, ((ki - 1) % N).unsqueeze(2), 2).squeeze(2)
                ym = torch.take_along_dim(xcorr, ki.unsqueeze(2), 2).squeeze(2)
                yh = torch.take_along_dim(xcorr, ((ki + 1) % N).unsqueeze(2), 2).squeeze(2)
                den = yl - 2 * ym + yh
                dp = torch.where(den.abs() > 1e-10,
                                 0.5 * (yl - yh) / torch.where(den.abs() > 1e-10, den, torch.ones_like(den)),
                                 torch.zeros_like(den))
                best_shift = ((ki % N).float() + torch.clip(dp, -1, 1)) % N
                del xcorr                                   # 全轴相关曲线用完即释（1.1GB）
            elif mode in ("k0_gate", "k0_full"):        # 纯先验整数移位
                best_shift = torch.round(delta).float()
            else:
                raise ValueError(mode)

            # ---- 权重 ----
            w = torch.ones((H, W), dtype=torch.float64, device=dev)
            if has_match or has_prior_w:
                prior_w = torch.exp(-(delta.double() ** 2) / (2.0 * sigma_w ** 2)).clamp_min_(1e-30)
            if has_match:                               # 匹配门（窗内最优平移处 corr）
                if mode != "global":
                    xcorr = torch.fft.irfft(P_fft * P_fft[yv, xv].conj(), n=N, dim=2)
                m_idx = (torch.round(delta).unsqueeze(2).long()
                         + ds.view(1, 1, -1).long()) % N
                v = torch.take_along_dim(xcorr, m_idx, dim=2)
                best = v.argmax(dim=2)
                bv = v.gather(2, best.unsqueeze(2)).squeeze(2).double()
                corr = (bv.float() / torch.sqrt(ref_energy * ref_energy[yv, xv])).clamp_min(0.0)
                del xcorr                                   # 窗内搜索曲线用完即释
                w = w * (rho_floor + (1.0 - rho_floor) * corr)
            if has_prior_w:
                w = w * prior_w
            if has_signal:
                w = w * u_q[yv, xv].double()

            # ---- 平移邻居真实计数直方图 ----
            phase = torch.exp(-2j * np.pi * (freq[None, None, :] * best_shift.unsqueeze(2)))
            hg = hist_fft[yv, xv]
            hg = hg.mul_(phase)                          # in-place，省一份 (H,W,513) 临时
            shifted = torch.fft.irfft(hg, n=N, dim=2).real
            del hg, phase

            shifted.mul_(w.float().unsqueeze(2))        # in-place，省 (H,W,N) 临时
            fused += shifted
            del shifted
            wsum += w.float()

    fused = fused / wsum.unsqueeze(2).clamp_min(1e-12)
    out = fused.cpu().numpy()
    del fused, wsum, hist_fft, P_fft
    torch.cuda.empty_cache()
    return out.astype(np.float32)


def peak_to_depth(fused, eff, N, dmin, dmax):
    """统一后处理：匹配滤波 → argmax → 质心 → 米 → 0.5m 离群清除。"""
    sm = sf.matched_filter(fused, eff)
    pk = sf.peak_centroid(sm, radius=sf.PEAK_RADIUS)
    d = sf.bins_to_depth(np.clip(pk, 0, N - 1), N, dmin, dmax)
    return sf.remove_outliers(d)


def main():
    ap = argparse.ArgumentParser(description="消融阶梯 L0–L6")
    ap.add_argument("histogram")
    ap.add_argument("config")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--mono", default="dav2", choices=["zip", "dav2"])
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    cfg = Path(args.config)
    n_cycle = pg.read_n_cycle(cfg)
    dmin, dmax = pg.read_depth_range(cfg)
    eff = pg.get_eff_sigma(cfg)
    hist_raw = np.load(args.histogram).astype(np.float32)
    H, W, N = hist_raw.shape
    gt = np.load(args.gt).astype(np.float32)
    em = pg.edge_mask(gt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 预处理（全部级别共享）
    n_sig = sf.signal_counts(hist_raw, eff, sf.SIG_FACTOR)      # Coates 前原始计数
    hist = pg.coates_correction(hist_raw, n_cycle)

    rows = []

    def evaluate(name, depth, t):
        ov, ed, ne = pg.metrics(depth, gt, em)
        out_rate = float((np.abs(depth - gt) > 1.0).mean())
        rows.append((name, t, ov, ed, ne, out_rate))
        np.save(out_dir / f"ablation_{name}.npy", depth)
        print(f"[{name:<10s}] t={t:6.1f}s  MAE={ov:.4f} (edge={ed:.4f} nonedge={ne:.4f})  "
              f"outlier(>1m)={out_rate*100:.1f}%", flush=True)

    # ---- L0 单像素直方图估计 ----
    t0 = time.time()
    sm = sf.matched_filter(hist, eff)
    pk = sf.peak_centroid(sm, radius=sf.PEAK_RADIUS)
    d0 = sf.remove_outliers(sf.bins_to_depth(np.clip(pk, 0, N - 1), N, dmin, dmax))
    evaluate("L0_single", d0, time.time() - t0)

    # ---- 先验（L4 以上需要）----
    t0 = time.time()
    prior = sf.monocular_prior_bins(hist_raw, N, mono=args.mono)
    prior = ndi.median_filter(prior, size=3)
    print(f"[prior] {args.mono}  MAE={pg.metrics(sf.bins_to_depth(prior, N, dmin, dmax), gt, em)[0]:.4f}  "
          f"({time.time()-t0:.1f}s)", flush=True)

    # ---- L1–L5 参数化融合核 ----
    variants = [
        ("L1_equal",   dict(mode="none")),
        ("L2_signal",  dict(mode="signal")),
        ("L3_global",  dict(mode="global")),
        ("L4_k0_gate", dict(mode="k0_gate")),
        ("L5_k0_full", dict(mode="k0_full")),
    ]
    for name, kw in variants:
        t0 = time.time()
        fused = fuse_variant_gpu(hist, prior, n_sig, **kw)
        evaluate(name, peak_to_depth(fused, eff, N, dmin, dmax), time.time() - t0)
        del fused

    # ---- L6 完整 SOTA（窗搜索 + 三因子）----
    t0 = time.time()
    fused, _, _ = sf.fuse_full_gpu(hist, prior, radius=6, sigma_w=16.0,
                                   rho_floor=0.3, search_w=5.0, n0=50,
                                   n_sig=n_sig, use_strength=True)
    evaluate("L6_full", peak_to_depth(fused, eff, N, dmin, dmax), time.time() - t0)

    # ---- 汇总表 ----
    print(f"\n=== 消融阶梯汇总（{H}×{W}） ===")
    print(f"{'level':<12s}{'time(s)':>8s}{'MAE':>9s}{'edge':>9s}{'nonedge':>9s}{'outlier>1m':>11s}")
    for name, t, ov, ed, ne, orate in rows:
        print(f"{name:<12s}{t:8.1f}{ov:9.4f}{ed:9.4f}{ne:9.4f}{orate*100:10.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
