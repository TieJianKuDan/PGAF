# ablation_ladder 批量版（accuracy preset: search_w=6）：lux50000 全部 464 帧
# 输出到 results_sw6/，不覆盖 results/ 下的默认配置结果
# 每行: frame, level, mae, inlier_0.2pct, inlier_0.5pct, inlier_1pct
# 用法: python run_ablation_batch.py <worker_id> <n_workers>
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import csv, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, '/root/lidar/workbuddy')
import ablation_ladder as AL
import sota_full_method as sf
import pure_global_t0 as pg

ROOT = '/root/lidar/spad_lidar_sim/output/lux50000'
OUT_CSV = '/root/lidar/workbuddy/results_sw6/ablation_lux50000_w{wid}_{level}.csv'
LEVELS = ['prior', 'L0_single', 'L1_equal', 'L2_signal',
          'L3_global', 'L4_k0_gate', 'L5_k0_full', 'L6_full']
THR = (0.002, 0.005, 0.01)          # 0.2% / 0.5% / 1% 相对误差阈值

# ---- DAv2 模型缓存（原版每帧重建，批量跑太慢）----
_DA = {'model': None}
def cached_monocular_rel(hist, mono):
    import torch
    assert mono == 'dav2'
    if _DA['model'] is None:
        sys.path.insert(0, sf.DA_DIR)
        from depth_anything_v2.dpt import DepthAnythingV2
        m = DepthAnythingV2(encoder='vits', features=64,
                            out_channels=[48, 96, 192, 384])
        m.load_state_dict(torch.load(sf.DA_CKPT, map_location='cpu'))
        _DA['model'] = m.to('cuda').eval()
        print('[worker] DAv2 model cached', flush=True)
    _, bgr = sf.reflectance_to_bgr(hist)
    with torch.no_grad():
        return _DA['model'].infer_image(bgr, input_size=sf.DA_INPUT).astype(np.float32)
sf.monocular_rel = cached_monocular_rel

def metrics(d, gt):
    m = gt > 0
    err = np.abs(d - gt)
    rel = err[m] / gt[m]
    return (float(err[m].mean()),
            float(100 * (rel < THR[0]).mean()),
            float(100 * (rel < THR[1]).mean()),
            float(100 * (rel < THR[2]).mean()))

def frame_rows(f):
    from pathlib import Path as _P
    D = os.path.join(ROOT, 'f%04d' % f)
    hist_raw = np.load(os.path.join(D, 'histogram_46x62_nyu.npy')).astype(np.float32)
    gt = np.load(os.path.join(D, 'depth_46x62_nyu.npy')).astype(np.float32)
    cfg = _P(os.path.join(D, 'config_46x62_nyu.yaml'))
    n_cycle = pg.read_n_cycle(cfg)
    dmin, dmax = pg.read_depth_range(cfg)
    eff = pg.get_eff_sigma(cfg)
    N = hist_raw.shape[2]
    out = {}

    n_sig = sf.signal_counts(hist_raw, eff, sf.SIG_FACTOR)
    hist = pg.coates_correction(hist_raw, n_cycle)

    # L0 单像素
    sm = sf.matched_filter(hist, eff)
    pk = sf.peak_centroid(sm, radius=sf.PEAK_RADIUS)
    out['L0_single'] = sf.remove_outliers(
        sf.bins_to_depth(np.clip(pk, 0, N - 1), N, dmin, dmax))

    # 先验（缓存模型）
    prior = sf.monocular_prior_bins(hist_raw, N, mono='dav2')
    prior = ndi.median_filter(prior, size=3)
    out['prior'] = sf.bins_to_depth(prior, N, dmin, dmax)

    # L1-L5
    for name, kw in [('L1_equal', dict(mode='none')),
                     ('L2_signal', dict(mode='signal')),
                     ('L3_global', dict(mode='global')),
                     ('L4_k0_gate', dict(mode='k0_gate')),
                     ('L5_k0_full', dict(mode='k0_full'))]:
        fused = AL.fuse_variant_gpu(hist, prior, n_sig, **kw)
        out[name] = AL.peak_to_depth(fused, eff, N, dmin, dmax)
        del fused

    # L6 完整
    fused, _, _ = sf.fuse_full_gpu(hist, prior, radius=6, sigma_w=16.0,
                                   rho_floor=0.3, search_w=6.0, n0=50,
                                   n_sig=n_sig, use_strength=True)
    out['L6_full'] = AL.peak_to_depth(fused, eff, N, dmin, dmax)
    del fused
    return out

def main():
    wid = int(sys.argv[1]); nw = int(sys.argv[2])
    frames = np.load('/root/lidar/spad_lidar_sim/scene_first_frames.npy').tolist()
    my = frames[wid::nw]
    # 每级一个 CSV；断点续跑 = 跳过已记录的帧
    paths = {lv: OUT_CSV.format(wid=wid, level=lv) for lv in LEVELS}
    Path(paths['L0_single']).parent.mkdir(parents=True, exist_ok=True)
    done = None
    for lv in LEVELS:
        s = set()
        if os.path.exists(paths[lv]):
            with open(paths[lv]) as fh:
                rd = csv.reader(fh)
                if next(rd, None) is None:
                    os.remove(paths[lv])
                else:
                    s = {int(r[0]) for r in rd if r}
        done = s if done is None else (done & s)
    my = [f for f in my if f not in (done or set())]
    print('w%d: %d frames to run (%d already done)' % (wid, len(my), len(done or set())), flush=True)
    fhs, wrs = {}, {}
    for lv in LEVELS:
        new = not os.path.exists(paths[lv])
        fh = open(paths[lv], 'a', newline='')
        wr = csv.writer(fh)
        if new:
            wr.writerow(['frame', 'mae', 'inlier_0.2pct', 'inlier_0.5pct', 'inlier_1pct'])
        fhs[lv], wrs[lv] = fh, wr
    t0 = time.time(); n = 0
    for f in my:
        try:
            gt = np.load(os.path.join(ROOT, 'f%04d' % f, 'depth_46x62_nyu.npy'))
            res = frame_rows(f)
            for lv in LEVELS:
                mae, i02, i05, i1 = metrics(res[lv], gt)
                wrs[lv].writerow([f, '%.5f' % mae, '%.3f' % i02, '%.3f' % i05, '%.3f' % i1])
            for fh in fhs.values():
                fh.flush()
            n += 1
            if n % 10 == 0:
                print('w%d: %d/%d  %.1fs/frame' % (wid, n, len(my), (time.time()-t0)/n), flush=True)
        except Exception as e:
            print('w%d FAIL frame %d: %r' % (wid, f, e), flush=True)
    for fh in fhs.values():
        fh.close()
    print('w%d FINISHED: %d frames, %.1f min' % (wid, n, (time.time()-t0)/60), flush=True)

if __name__ == '__main__':
    main()
