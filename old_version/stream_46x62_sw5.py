# 46x62 消融重跑：prior + L6(search_w=5)，直方图从 npz 归档回读
# 用法: python stream_46x62_sw5.py <lux>   （单卡）
# 输出: results/ablation/46x62_sw5/<lux>/L6_sw5.csv （schema 与其它档一致）
# L0-L5 与 sw 无关，沿用旧消融数据。
import os
import sys
import csv
import time

import numpy as np
from scipy import ndimage as ndi

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, '/root/lidar/workbuddy')
import sota_full_method as sf
import pure_global_t0 as pg

SPAD_OUT = '/root/autodl-tmp/output'
RESBASE = '/root/lidar/workbuddy/results/ablation/46x62_sw5'
SW = 5.0
THR = (0.002, 0.005, 0.01)

_DA = {'model': None}


def cached_monocular_rel(hist, mono):
    import torch
    if _DA['model'] is None:
        sys.path.insert(0, sf.DA_DIR)
        from depth_anything_v2.dpt import DepthAnythingV2
        m = DepthAnythingV2(encoder='vits', features=64,
                            out_channels=[48, 96, 192, 384])
        m.load_state_dict(torch.load(sf.DA_CKPT, map_location='cpu'))
        _DA['model'] = m.to('cuda').eval()
        print('[w] DAv2 cached', flush=True)
    _, bgr = sf.reflectance_to_bgr(hist)
    with torch.no_grad():
        return _DA['model'].infer_image(bgr, input_size=sf.DA_INPUT).astype(np.float32)


sf.monocular_rel = cached_monocular_rel


def get_hist(D):
    p = os.path.join(D, 'histogram_46x62_nyu.npz')
    if os.path.exists(p):
        z = np.load(p)
        return (z['hist'] if 'hist' in z else z[z.files[0]]).astype(np.float32)
    p2 = os.path.join(D, 'histogram_46x62_nyu.npy')
    return np.load(p2).astype(np.float32) if os.path.exists(p2) else None


def l6_sw5(D, hist_raw):
    gt = np.load(os.path.join(D, 'depth_46x62_nyu.npy')).astype(np.float32)
    cfgp = os.path.join(D, 'config_46x62_nyu.yaml')
    n_cycle = sf.read_n_cycle(cfgp)
    dmin, dmax = sf.read_depth_range(cfgp)
    eff = sf.read_eff_sigma(cfgp)
    N = hist_raw.shape[2]

    n_sig = sf.signal_counts(hist_raw, eff, sf.SIG_FACTOR)
    hist_c = pg.coates_correction(hist_raw, n_cycle)
    prior = sf.monocular_prior_bins(hist_raw, N, mono='dav2')
    prior = ndi.median_filter(prior, size=3)

    fused, _, _ = sf.fuse_full_gpu(hist_c, prior, radius=6, sigma_w=16.0,
                                   rho_floor=0.3, search_w=SW, n0=50,
                                   n_sig=n_sig, use_strength=True)
    d = sf.remove_outliers(sf.bins_to_depth(
        np.clip(sf.peak_centroid(sf.matched_filter(fused, eff),
                radius=sf.PEAK_RADIUS), 0, N - 1), N, dmin, dmax))
    del fused
    import torch
    torch.cuda.empty_cache()

    m = gt > 0
    err = np.abs(d - gt)
    rel = err[m] / gt[m]
    return (float(err[m].mean()),
            float(100 * (rel < THR[0]).mean()),
            float(100 * (rel < THR[1]).mean()),
            float(100 * (rel < THR[2]).mean()))


def main():
    lux = sys.argv[1]
    ROOT = os.path.join(SPAD_OUT, lux)
    RES = os.path.join(RESBASE, lux)
    os.makedirs(RES, exist_ok=True)

    frames = np.load('/root/lidar/spad_lidar_sim/scene_first_frames.npy').tolist()
    path = os.path.join(RES, 'L6_sw5.csv')
    done = set()
    if os.path.exists(path):
        rd = csv.reader(open(path))
        next(rd, None)
        done = {int(r[0]) for r in rd if r}
    my = [f for f in frames if f not in done]
    print('[46x62 sw5 %s] %d frames to run (%d done)' %
          (lux, len(my), len(done)), flush=True)

    new = not os.path.exists(path)
    fh = open(path, 'a', newline='')
    wr = csv.writer(fh)
    if new:
        wr.writerow(['frame', 'mae', 'inlier_0.2pct', 'inlier_0.5pct',
                     'inlier_1pct'])
    t0 = time.time()
    n = 0
    for f in my:
        try:
            D = os.path.join(ROOT, 'f%04d' % f)
            hist_raw = get_hist(D)
            if hist_raw is None:
                print('SKIP f%04d: no hist' % f, flush=True)
                continue
            res = l6_sw5(D, hist_raw)
            wr.writerow([f] + ['%.5f' % v for v in res])
            fh.flush()
            n += 1
            print('%s f%04d done  MAE=%.4f  (%.2f s/frame)' %
                  (lux, f, res[0], (time.time() - t0) / max(n, 1)), flush=True)
            if n % 20 == 0:
                print('%s: %d/%d' % (lux, n, len(my)), flush=True)
        except Exception as e:
            print('FAIL %s frame %d: %r' % (lux, f, e), flush=True)
    fh.close()
    print('FINISHED %s: %d frames, %.1f h' %
          (lux, n, (time.time() - t0) / 3600), flush=True)


if __name__ == '__main__':
    main()
