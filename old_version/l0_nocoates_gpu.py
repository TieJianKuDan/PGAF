# -*- coding: utf-8 -*-
"""L0 无 Coates 变体（GPU cupy）：raw 直方图 → MF → 质心 → depth，跳过 Coates 校正。
与消融 L0 唯一差异 = 不做 Coates 校正，其余步骤严格一致。
用法: python l0_nocoates_gpu.py <res> <lux>
输出: /root/lidar/workbuddy/results/l0_nocoates/<res>/<lux>/l0_nocoates_<res>_<lux>.csv
"""
import os
import sys
import csv
import time

import numpy as np
import yaml

SPAD_OUT = '/root/autodl-tmp/output'
OUTBASE = '/root/lidar/workbuddy/results/l0_nocoates'
THR = (0.002, 0.005, 0.01)

sys.path.insert(0, '/root/lidar/workbuddy')
import sota_full_method as sf

import cupy as cp
from cupyx.scipy.ndimage import gaussian_filter1d as gf1d_gpu

SPEC = {
    '46x62': dict(hist_npz='histogram_46x62_nyu.npz',
                  gt='depth_46x62_nyu.npy', cfg='config_46x62_nyu.yaml'),
    '230x310': dict(hist_npz='histogram_uint8.npz',
                    gt='depth_230x310_nyu.npy', cfg='config_230x310_nyu.yaml'),
}
RADIUS = 2  # sf.PEAK_RADIUS


def frame_params(D, spec):
    with open(os.path.join(D, spec['cfg']), encoding='utf-8') as f:
        sim = yaml.safe_load(f)
    dmin, dmax = [float(v) for v in sim['RX']['sensor']['depth_range']]
    n_cycle = max(int(round(sim['TX']['laser']['rep_rate'] / sim['RX']['sensor']['fps'])), 1)
    return dmin, dmax, n_cycle


def gpu_l0_nocoates(hist_gpu, eff, dmin, dmax):
    """raw 直方图 (H,W,1024) cp.float32 → depth (H,W) np.float32。与 L0 同流程、无 Coates。"""
    N = hist_gpu.shape[2]
    sm = gf1d_gpu(hist_gpu, sigma=eff, axis=2, mode='wrap')
    pk = sm.argmax(axis=2)                                   # (H,W)
    off = cp.arange(-RADIUS, RADIUS + 1, dtype=cp.int32)
    idx = cp.clip(pk[:, :, None] + off[None, None, :], 0, N - 1)   # (H,W,5)
    w = cp.take_along_axis(sm, idx, axis=2)
    s = w.sum(axis=2)
    cen = (idx.astype(cp.float32) * w).sum(axis=2) / cp.maximum(s, cp.float32(1e-9))
    cen = cp.where(s > 0, cen, pk.astype(cp.float32))
    depth = (dmin + cen / max(float(N - 1), 1.0) * (dmax - dmin)).astype(cp.float32)
    depth_np = cp.asnumpy(depth)
    return sf.remove_outliers(depth_np)


def main():
    res, lux = sys.argv[1], sys.argv[2]
    spec = SPEC[res]
    frames = np.load('/root/lidar/spad_lidar_sim/scene_first_frames.npy').tolist()

    grp = os.path.join(OUTBASE, res, lux)
    os.makedirs(grp, exist_ok=True)
    path = os.path.join(grp, 'l0_nocoates_%s_%s.csv' % (res, lux))
    done = set()
    if os.path.exists(path):
        rd = csv.reader(open(path))
        next(rd, None)
        done = {int(r[0]) for r in rd if r}
    my = [f for f in frames if f not in done]
    print('[l0-nocoates %s %s] %d frames to run' % (res, lux, len(my)), flush=True)

    new = not os.path.exists(path)
    fh = open(path, 'a', newline='')
    wr = csv.writer(fh)
    if new:
        wr.writerow(['frame', 'mae', 'inlier_0.2pct', 'inlier_0.5pct', 'inlier_1pct'])
    t0 = time.time()
    n = 0
    for f in my:
        try:
            D = os.path.join(SPAD_OUT, lux, 'f%04d' % f)
            z = np.load(os.path.join(D, spec['hist_npz']))
            hist = (z['hist'] if 'hist' in z else z[z.files[0]]).astype(np.float32)
            gt = np.load(os.path.join(D, spec['gt'])).astype(np.float32)
            cfgp = os.path.join(D, spec['cfg'])
            eff = sf.read_eff_sigma(cfgp)
            dmin, dmax, _ = frame_params(D, spec)

            hist_gpu = cp.asarray(hist)
            depth = gpu_l0_nocoates(hist_gpu, eff, dmin, dmax)
            del hist_gpu
            cp.get_default_memory_pool().free_all_blocks()

            m = gt > 0
            err = np.abs(depth - gt)
            rel = err[m] / gt[m]
            wr.writerow([f, '%.5f' % float(err[m].mean()),
                         '%.3f' % float(100 * (rel < THR[0]).mean()),
                         '%.3f' % float(100 * (rel < THR[1]).mean()),
                         '%.3f' % float(100 * (rel < THR[2]).mean())])
            fh.flush()
            n += 1
            if n % 50 == 0 or n == len(my):
                print('%s/%s: %d/%d  %.2fs/frame' %
                      (res, lux, n, len(my), (time.time() - t0) / n), flush=True)
        except Exception as e:
            print('FAIL %s %s frame %d: %r' % (res, lux, f, e), flush=True)
    fh.close()
    print('FINISHED %s %s: %d frames, %.1f min' %
          (res, lux, n, (time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
