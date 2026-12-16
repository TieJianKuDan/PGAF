"""Shared neighborhood fusion for all ablation levels."""
import numpy as np
import torch

from .alignment import alignment, correlation


def resolve_device(device="auto"):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@torch.inference_mode()
def fuse(hist, prior, n_sig, spec, config):
    """Fuse corrected histograms using the alignment and weight choices in spec."""
    device = resolve_device(config.device)
    h, w, n = hist.shape
    data = torch.as_tensor(np.ascontiguousarray(hist), dtype=torch.float32, device=device)
    strength = torch.as_tensor(n_sig, dtype=torch.float32, device=device)
    if spec.align != "none":
        spectrum = torch.fft.rfft(data, dim=-1)
    else:
        spectrum = None
    need_corr = spec.align in ("global", "search") or spec.match
    if need_corr:
        baseline = np.percentile(hist, config.background_percentile, axis=2)
        signal = torch.as_tensor(np.maximum(hist - baseline[..., None], 0).astype(np.float32),
                                 device=device)
        signal_fft = torch.fft.rfft(signal, dim=-1)
        energy = signal.square().sum(dim=-1).clamp_min(1e-10)
        del signal
    else:
        signal_fft = energy = None
    if spec.align in ("prior", "search"):
        if prior is None:
            raise ValueError("This alignment requires a prior")
        prior_t = torch.as_tensor(prior, dtype=torch.float32, device=device)
    else:
        prior_t = None
    freq = torch.arange(n // 2 + 1, device=device, dtype=torch.float32) / n
    ys, xs = torch.arange(h, device=device), torch.arange(w, device=device)
    fused = torch.zeros_like(data)
    weights = torch.zeros((h, w), device=device)
    rho_medians = []
    for dy in range(-config.radius, config.radius + 1):
        for dx in range(-config.radius, config.radius + 1):
            y = (ys + dy).clamp(0, h - 1)[:, None].expand(h, w)
            x = (xs + dx).clamp(0, w - 1)[None, :].expand(h, w)
            weight = torch.ones_like(weights, dtype=torch.float64)
            delta = prior_t - prior_t[y, x] if prior_t is not None else None
            if spec.geometry:
                weight *= torch.exp(-delta.double().square() / (2 * config.sigma_w ** 2)).clamp_min(1e-30)
            if spec.strength and config.use_strength:
                weight /= (strength[y, x] + config.n0).double()
            if need_corr:
                corr = correlation(signal_fft, signal_fft[y, x], n)
                shift, score = alignment(corr, spec.align, delta, config.search_w)
                rho = (score / torch.sqrt(energy * energy[y, x])).clamp_min(0)
                rho_medians.append(rho.median())
                if spec.match:
                    weight *= config.rho_floor + (1 - config.rho_floor) * rho.double()
                del corr
            elif spec.align == "prior":
                shift = delta.round()
            if spec.align == "none":
                shifted = data[y, x]
            else:
                phase = torch.exp(-2j * np.pi * freq * shift.unsqueeze(-1))
                shifted = torch.fft.irfft(spectrum[y, x] * phase, n=n, dim=-1)
            weight = weight.float()
            fused.add_(shifted * weight[..., None])
            weights.add_(weight)
    result = (fused / weights.clamp_min(1e-12)[..., None]).cpu().numpy()
    rho_median = float(torch.stack(rho_medians).median().item()) if rho_medians else float("nan")
    return result, rho_median
