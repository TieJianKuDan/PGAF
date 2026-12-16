"""Circular FFT correlation and sub-bin shifts used by the historical method."""
import torch


def correlation(target_fft, neighbor_fft, n):
    return torch.fft.irfft(target_fft * neighbor_fft.conj(), n=n, dim=-1)


def parabolic_offset(corr, index):
    n = corr.shape[-1]
    def at(i):
        return torch.gather(corr, -1, (i % n).unsqueeze(-1)).squeeze(-1)
    left, middle, right = at(index - 1), at(index), at(index + 1)
    denominator = left - 2 * middle + right
    safe = torch.where(denominator.abs() > 1e-10, denominator, torch.ones_like(denominator))
    return torch.where(denominator.abs() > 1e-10, 0.5 * (left - right) / safe,
                       torch.zeros_like(denominator)).clamp(-1, 1)


def alignment(corr, mode, delta=None, search_w=5):
    """Return shift and correlation score. Prior mode scores the search window."""
    n = corr.shape[-1]
    if mode == "global":
        index = corr.argmax(dim=-1)
        score = torch.gather(corr, -1, index.unsqueeze(-1)).squeeze(-1)
        shift = index.to(corr.dtype) + parabolic_offset(corr, index)
    elif mode in ("prior", "search"):
        offsets = torch.arange(-search_w, search_w + 1, device=corr.device)
        indices = (delta.round().long().unsqueeze(-1) + offsets) % n
        values = torch.gather(corr, -1, indices)
        best = values.argmax(dim=-1)
        score = torch.gather(values, -1, best.unsqueeze(-1)).squeeze(-1)
        if mode == "search":
            shift = delta + offsets[best]
            shift = shift + parabolic_offset(corr, shift.round().long())
        else:
            # L5 scores the window maximum but shifts by the rounded prior.
            shift = delta.round()
    else:
        raise ValueError(f"Unknown alignment mode: {mode}")
    return shift, score
