"""CPU composition-map transforms. Return SALAD's pre-inversion masks and metadata."""

from itertools import combinations
import cv2
import numpy as np
import torch

METHODS = ("scaling", "translation", "rotation", "swapping")
KERNEL = np.ones((3, 3), np.uint8)


def parts(labels, cfg):
    h, w = labels.shape
    for cls in np.unique(labels):
        if cls == 0 or cls in cfg.exclude_classes:
            continue
        n, ids, stats, centers = cv2.connectedComponentsWithStats(
            (labels == cls).astype("uint8")
        )
        for i in range(1, n):
            x, y, width, height, area = stats[i]
            if not cfg.min_area <= area <= cfg.max_fraction * labels.size:
                continue
            if min(x, y, w - x - width, h - y - height) <= 0:
                continue
            region = (ids == i).astype("uint8")
            ring = cv2.dilate(region, KERNEL) > region
            around = np.unique(labels[ring])
            # Only fill holes with unambiguous support (background or product).
            if len(around) == 1:
                yield int(cls), region, centers[i], int(around[0])


def scaling(group, rng, cfg):
    factor = float(rng.choice(cfg.scales))
    return [cv2.getRotationMatrix2D(tuple(group[0][2]), 0, factor)], dict(scale=factor)


def shift(delta):
    return np.column_stack((np.eye(2), delta))


def translation(group, rng, cfg):
    angle = rng.uniform(0, 2 * np.pi)
    delta = np.rint(
        rng.choice(cfg.distances) * np.array([np.cos(angle), np.sin(angle)])
    )
    return [shift(delta)], dict(offset=delta.tolist())


def rotation(group, rng, cfg):
    angle = float(rng.choice(cfg.angles))
    return [cv2.getRotationMatrix2D(tuple(group[0][2]), angle, 1)], dict(angle=angle)


def swapping(group, rng, cfg):
    delta = np.rint(group[1][2] - group[0][2])
    return [shift(delta), shift(-delta)], dict(offset=delta.tolist())


def choose(cfg, rng):
    if cfg.anomaly_mode == "baseline":
        return None
    if not cfg.new_only and rng.random() >= cfg.new_probability:
        return None
    return str(rng.choice(METHODS)) if cfg.anomaly_mode == "all" else cfg.anomaly_mode


TRANSFORMS = dict(
    scaling=scaling, translation=translation, rotation=rotation, swapping=swapping
)


def warp(region, matrix):
    h, w = region.shape
    y, x = np.nonzero(region)
    xy = matrix @ np.array([x, y, np.ones_like(x)])
    margin = np.abs(matrix[:, :2]).sum(axis=1)[:, None] / 2
    if (xy - margin < 0).any() or (xy + margin >= [[w - 1], [h - 1]]).any():
        return None
    moved = cv2.warpAffine(region, matrix, (w, h), flags=cv2.INTER_NEAREST)
    expected = region.sum() * abs(np.linalg.det(matrix[:, :2]))
    if not 0.85 * expected <= moved.sum() <= 1.15 * expected:
        return None
    if cv2.connectedComponents(moved)[0] != 2:
        return None
    return moved.astype(bool)


def synthesize(seg, method, rng, cfg):
    labels = seg.argmax(0).cpu().numpy().astype("uint8")
    candidates = list(parts(labels, cfg))
    pairs = method == "swapping"
    groups = (
        [g for g in combinations(candidates, 2) if g[0][0] != g[1][0]]
        if pairs
        else [(part,) for part in candidates]
    )
    rng.shuffle(groups)
    info = dict(method=method, success=False, classes=[])
    for attempt in range(cfg.attempts if groups else 0):
        group = groups[attempt % len(groups)]
        matrices, params = TRANSFORMS[method](group, rng, cfg)
        info.update(classes=[p[0] for p in group], **params)
        result = labels.copy()
        for _, region, _, support in group:
            result[region > 0] = support
        for (cls, region, _, support), matrix in zip(group, matrices):
            moved = warp(region, matrix)
            if moved is None:
                break
            halo = cv2.dilate(moved.astype("uint8"), KERNEL).astype(bool)
            if np.any(result[halo] != support):
                break
            result[moved] = cls
        else:
            changed = result != labels
            if changed.sum() < max(1, cfg.min_change * sum(p[1].sum() for p in group)):
                continue
            out = torch.zeros_like(seg)
            out.scatter_(0, torch.as_tensor(result, device=seg.device).long()[None], 1)
            mask = torch.as_tensor(changed, device=seg.device, dtype=torch.float32)
            return mask, mask.clone(), out, dict(info, success=True)
    zero = seg.new_zeros(labels.shape, dtype=torch.float32)
    return zero, zero.clone(), seg.clone(), info
