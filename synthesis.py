"""CPU composition-map transforms. Return SALAD's pre-inversion masks and metadata."""

from collections import Counter
from itertools import combinations
from scipy.ndimage import distance_transform_edt
import cv2
import numpy as np
import torch

METHODS = ("scaling", "translation", "rotation", "swapping")
KERNEL = np.ones((3, 3), np.uint8)


def backing(labels, cfg):
    """Pixels eligible to fill gaps. Never use other small components as fill."""
    if getattr(cfg, "support_mode", "strict") == "strict":
        return None
    safe = labels == 0
    for cls in np.unique(labels):
        if cls == 0:
            continue
        _, ids, stats, _ = cv2.connectedComponentsWithStats(
            (labels == cls).astype("uint8")
        )
        large = stats[:, cv2.CC_STAT_AREA] > cfg.max_fraction * labels.size
        large[0] = False
        safe |= large[ids]
    return safe


def parts(labels, cfg, safe=None, excluded=None):
    if excluded is None:
        excluded = Counter()
    if safe is None:
        safe = backing(labels, cfg)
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
                excluded["small" if area < cfg.min_area else "large"] += 1
                continue
            if min(x, y, w - x - width, h - y - height) <= 0:
                excluded["edge"] += 1
                continue
            region = (ids == i).astype("uint8")
            ring = cv2.dilate(region, KERNEL) > region
            if safe is None:
                around = np.unique(labels[ring])
                if len(around) != 1:
                    excluded["mixed"] += 1
                    continue
                support = int(around[0])
            else:
                neighbors = labels[ring & safe]
                if not neighbors.size:
                    excluded["no_backing"] += 1
                    continue
                support = int(np.bincount(neighbors).argmax())
            yield int(cls), region, centers[i], support


def fill_gap(labels, result, region, support, safe):
    source = region.astype(bool)
    if safe is None:
        result[source] = support
        return
    ring = (cv2.dilate(region, KERNEL) > region) & safe
    if np.all(labels[ring] == support):
        result[source] = support
        return
    # Assign the nearest safe ring pixel's class, never interpolate class IDs.
    x, y, w, h = cv2.boundingRect(region)
    box = np.s_[y - 1 : y + h + 1, x - 1 : x + w + 1]
    nearest = distance_transform_edt(
        ~ring[box], return_distances=False, return_indices=True
    )
    local = source[box]
    result[box][local] = labels[box][tuple(nearest[:, local])]


def count_components(labels, cls):
    return cv2.connectedComponents((labels == cls).astype("uint8"))[0] - 1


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


def warp(region, matrix, rejected):
    h, w = region.shape
    y, x = np.nonzero(region)
    xy = matrix @ np.array([x, y, np.ones_like(x)])
    margin = np.abs(matrix[:, :2]).sum(axis=1)[:, None] / 2
    if (xy - margin < 0).any() or (xy + margin >= [[w - 1], [h - 1]]).any():
        rejected["outside"] += 1
        return None
    moved = cv2.warpAffine(region, matrix, (w, h), flags=cv2.INTER_NEAREST)
    expected = region.sum() * abs(np.linalg.det(matrix[:, :2]))
    if not 0.85 * expected <= moved.sum() <= 1.15 * expected:
        rejected["area"] += 1
        return None
    if cv2.connectedComponents(moved)[0] != 2:
        rejected["fragmented"] += 1
        return None
    return moved.astype(bool)


def synthesize(seg, method, rng, cfg):
    labels = seg.argmax(0).cpu().numpy().astype("uint8")
    excluded, rejected = Counter(), Counter()
    safe = backing(labels, cfg)
    candidates = list(parts(labels, cfg, safe, excluded))
    pairs = method == "swapping"
    groups = (
        [g for g in combinations(candidates, 2) if g[0][0] != g[1][0]]
        if pairs
        else [(part,) for part in candidates]
    )
    failure = "no_part" if not candidates else "one_class"
    if safe is not None and pairs and groups:
        groups = [g for g in groups if g[0][3] == g[1][3]]
        failure = "different_support"
    rng.shuffle(groups)
    info = dict(
        method=method,
        success=False,
        classes=[],
        candidates=len(candidates),
        excluded=excluded,
        rejected=rejected,
    )
    # Each pair has one deterministic centroid shift.
    limit = (
        min(cfg.attempts, len(groups)) if pairs and safe is not None else cfg.attempts
    )
    for attempt in range(limit if groups else 0):
        group = groups[attempt % len(groups)]
        matrices, params = TRANSFORMS[method](group, rng, cfg)
        info.update(
            classes=[p[0] for p in group],
            supports=[p[3] for p in group],
            centers=[p[2].tolist() for p in group],
            **params,
        )
        result = labels.copy()
        placed = []
        for _, region, _, support in group:
            fill_gap(labels, result, region, support, safe)
        for (cls, region, _, support), matrix in zip(group, matrices):
            moved = warp(region, matrix, rejected)
            if moved is None:
                break
            halo = cv2.dilate(moved.astype("uint8"), KERNEL).astype(bool)
            if safe is None:
                if np.any(result[halo] != support):
                    rejected["support_or_contact"] += 1
                    break
            else:
                # Only cover original backing or pixels vacated by this group.
                allowed = safe & (labels == support)
                for _, original, _, _ in group:
                    allowed |= original.astype(bool)
                if not allowed[moved].all():
                    rejected["collision_or_support"] += 1
                    break
                if np.any(result[halo] == cls):
                    rejected["merge"] += 1
                    break
                if any(np.any(moved & other) for other in placed):
                    rejected["overlap"] += 1
                    break
                placed.append(moved)
            result[moved] = cls
        else:
            changed = result != labels
            if changed.sum() < max(1, cfg.min_change * sum(p[1].sum() for p in group)):
                rejected["small_change"] += 1
                continue
            if safe is not None:
                affected = set(labels[changed]) | set(result[changed])
                if any(
                    count_components(labels, c) != count_components(result, c)
                    for c in affected
                    if c != 0
                ):
                    rejected["component_count"] += 1
                    continue
            out = torch.zeros_like(seg)
            out.scatter_(0, torch.as_tensor(result, device=seg.device).long()[None], 1)
            mask = torch.as_tensor(changed, device=seg.device, dtype=torch.float32)
            return mask, mask.clone(), out, dict(info, success=True)
    info["failure"] = "rejected_after_selection" if groups else failure
    zero = seg.new_zeros(labels.shape, dtype=torch.float32)
    return zero, zero.clone(), seg.clone(), info
