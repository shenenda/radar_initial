"""Configurable near-track replacements for sweetspot experiments."""
import numpy as np
from .scenes import CFG, ROLES, rng, scene_frames

NEAR_SEED = 20261215


def near_point(xy, gen, q_min=4.0, q_max=6.0):
    r0 = np.hypot(*xy)
    theta0 = np.arctan2(xy[1], xy[0])
    q_lo2, q_hi2 = float(q_min) ** 2, float(q_max) ** 2
    for _ in range(1024):
        direction = gen.uniform(0, 2 * np.pi)
        q = np.sqrt(gen.uniform(q_lo2, q_hi2))
        r = r0 + q * np.cos(direction) * CFG.range_noise_std
        theta = theta0 + q * np.sin(direction) * np.deg2rad(CFG.angle_noise_std_deg)
        p = (r * np.array([np.cos(theta), np.sin(theta)])).astype(np.float32)
        if r > 0 and np.all((0 <= p) & (p <= CFG.region_size)):
            return p
    raise RuntimeError('Could not place near-track measurement inside the square')


def replace_scene(role, index, base, lam, count, *, q_min=4.0, q_max=6.0, active_frames=(0, 1, 2, 3, 4, 5)):
    """Modify only existing clutter slots; keep the six target frames and all point IDs."""
    frames, labels = scene_frames(role, index, base, lam)
    active = set(int(f) for f in active_frames)
    if count == 0 or not active:
        return dict(base), frames, labels
    children = np.random.SeedSequence([NEAR_SEED, ROLES.index(role), index]).spawn(3)
    anchors_rng, slots_rng, xy_rng = map(np.random.default_rng, children)
    anchors = anchors_rng.choice(CFG.num_targets, (6, 4), replace=False)
    used = np.full((6, count), -1, dtype=np.int16)
    result = []
    for f, (xy, ids) in enumerate(zip(frames, labels)):
        available = rng(role, index, 10 + f).poisson(50)
        if available < max(3, count):
            raise ValueError('Shared lambda=50 block has too few clutter points')
        packed = slots_rng.choice(available, min(4, available), replace=False) + CFG.num_targets
        p = rng(role, index, 20 + f).permutation(len(xy))
        inverse = np.argsort(p)
        edited = xy.copy()
        for j, (slot, anchor) in enumerate(zip(packed, anchors[f])):
            point = near_point(base['truth'][anchor, f], xy_rng, q_min=q_min, q_max=q_max)
            if f in active and j < count:
                k = int(inverse[slot])
                assert ids[k] == -1
                edited[k], used[f, j] = point, k
        assert np.array_equal(edited[ids >= 0], xy[ids >= 0])
        result.append(edited)
    return dict(base, near_indices=used, near_anchors=anchors[:, :count]), tuple(result), labels
