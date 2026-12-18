"""Generate six-frame true-target scenes and plot ten saved scenes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

SIDE = 100_000.0
SCENES = 2_000
TRACKS = 25
TIME = np.arange(6) * 5.0
SPEED_EDGES = np.linspace(100.0, 1100.0, 6)
SIGMA_R = 20.0
SIGMA_THETA = 0.1
COLORS = ['#2676b9', '#15916f', '#c07416', '#a34c9b', '#d54c49']


def relative_tracks(speed, acceleration, yaw_deg, heading, order=8):
    """Integrate (v0+a*t) [cos(heading+w*t), sin(heading+w*t)]."""
    nodes, weights = leggauss(order)
    t = TIME[None, :, None] * (nodes[None, None, :] + 1) / 2
    direction = heading[:, None, None] + np.deg2rad(yaw_deg)[:, None, None] * t
    v = speed[:, None, None] + acceleration[:, None, None] * t
    weighted = v * weights * TIME[None, :, None] / 2
    return np.stack(((weighted * np.cos(direction)).sum(-1),
                     (weighted * np.sin(direction)).sum(-1)), axis=-1)


def generate(seed):
    motion_rng, position_rng, noise_rng = map(np.random.default_rng,
                                             np.random.SeedSequence(seed).spawn(3))
    shape = (SCENES, TRACKS)
    bins = np.argsort(motion_rng.random(shape), axis=1) // 5
    speed = motion_rng.uniform(SPEED_EDGES[bins], SPEED_EDGES[bins + 1])
    acc = motion_rng.uniform(-0.5, 4.5, shape)
    yaw = motion_rng.uniform(-2.0, 2.0, shape)
    heading = motion_rng.uniform(-np.pi, np.pi, shape)
    rel = relative_tracks(*(a.ravel() for a in (speed, acc, yaw, heading)))
    rel = rel.reshape(*shape, len(TIME), 2)
    low, high = -rel.min(axis=2), SIDE - rel.max(axis=2)
    if np.any(high < low):
        raise ValueError('A track does not fit in the square')
    truth = rel + position_rng.uniform(low, high)[:, :, None, :]
    r = np.hypot(truth[..., 0], truth[..., 1])
    theta = np.arctan2(truth[..., 1], truth[..., 0])
    noise_r = noise_rng.normal(0, SIGMA_R, r.shape)
    noise_theta = noise_rng.normal(0, SIGMA_THETA, theta.shape)
    measured_r = r + noise_r
    if np.any(measured_r <= 0):
        raise ValueError('Nonpositive noisy range; refusing to save invalid polar data')
    measured_theta = theta + np.deg2rad(noise_theta)
    xy = measured_r[..., None] * np.stack((np.cos(measured_theta), np.sin(measured_theta)), -1)
    return dict(truth_xy_m=truth, measured_xy_m=xy, time_s=TIME,
                speed_bin=bins, initial_speed_mps=speed, acceleration_mps2=acc,
                yaw_rate_degps=yaw, initial_heading_rad=heading,
                range_noise_m=noise_r, angle_noise_deg=noise_theta)


def verify(data):
    truth, xy = data['truth_xy_m'], data['measured_xy_m']
    expected_shape = (SCENES, TRACKS, len(TIME), 2)
    if truth.shape != expected_shape or xy.shape != expected_shape:
        raise ValueError('Unexpected track array shape')
    np.testing.assert_allclose(data['time_s'], TIME, rtol=0, atol=0)
    if not all(np.isfinite(data[key]).all() for key in data):
        raise ValueError('Nonfinite data')
    if np.any((truth < 0) | (truth > SIDE)):
        raise ValueError('Truth point outside the square')
    bins = data['speed_bin']
    for i in range(5):
        if not np.all((bins == i).sum(axis=1) == 5):
            raise ValueError(f'Incorrect per-scene quota for bin {i}')
    speed, acc, yaw, heading = (data[k] for k in ('initial_speed_mps',
        'acceleration_mps2', 'yaw_rate_degps', 'initial_heading_rad'))
    if not (np.all((SPEED_EDGES[bins] <= speed) & (speed <= SPEED_EDGES[bins+1]))
            and np.all((-0.5 <= acc) & (acc <= 4.5)) and np.all(np.abs(yaw) <= 2)):
        raise ValueError('Kinematic parameter outside bounds')
    rebuilt = relative_tracks(*(a.ravel() for a in (speed, acc, yaw, heading)), order=16)
    rebuilt = rebuilt.reshape(expected_shape) + truth[:, :, :1, :]
    np.testing.assert_allclose(truth, rebuilt, atol=1e-8, rtol=0)
    true_r = np.hypot(truth[..., 0], truth[..., 1])
    observed_r = np.hypot(xy[..., 0], xy[..., 1])
    delta = np.arctan2(xy[..., 1], xy[..., 0]) - np.arctan2(truth[..., 1], truth[..., 0])
    wrapped = np.arctan2(np.sin(delta), np.cos(delta))
    dr, da = observed_r - true_r, np.rad2deg(wrapped)
    np.testing.assert_allclose(dr, data['range_noise_m'], atol=1e-8, rtol=0)
    np.testing.assert_allclose(da, data['angle_noise_deg'], atol=1e-10, rtol=0)
    if abs(dr.mean()) > 0.25 or abs(da.mean()) > 0.00125 or not np.allclose(
            [dr.std(), da.std()], [SIGMA_R, SIGMA_THETA], rtol=0.02, atol=0):
        raise ValueError('Observed noise statistics deviate from the configured values')
    return dict(scene_count=SCENES, tracks_per_scene=TRACKS, total_tracks=SCENES * TRACKS,
                tracks_per_speed_bin=[int((bins == i).sum()) for i in range(5)],
                truth_outside_count=0, measured_outside_count=int(np.any((xy < 0) | (xy > SIDE), axis=-1).sum()),
                range_noise_mean_m=float(dr.mean()), range_noise_std_m=float(dr.std()),
                angle_noise_mean_deg=float(da.mean()), angle_noise_std_deg=float(da.std()),
                max_truth_reconstruction_error_m=float(np.max(np.abs(truth-rebuilt))))


def plot_scenes(data, output, ids):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    def draw(ax, s, detail=False):
        points = data['measured_xy_m'][s] / 1000
        for path, b in zip(points, data['speed_bin'][s]):
            color = COLORS[b]
            ax.plot(*path.T, '.-', color=color, lw=1.25, ms=3.5, alpha=.9)
            ax.plot(*path[0], 'o', color=color, mfc='white', ms=4.2, mew=1.05)
        ax.plot(0, 0, '*', color='#202b3c', ms=10, zorder=4)
        ax.set(xlim=(-2, 102), ylim=(-2, 102), aspect='equal', title=f'Scene {s+1:04d} | 25 tracks')
        ax.set_xticks(range(0, 101, 25))
        ax.set_yticks(range(0, 101, 25))
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.22)
        if detail:
            ax.set(xlabel='X (km)', ylabel='Y (km)')

    legend = [Line2D([], [], color=c, lw=2, label=f'{lo:g}–{hi:g} m/s')
              for c, lo, hi in zip(COLORS, SPEED_EDGES[:-1], SPEED_EDGES[1:])]
    legend += [Line2D([], [], ls='', marker='o', mfc='white', color='#202b3c', label='First scan'),
               Line2D([], [], ls='', marker='*', color='#202b3c', label='Radar')]
    fig, axes = plt.subplots(2, 5, figsize=(17, 8))
    fig.subplots_adjust(left=.055, right=.986, bottom=.15, top=.875, wspace=.28, hspace=.26)
    fig.suptitle('True-target scenes | 100 × 100 km square', fontsize=20, y=.97, fontweight='bold')
    fig.text(.5, .917, 'Noisy XY measurements · 6 scans / 5 s interval · 25 targets per scene', ha='center', color='#435266')
    fig.supxlabel('X (km)', y=.082)
    fig.supylabel('Y (km)', x=.014)
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .018), ncol=7,
               frameon=False, title='Initial speed / markers')
    for ax, s in zip(axes.flat, ids):
        draw(ax, s)
    fig.savefig(output / 'ten_scenes.png', dpi=180)
    fig.savefig(output / 'ten_scenes.pdf')
    plt.close(fig)
    for s in ids:
        fig, ax = plt.subplots(figsize=(6, 6), layout='constrained')
        draw(ax, s, True)
        fig.savefig(output / f'scene_{s+1:04d}.png', dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=20261121)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'output')
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error('output must be a new or empty folder')
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = args.out / 'true_tracks.npz'
    np.savez_compressed(dataset, **generate(args.seed))
    indices = np.linspace(0, SCENES, 10, endpoint=False, dtype=int).tolist()
    with np.load(dataset, allow_pickle=False) as loaded:
        data = dict(loaded)
    stats = verify(data)
    figures = args.out / 'figures'
    figures.mkdir()
    plot_scenes(data, figures, indices)
    stats.update(seed=args.seed, square_side_m=SIDE, radar_xy_m=[0, 0], time_s=TIME.tolist(),
                 speed_bin_edges_mps=SPEED_EDGES.tolist(), acceleration_bounds_mps2=[-.5, 4.5],
                 yaw_rate_bounds_degps=[-2, 2], speed_bins_apply_to='initial speed',
                 range_noise_input_std_m=SIGMA_R, angle_noise_input_std_deg=SIGMA_THETA,
                 plotted_scene_ids=[i + 1 for i in indices],
                 sha256=hashlib.sha256(dataset.read_bytes()).hexdigest())
    (args.out / 'manifest.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
