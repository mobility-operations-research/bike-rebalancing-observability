#!/usr/bin/env python3
"""Generate representative truck-route figures.

Per-regime figures use a compact 2x3 layout. The sixth cell contains the
legend, panel titles and metric boxes are separated, and truck routes use a
stable black/orange mapping independent of raw truck identifiers.
"""
from __future__ import annotations

import argparse, json, math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

POLICIES = [
    'baseline_mip',
    's1_exploration_two_stage',
    's2_rolling_mip',
    's3_role_specialised',
    'simheuristic_service_guarded',
]
POLICY_LABELS = {
    'baseline_mip': 'Baseline MIP',
    's1_exploration_two_stage': 'S1',
    's2_rolling_mip': 'S2',
    's3_role_specialised': 'S3',
    'simheuristic_service_guarded': 'Risk-aware\nSimheuristic',
}
REGIMES = ['perfect', 'partial', 'prior_only']
REGIME_LABELS = {'perfect': 'Perfect', 'partial': 'Partial', 'prior_only': 'Prior-only'}
TRUCK_COLORS = ('#000000', '#D55E00')
TRUCK_MARKERS = ('o', 's')


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--replication', type=int, default=None)
    p.add_argument('--dpi', type=int, default=600)
    return p.parse_args()


def representative_replication(df: pd.DataFrame) -> Tuple[int, pd.DataFrame]:
    metrics = ['total_service_loss', 'final_broken_backlog', 'active_operational_minutes']
    cell_mean = df.groupby(['policy', 'information_regime'])[metrics].transform('mean')
    cell_sd = df.groupby(['policy', 'information_regime'])[metrics].transform('std').replace(0.0, np.nan)
    z = ((df[metrics] - cell_mean) / cell_sd).fillna(0.0)
    row_score = (z ** 2).sum(axis=1)
    scores = (pd.DataFrame({'replication': df['replication'].astype(int), 'score': row_score})
                .groupby('replication', as_index=False)['score'].sum()
                .sort_values(['score', 'replication'], kind='stable')
                .reset_index(drop=True))
    return int(scores.iloc[0]['replication']), scores


def load_geometry(results: Path):
    station_files = sorted((results / 'instances').glob('*/stations.csv'))
    if len(station_files) != 1:
        raise FileNotFoundError('Expected exactly one instances/*/stations.csv')
    stations_path = station_files[0]
    stations = pd.read_csv(stations_path)
    metadata = json.loads(stations_path.with_name('metadata.json').read_text(encoding='utf-8'))
    depot = (float(metadata['depot_x']), float(metadata['depot_y']))
    return stations, depot


def load_route(results: Path, replication: int, regime: str, policy: str) -> Dict[int, List[int]]:
    path = results / 'runs' / f'rep_{replication:02d}' / regime / policy / 'routes.csv'
    routes_df = pd.read_csv(path)
    routes = {}
    for truck, grp in routes_df.groupby('truck', sort=True):
        routes[int(truck)] = grp.sort_values('sequence')['node'].astype(int).tolist()
    return routes


def node_xy(node: int, xy: Dict[int, Tuple[float, float]], depot: Tuple[float, float]):
    return depot if int(node) == 0 else xy[int(node)]


def truck_style_map(routes: Dict[int, List[int]]) -> Dict[int, Tuple[str, str, int]]:
    """Map raw truck IDs to stable visual labels/styles.

    The route files may encode the two trucks as 0/1 or 1/2.  Mapping the
    sorted raw IDs to visual positions prevents the second encoding from
    falling back to Matplotlib's default black while the legend still shows
    black/orange entries.
    """
    truck_ids = sorted(int(truck_id) for truck_id in routes)
    if len(truck_ids) > len(TRUCK_COLORS):
        raise ValueError(
            f'Expected at most {len(TRUCK_COLORS)} trucks, found {len(truck_ids)}: {truck_ids}'
        )
    return {
        truck_id: (TRUCK_COLORS[idx], TRUCK_MARKERS[idx], idx)
        for idx, truck_id in enumerate(truck_ids)
    }


def add_summary_box(ax: plt.Axes, summary: pd.Series, fontsize: float):
    txt = (f"Service loss = {int(summary.total_service_loss)}\n"
           f"Broken backlog = {int(summary.final_broken_backlog)}\n"
           f"Effort = {float(summary.active_operational_minutes):.1f} min")
    ax.text(0.985, 1.01, txt, transform=ax.transAxes, ha='right', va='bottom', clip_on=False,
            fontsize=fontsize,
            bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='0.45', alpha=0.96), zorder=30)


def draw_route_panel(ax: plt.Axes, stations: pd.DataFrame, depot: Tuple[float, float], routes: Dict[int, List[int]],
                     summary: pd.Series, title: str, *, show_sequence: bool, show_axis_labels: bool,
                     summary_fontsize: float):
    xy = {int(r.station): (float(r.x_km), float(r.y_km)) for r in stations.itertuples(index=False)}

    ax.scatter(stations['x_km'], stations['y_km'], s=102 if show_sequence else 72,
               facecolor='white', edgecolor='black', linewidth=1.2, zorder=5)
    for r in stations.itertuples(index=False):
        ax.text(float(r.x_km), float(r.y_km), str(int(r.station)), ha='center', va='center',
                fontsize=11.4 if show_sequence else 10.2, fontweight='bold', zorder=6)

    ax.scatter([depot[0]], [depot[1]], marker='*', s=290 if show_sequence else 210,
               facecolor='#009E73', edgecolor='black', linewidth=1.1, zorder=8)
    ax.text(depot[0], depot[1] - 0.82, 'Depot', ha='center', va='top',
            fontsize=11.8 if show_sequence else 10.4, fontweight='bold', zorder=8)

    styles = truck_style_map(routes)
    for truck_id, nodes in sorted(routes.items()):
        if len(nodes) < 2:
            continue
        color, _, visual_idx = styles[int(truck_id)]
        rad = 0.055 if visual_idx == 0 else -0.055
        for a, b in zip(nodes[:-1], nodes[1:]):
            x1, y1 = node_xy(int(a), xy, depot)
            x2, y2 = node_xy(int(b), xy, depot)
            if math.isclose(x1, x2) and math.isclose(y1, y2):
                continue
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                         mutation_scale=15 if show_sequence else 12.5,
                                         linewidth=2.45 if show_sequence else 1.85,
                                         color=color, alpha=0.9,
                                         connectionstyle=f'arc3,rad={rad}',
                                         shrinkA=7.5, shrinkB=7.5, zorder=3))
        if show_sequence:
            offset_x = -0.40 if visual_idx == 0 else 0.40
            offset_y = 0.40 if visual_idx == 0 else -0.40
            for seq, node in enumerate(nodes[1:], start=1):
                if int(node) == 0:
                    continue
                x, y = node_xy(int(node), xy, depot)
                ax.text(x + offset_x, y + offset_y, f'{seq}', color=color, fontsize=10.5,
                        fontweight='bold', ha='center', va='center', zorder=9,
                        bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor=color,
                                  linewidth=0.8, alpha=0.92))

    ax.set_title(title, loc='left', fontsize=16.8 if show_sequence else 15.8, fontweight='bold', pad=22)
    add_summary_box(ax, summary, summary_fontsize)

    xmin = min(float(stations.x_km.min()), depot[0]) - 1.2
    xmax = max(float(stations.x_km.max()), depot[0]) + 1.2
    ymin = min(float(stations.y_km.min()), depot[1]) - 1.2
    ymax = max(float(stations.y_km.max()), depot[1]) + 1.2
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linewidth=0.55, alpha=0.25)
    ax.tick_params(labelsize=12.9 if show_sequence else 12.7)
    if show_axis_labels:
        ax.set_xlabel('x-coordinate (km)', fontsize=15.8 if show_sequence else 15.4)
        ax.set_ylabel('y-coordinate (km)', fontsize=15.8 if show_sequence else 15.4)
    else:
        ax.set_xlabel('')
        ax.set_ylabel('')


def legend_handles():
    return [
        Line2D([0], [0], color=TRUCK_COLORS[0], lw=2.8,
               marker=TRUCK_MARKERS[0], markerfacecolor=TRUCK_COLORS[0],
               markeredgecolor=TRUCK_COLORS[0], label='Truck 1'),
        Line2D([0], [0], color=TRUCK_COLORS[1], lw=2.8,
               marker=TRUCK_MARKERS[1], markerfacecolor=TRUCK_COLORS[1],
               markeredgecolor=TRUCK_COLORS[1], label='Truck 2'),
        Line2D([0], [0], linestyle='None', marker='*', color='none',
               markerfacecolor='#009E73', markeredgecolor='black',
               markersize=14, label='Depot'),
    ]


def save_all_formats(fig: plt.Figure, base: Path, dpi: int):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix('.svg'), bbox_inches='tight')
    fig.savefig(base.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(base.with_suffix('.png'), dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def main() -> int:
    args = parse_args()
    results = args.results.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results / 'all_results.csv')
    reps = sorted(df['replication'].astype(int).unique())
    if args.replication is None:
        replication, scores = representative_replication(df)
    else:
        replication = int(args.replication)
        if replication not in reps:
            raise ValueError('Requested replication not found')
        _, scores = representative_replication(df)

    stations, depot = load_geometry(results)
    scores.to_csv(output / 'representative_replication_scores.csv', index=False)
    (output / 'representative_replication.txt').write_text(
        f'Selected replication: {replication}\n'
        'Selection rule: minimum sum of squared cell-standardized deviations over service loss, broken backlog, and active operational minutes.\n',
        encoding='utf-8')
    selected = df[df['replication'].astype(int) == replication].copy()

    # Large 3x5 overview.
    fig, axes = plt.subplots(3, 5, figsize=(32.0, 19.3), constrained_layout=False)
    for i, regime in enumerate(REGIMES):
        for j, policy in enumerate(POLICIES):
            row = selected[(selected.information_regime == regime) & (selected.policy == policy)].iloc[0]
            routes = load_route(results, replication, regime, policy)
            draw_route_panel(axes[i, j], stations, depot, routes, row,
                             POLICY_LABELS[policy] if i == 0 else '',
                             show_sequence=False, show_axis_labels=False, summary_fontsize=9.1)
            if j == 0:
                axes[i, j].text(-0.22, 0.50, REGIME_LABELS[regime], transform=axes[i, j].transAxes,
                                rotation=90, ha='center', va='center', fontsize=20.5, fontweight='bold')
    fig.suptitle(f'Representative truck routes across information regimes and policies (replication {replication})',
                 fontsize=23.5, fontweight='bold', y=0.992)
    fig.legend(handles=legend_handles(), loc='lower center', ncol=3, frameon=False, fontsize=16.5,
               bbox_to_anchor=(0.5, 0.012))
    fig.subplots_adjust(left=0.055, right=0.992, top=0.93, bottom=0.075, wspace=0.07, hspace=0.39)
    save_all_formats(fig, output / f'routes_all_regimes_rep{replication:02d}', args.dpi)

    # Per-regime compact 2x3 with legend in the 6th cell.
    for regime in REGIMES:
        fig, axes = plt.subplots(2, 3, figsize=(18.2, 11.0), constrained_layout=False)
        panel_axes = [axes[0,0], axes[0,1], axes[0,2], axes[1,0], axes[1,1]]
        for ax, policy in zip(panel_axes, POLICIES):
            row = selected[(selected.information_regime == regime) & (selected.policy == policy)].iloc[0]
            routes = load_route(results, replication, regime, policy)
            draw_route_panel(ax, stations, depot, routes, row,
                             POLICY_LABELS[policy], show_sequence=False,
                             show_axis_labels=True, summary_fontsize=10.9)
        leg_ax = axes[1,2]
        leg_ax.axis('off')
        leg_ax.legend(handles=legend_handles(), loc='center', frameon=False, fontsize=16)

        fig.suptitle(f'{REGIME_LABELS[regime]} information: representative truck routes (replication {replication})',
                     fontsize=22.3, fontweight='bold', y=0.985)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.08, wspace=0.12, hspace=0.36)
        save_all_formats(fig, output / f'routes_{regime}_rep{replication:02d}', args.dpi)

    # 15 individual detailed panels.
    individual_dir = output / 'individual_panels'
    for regime in REGIMES:
        for policy in POLICIES:
            row = selected[(selected.information_regime == regime) & (selected.policy == policy)].iloc[0]
            routes = load_route(results, replication, regime, policy)
            fig, ax = plt.subplots(figsize=(10.2, 9.0))
            draw_route_panel(ax, stations, depot, routes, row,
                             f"{POLICY_LABELS[policy].replace(chr(10), ' ')} — {REGIME_LABELS[regime]} information",
                             show_sequence=True, show_axis_labels=True, summary_fontsize=11.4)
            fig.legend(handles=legend_handles(), loc='lower center', ncol=3, frameon=False, fontsize=12.8,
                       bbox_to_anchor=(0.5, 0.012))
            fig.subplots_adjust(left=0.10, right=0.985, top=0.86, bottom=0.13)
            save_all_formats(fig, individual_dir / f'route_{regime}_{policy}_rep{replication:02d}', args.dpi)

    print(json.dumps({
        'status': 'completed',
        'representative_replication': replication,
        'output': str(output),
        'composite_figures': 4,
        'individual_panels': 15,
        'formats': ['SVG', 'PDF', f'PNG {args.dpi} dpi'],
        'per_regime_layout': '2x3 compact layout with legend in cell (2,3)',
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
