"""Derived solver metrics. All ratios use medians of matching benchmark cases."""

import csv
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Optional

import pytest


SUMMARY = pytest.StashKey[str]()


def group_by_batch(groups, group_by):
    """Split custom groups as needed and order default solver groups numerically."""
    tables = []
    for label, cases in groups:
        by_size = defaultdict(list)
        for case in cases:
            size = (case['params'] or {}).get('batch_size')
            by_size[size].append(case)
        for size in sorted(by_size, key=lambda b: b or 0):
            name = label if len(by_size) == 1 or size is None else f'{label} / batch {size}'
            tables.append((name, by_size[size]))

    if group_by != 'group':
        return tables

    def sort_key(table):
        label, cases = table
        params = cases[0]['params'] or {}
        return params.get('scenario') or label or '', params.get('batch_size', 0)

    return sorted(tables, key=sort_key)


@dataclass(frozen=True)
class Measurement:
    scenario: str
    solver: str
    backend: str
    device: str
    layers: int
    wavelengths: int
    angles: int
    batch_size: int
    median_seconds: float
    minimum_seconds: float
    maximum_seconds: float
    stacks_per_second: float
    optical_points_per_second: float
    samples_seconds: tuple
    peak_cuda_bytes: Optional[int] = None
    baseline: Optional[str] = None
    saved_speedup: Optional[float] = None
    index_mode: str = 'repeated'


def summary_rows(results):
    times = {(m.scenario, m.backend, m.device, m.batch_size): m.median_seconds
             for m in results}
    for m in sorted(results, key=lambda x: (x.batch_size, x.scenario, x.device, x.backend)):
        single = times.get((m.scenario, m.backend, m.device, 1))
        cpu = times.get((m.scenario, m.backend, 'cpu', m.batch_size))
        torch_time = times.get((m.scenario, 'torch', m.device, m.batch_size))
        repeated = None
        if m.index_mode == 'shared':
            repeated = times.get((m.scenario.removesuffix('-shared'), m.backend, m.device, m.batch_size))
        row = asdict(m)
        row.pop('samples_seconds')
        row.update(
            median_ms=1000 * m.median_seconds,
            shared_speedup=repeated / m.median_seconds if repeated else None,
            gpu_speedup=cpu / m.median_seconds if m.device == 'cuda' and cpu else None,
            numpy_overhead_percent=(100 * (m.median_seconds / torch_time - 1)
                                    if m.backend == 'numpy' and torch_time else None),
            batch_speedup=single * m.stacks_per_second if single else None,
            batch_efficiency_percent=100 * single / m.median_seconds if single else None,
        )
        yield row


def gpu_peaks(results):
    """Report the measured peak and a sustained plateau only if confirmed by larger batches."""
    sweeps = defaultdict(dict)
    for m in results:
        if m.device == 'cuda':
            sweeps[m.scenario, m.backend][m.batch_size] = m.stacks_per_second
    for (scenario, backend), rates in sorted(sweeps.items()):
        sizes = sorted(rates)
        best = max(sizes, key=rates.get)
        threshold = 0.95 * rates[best]
        plateau = next((size for size in sizes[:-2]
                        if all(rates[b] >= threshold for b in sizes if b >= size)), None)
        yield scenario, backend, best, rates[best], plateau


def format_summary(results, rows):
    lines = [
        'Solver throughput (medians). Each table uses a single batch size.',
        'Saved = saved/current time. GPU = CPU/CUDA time. NumPy = overhead vs Torch.',
        'Shared = repeated/shared time for the same thickness sweep.',
        'Gain = throughput vs batch 1. Efficiency = gain / batch size. - = no comparison.',
    ]
    baselines = sorted({m.baseline for m in results if m.baseline})
    if baselines:
        lines.append('Saved runs: ' + ', '.join(baselines))

    def fmt(value, spec, suffix=''):
        return '-' if value is None else format(value, spec) + suffix

    previous = None
    for row in rows:
        if row['batch_size'] != previous:
            previous = row['batch_size']
            lines.extend(['', f'Batch {previous}',
                          'Scenario                    Input/Device  Median ms    Stacks/s      Points/s'
                          '    Saved   Shared      GPU     NumPy     Gain  Efficiency'])
        case = f"{row['backend']}/{row['device']}"
        lines.append(
            f"{row['scenario']:<27} {case:<11} {row['median_ms']:>10.3f} "
            f"{row['stacks_per_second']:>11,.1f} {row['optical_points_per_second']:>13,.0f} "
            f"{fmt(row['saved_speedup'], '.2f', 'x'):>8} {fmt(row['shared_speedup'], '.2f', 'x'):>8} "
            f"{fmt(row['gpu_speedup'], '.2f', 'x'):>8} "
            f"{fmt(row['numpy_overhead_percent'], '+.1f', '%'):>8} "
            f"{fmt(row['batch_speedup'], '.2f', 'x'):>8} "
            f"{fmt(row['batch_efficiency_percent'], '.2f', '%'):>11}"
        )

    peaks = list(gpu_peaks(results))
    if peaks:
        lines.extend(['', 'CUDA throughput peaks',
                      'A plateau requires at least two larger measured batches and all rates'
                      ' from that point within 5% of peak.'])
        for scenario, backend, best, rate, plateau in peaks:
            status = f'plateau from batch {plateau}' if plateau else 'plateau not established'
            lines.append(f'{scenario} ({backend}) peaked at {rate:,.1f} stacks/s '
                         f'at batch {best}, {status}.')
    return '\n'.join(lines)


def write_summary(results, directory):
    rows = list(summary_rows(results))
    with (directory / 'performance_results.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with (directory / 'performance_samples.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['scenario', 'solver', 'backend', 'device', 'batch_size', 'round', 'seconds'])
        for m in results:
            for number, seconds in enumerate(m.samples_seconds, 1):
                writer.writerow([m.scenario, m.solver, m.backend, m.device, m.batch_size,
                                 number, seconds])

    text = format_summary(results, rows)
    (directory / 'performance_summary.txt').write_text(text + '\n', encoding='utf-8')
    return text

