"""Opt-in solver benchmarks with CSV and graphical reports.

Run ``python -m pytest tests/test_performance.py --benchmark-only``. Torch measurements keep
the inputs and outputs on the selected device. NumPy measurements include conversion to Torch and,
for CUDA, transfer to and from the GPU. Reports are written to ``tests/render_output``.
"""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from tmm_fast import coh_tmm, inc_tmm


BATCH_SIZES = (1, 4, 16, 64)
BACKENDS = ('torch', 'numpy')
DEVICES = ('cpu',) + (('cuda',) if torch.cuda.is_available() else ())
MINIMUM_BATCH_EFFICIENCY = 2 / 3
WARMUPS = 2
ROUNDS = 5
RENDER_DIR = Path(__file__).resolve().parent / 'render_output'

pytestmark = pytest.mark.performance


@dataclass(frozen=True)
class Scenario:
    name: str
    solver: str
    layers: int
    wavelengths: int
    angles: int
    mask: tuple = ()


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


SCENARIOS = (
    Scenario('coherent-balanced', 'coherent', layers=8, wavelengths=64, angles=16),
    Scenario('coherent-spectral', 'coherent', layers=8, wavelengths=256, angles=1),
    Scenario('coherent-angular', 'coherent', layers=8, wavelengths=1, angles=128),
    Scenario('coherent-deep', 'coherent', layers=20, wavelengths=32, angles=8),
    Scenario('incoherent', 'incoherent', layers=8, wavelengths=64, angles=16),
    Scenario('mixed-coherence', 'incoherent', layers=12, wavelengths=64, angles=16,
             mask=((1, 2), (4, 5), (8, 9))),
)

SCENARIO_BY_NAME = {scenario.name: scenario for scenario in SCENARIOS}


@pytest.fixture(scope='module')
def measurements():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    results = []
    try:
        yield results
    finally:
        torch.set_num_threads(previous_threads)
    if results:
        write_reports(results)


@pytest.fixture(params=SCENARIO_BY_NAME)
def scenario(request):
    return SCENARIO_BY_NAME[request.param]


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture(params=DEVICES)
def device(request):
    if request.param == 'cuda':
        return torch.device('cuda', torch.cuda.current_device())
    return torch.device(request.param)


def stack(scenario, batch_size, backend, device):
    build_device = device if backend == 'torch' else torch.device('cpu')
    wavelengths = torch.linspace(
        400e-9, 1200e-9, scenario.wavelengths, dtype=torch.float64, device=build_device
    )
    angles = torch.linspace(
        0, np.deg2rad(75), scenario.angles, dtype=torch.float64, device=build_device
    )

    inner_indices = (1.45 + .002j, 2.2 + .001j, 1.7 + .003j,
                     2.4 + .001j, 1.3 + .002j, 1.9 + .001j)
    indices = [1.0]
    indices.extend(inner_indices[i % len(inner_indices)] for i in range(scenario.layers - 2))
    indices.append(1.52)
    indices = torch.tensor(indices, dtype=torch.complex128, device=build_device)
    N = indices[None, :, None].repeat(batch_size, 1, scenario.wavelengths)

    inner_thickness = torch.linspace(
        80e-9, 180e-9, scenario.layers - 2, dtype=torch.float64, device=build_device
    )
    thickness = torch.cat([
        torch.tensor([np.inf], dtype=torch.float64, device=build_device),
        inner_thickness,
        torch.tensor([np.inf], dtype=torch.float64, device=build_device),
    ])
    D = thickness[None].repeat(batch_size, 1)
    scaling = (torch.ones(1, dtype=torch.float64, device=build_device) if batch_size == 1 else
               torch.linspace(.95, 1.05, batch_size, dtype=torch.float64,
                              device=build_device))
    D[:, 1:-1] *= scaling[:, None]

    if scenario.solver == 'incoherent':
        coherent = {layer for group in scenario.mask for layer in group}
        for layer in range(1, D.shape[1] - 1):
            if layer not in coherent:
                D[:, layer] *= 20

    values = (N, D, angles, wavelengths)
    if backend == 'numpy':
        return tuple(value.numpy() for value in values)
    return values


def solver_call(scenario, backend, device, inputs):
    N, D, angles, wavelengths = inputs
    device_argument = device if backend == 'numpy' else None
    if scenario.solver == 'coherent':
        return lambda: coh_tmm('s', N, D, angles, wavelengths, device=device_argument)
    mask = [list(group) for group in scenario.mask]
    return lambda: inc_tmm(
        's', N, D, mask, angles, wavelengths, device=device_argument,
        return_intermediates=False,
    )


def check_result(result, scenario, batch_size, backend, device):
    expected_shape = (batch_size, scenario.angles, scenario.wavelengths)
    for key in ('R', 'T'):
        value = result[key]
        assert value.shape == expected_shape
        if backend == 'numpy':
            assert isinstance(value, np.ndarray)
            assert np.isfinite(value).all()
        else:
            assert isinstance(value, torch.Tensor)
            assert value.device == device
            assert torch.isfinite(value).all()


@pytest.mark.parametrize('batch_size', BATCH_SIZES, ids=lambda size: f'batch{size}')
def test_batch_throughput(benchmark, measurements, scenario, backend, device, batch_size):
    benchmark.group = scenario.name
    with torch.inference_mode():
        inputs = stack(scenario, batch_size, backend, device)
        call = solver_call(scenario, backend, device, inputs)

        def cuda_call():
            result = call()
            torch.cuda.synchronize(device)
            return result

        # Drain input construction before timing, then wait for each GPU solve to finish.
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        result = benchmark.pedantic(
            cuda_call if device.type == 'cuda' else call,
            warmup_rounds=WARMUPS, rounds=ROUNDS,
        )
        check_result(result, scenario, batch_size, backend, device)

    if benchmark.stats is None:  # --benchmark-disable still exercises the solver once.
        return

    stats = benchmark.stats
    median = stats['median']
    assert np.isfinite(median) and median > 0
    measurement = Measurement(
        scenario=scenario.name,
        solver=scenario.solver,
        backend=backend,
        device=device.type,
        layers=scenario.layers,
        wavelengths=scenario.wavelengths,
        angles=scenario.angles,
        batch_size=batch_size,
        median_seconds=median,
        minimum_seconds=stats['min'],
        maximum_seconds=stats['max'],
        stacks_per_second=batch_size / median,
        optical_points_per_second=batch_size * scenario.wavelengths * scenario.angles / median,
        samples_seconds=tuple(stats['data']),
    )
    benchmark.extra_info.update(
        solver=scenario.solver, layers=scenario.layers, wavelengths=scenario.wavelengths,
        angles=scenario.angles, stacks_per_second=measurement.stacks_per_second,
        optical_points_per_second=measurement.optical_points_per_second,
    )
    print(f'\n{scenario.name}, {backend}/{device}, batch {batch_size}: '
          f'{median * 1e3:.3f} ms, {measurement.stacks_per_second:.1f} stacks/s')
    measurements.append(measurement)
    check_batch_efficiency(measurements, scenario.name, backend, device.type)


def check_batch_efficiency(measurements, scenario, backend, device):
    # A filtered run may omit any batch size. Check each group once it is complete.
    rates = {m.batch_size: m.stacks_per_second for m in measurements
             if (m.scenario, m.backend, m.device) == (scenario, backend, device)}
    if len(rates) != len(BATCH_SIZES):
        return
    single = rates[1]
    best = max(BATCH_SIZES[1:], key=rates.get)
    assert rates[best] >= single * MINIMUM_BATCH_EFFICIENCY, (
        f'{scenario} with {backend} inputs on {device} lost more than '
        f'{1 - MINIMUM_BATCH_EFFICIENCY:.0%} of singleton per-stack throughput when batched: '
        f'{single:.1f} stacks/s at batch 1, best was {rates[best]:.1f} stacks/s at batch {best}'
    )


def write_reports(results):
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RENDER_DIR / 'performance_results.csv'
    summaries = []
    for result in results:
        summary = asdict(result)
        summary.pop('samples_seconds')
        summaries.append(summary)
    fieldnames = list(summaries[0])
    with csv_path.open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    raw_path = RENDER_DIR / 'performance_samples.csv'
    raw_fieldnames = ['scenario', 'solver', 'backend', 'device', 'batch_size',
                      'round', 'seconds']
    with raw_path.open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=raw_fieldnames)
        writer.writeheader()
        for result in results:
            for round_number, seconds in enumerate(result.samples_seconds, 1):
                writer.writerow({
                    'scenario': result.scenario,
                    'solver': result.solver,
                    'backend': result.backend,
                    'device': result.device,
                    'batch_size': result.batch_size,
                    'round': round_number,
                    'seconds': seconds,
                })

    plot_measurements(results, 'median_seconds', 'Median runtime [ms]',
                      'performance_runtime.png', scale=1e3)
    plot_measurements(results, 'stacks_per_second', 'Throughput [stacks s⁻¹]',
                      'performance_throughput.png')
    plot_ratios(results, {device: (('numpy', device), ('torch', device)) for device in DEVICES},
                'Runtime ratio, NumPy/Torch', 'performance_numpy_overhead.png')
    plot_ratios(results, {backend: ((backend, 'cpu'), (backend, 'cuda')) for backend in BACKENDS},
                'Speedup, CPU/GPU runtime [×]', 'performance_gpu_speedup.png')
    print(f'\nPerformance reports written to {RENDER_DIR}')


def subplot_grid():
    figure, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    return figure, axes.flatten()


def finish_plot(figure, axes, ylabel, filename):
    for axis in axes:
        axis.set_xscale('log', base=2)
        axis.set_xticks(BATCH_SIZES)
        axis.set_xticklabels(BATCH_SIZES)
        axis.grid(True, which='both', alpha=.25)
        axis.set_xlabel('Batch size [stacks]')
        axis.set_ylabel(ylabel)
    legend = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    figure.tight_layout(rect=(0, .08, 1, 1))
    if legend:
        figure.legend(legend.values(), legend.keys(), loc='lower center',
                      bbox_to_anchor=(.5, .01), ncol=len(legend))
    figure.savefig(RENDER_DIR / filename, dpi=140)
    plt.close(figure)


def scenario_title(scenario):
    wavelength_range = '400 nm' if scenario.wavelengths == 1 else '400–1200 nm'
    angle_range = '0°' if scenario.angles == 1 else '0–75°'
    return (f'{scenario.name}\n{scenario.layers} layers · '
            f'{scenario.wavelengths} λ points [{wavelength_range}]\n'
            f'{scenario.angles} θ points [{angle_range}]')


def plot_measurements(results, field, ylabel, filename, scale=1):
    figure, axes = subplot_grid()
    for axis, scenario in zip(axes, SCENARIOS):
        selected = [result for result in results if result.scenario == scenario.name]
        if not selected:
            axis.axis('off')
            continue
        for backend in BACKENDS:
            for device in DEVICES:
                line = sorted(
                    (result for result in selected
                     if result.backend == backend and result.device == device),
                    key=lambda result: result.batch_size,
                )
                if not line:
                    continue
                axis.plot([result.batch_size for result in line],
                          [getattr(result, field) * scale for result in line], marker='o',
                          label=f'{backend}/{device}')
        axis.set_title(scenario_title(scenario), fontsize=10)
        axis.set_yscale('log')
    finish_plot(figure, axes, ylabel, filename)


def plot_ratios(results, pairs, ylabel, filename):
    medians = {(m.scenario, m.backend, m.device, m.batch_size): m.median_seconds
               for m in results}
    figure, axes = subplot_grid()
    for axis, scenario in zip(axes, SCENARIOS):
        for label, (numerator, denominator) in pairs.items():
            ratios = {}
            for batch in BATCH_SIZES:
                top = medians.get((scenario.name, *numerator, batch))
                bottom = medians.get((scenario.name, *denominator, batch))
                if top is not None and bottom is not None:
                    ratios[batch] = top / bottom
            if ratios:
                formatted = ', '.join(f'batch {size}: {ratio:.2f}x'
                                      for size, ratio in ratios.items())
                print(f'{ylabel}, {scenario.name}, {label}: {formatted}')
                axis.plot(list(ratios), list(ratios.values()), marker='o', label=label)
        if not axis.has_data():
            axis.axis('off')
            continue
        axis.axhline(1, color='black', linewidth=1, linestyle='--')
        axis.set_title(scenario_title(scenario), fontsize=10)
    if not any(axis.has_data() for axis in axes):
        figure.text(.5, .5, 'No matching measurements for this comparison',
                    ha='center', va='center', fontsize=16)
    finish_plot(figure, axes, ylabel, filename)
