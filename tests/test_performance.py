"""Opt-in solver benchmarks with CSV and graphical reports.

Run ``python -m pytest tests/test_performance.py --benchmark-only``. Torch measurements keep
the inputs and outputs on the selected device. NumPy measurements include conversion to Torch and,
for CUDA, transfer to and from the GPU. Reports are written to ``tests/render_output``.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from tmm_fast import coh_tmm, inc_tmm
from benchmark_report import SUMMARY, Measurement, write_summary


CPU_BATCH_SIZES = (1, 4, 16, 64)
CUDA_BATCH_SIZES = CPU_BATCH_SIZES + (128, 256, 512, 1024, 2048, 4096)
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
    index_mode: str = 'repeated'


SCENARIOS = (
    Scenario('coherent-balanced', 'coherent', layers=8, wavelengths=64, angles=16),
    Scenario('coherent-spectral', 'coherent', layers=8, wavelengths=256, angles=1),
    Scenario('coherent-angular', 'coherent', layers=8, wavelengths=1, angles=128),
    Scenario('coherent-deep', 'coherent', layers=20, wavelengths=32, angles=8),
    Scenario('incoherent', 'incoherent', layers=8, wavelengths=64, angles=16),
    Scenario('mixed-coherence', 'incoherent', layers=12, wavelengths=64, angles=16,
             mask=((1, 2), (4, 5), (8, 9))),
)

# Preserve the original pytest IDs and inputs for saved baseline comparisons.
SCENARIO_BY_NAME = {scenario.name: scenario for scenario in SCENARIOS}
for mode in ('shared', 'varying'):
    for base in SCENARIOS:
        case = replace(base, name=f'{base.name}-{mode}', index_mode=mode)
        SCENARIO_BY_NAME[case.name] = case


@pytest.fixture(scope='module')
def measurements(pytestconfig):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    results = []
    try:
        yield results
    finally:
        torch.set_num_threads(previous_threads)
    if results:
        RENDER_DIR.mkdir(parents=True, exist_ok=True)
        summary = write_summary(results, RENDER_DIR)
        pytestconfig.stash[SUMMARY] = summary
        plot_reports(results)


@pytest.fixture(params=SCENARIO_BY_NAME)
def scenario(request):
    return SCENARIO_BY_NAME[request.param]


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture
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
    index_rows = 1 if scenario.index_mode == 'shared' else batch_size
    N = indices[None, :, None].repeat(index_rows, 1, scenario.wavelengths)
    if scenario.index_mode == 'varying' and batch_size > 1:
        # Vary the real index of one interior layer as well as the thicknesses.
        N[:, 1].real.add_(torch.linspace(.1, -.1, batch_size, dtype=torch.float64,
                                         device=build_device)[:, None])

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


def device_batches(devices):
    for device in devices:
        sizes = CUDA_BATCH_SIZES if device == 'cuda' else CPU_BATCH_SIZES
        for size in sizes:
            yield pytest.param(device, size, id=f'{device}-batch{size}')


def saved_result(config, fullname):
    # Use the runs pytest-benchmark actually loaded for --benchmark-compare,
    # including custom storage and explicit IDs. Match the entire pytest node ID.
    session = config.pluginmanager.getplugin('pytest-benchmark')
    for path, cases in reversed(session.compared_mapping.items()):
        if fullname in cases:
            return Path(path).stem, cases[fullname]['stats']['median']
    return None, None


def check_cuda_capacity(results, scenario, backend, device, batch_size):
    if batch_size in CPU_BATCH_SIZES:
        return
    # Live tensors scale with the number of stacks. Prefer an observed peak
    # from this sweep. For isolated cases budget 16 complex128 layer grids.
    prior = (m for m in results if m.scenario == scenario.name and m.backend == backend
             and m.device == 'cuda' and m.peak_cuda_bytes)
    sample = max(prior, key=lambda m: m.batch_size, default=None)
    if sample is None:
        grid_bytes = np.dtype(np.complex128).itemsize * scenario.layers * scenario.angles * scenario.wavelengths
        per_stack = 16 * grid_bytes
    else:
        per_stack = sample.peak_cuda_bytes / sample.batch_size
    needed = per_stack * batch_size
    available, _ = torch.cuda.mem_get_info(device)
    if needed > 0.8 * available:
        # Cached blocks from smaller batches may be too fragmented to reuse.
        # Release them before warmup and count only memory actually returned.
        torch.cuda.empty_cache()
        available, _ = torch.cuda.mem_get_info(device)
    if needed > 0.8 * available:
        pytest.skip(f'Batch {batch_size} for {scenario.name} ({backend}) '
                    f'needs about {needed / 2**20:.0f} MiB, '
                    f'exceeding 80% of {available / 2**20:.0f} MiB available on CUDA')


def measure_solver(benchmark, scenario, backend, device, batch_size):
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


@pytest.mark.parametrize('device,batch_size', device_batches(DEVICES), indirect=['device'])
def test_batch_throughput(benchmark, measurements, scenario, backend, device, batch_size, pytestconfig):
    benchmark.group = f'{scenario.name} / batch {batch_size}'
    peak_bytes = None
    if device.type == 'cuda':
        check_cuda_capacity(measurements, scenario, backend, device, batch_size)
        initial = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    try:
        measure_solver(benchmark, scenario, backend, device, batch_size)
    except torch.cuda.OutOfMemoryError:
        if device.type != 'cuda':
            raise
    else:
        if device.type == 'cuda':
            peak_bytes = torch.cuda.max_memory_allocated(device) - initial

    if device.type == 'cuda' and peak_bytes is None:
        # Leave the exception scope before releasing cached blocks so the failed
        # solve's traceback no longer holds its input and intermediate tensors.
        torch.cuda.empty_cache()
        pytest.skip(f'CUDA out of memory at batch {batch_size} for {scenario.name} ({backend})')

    if benchmark.stats is None:  # --benchmark-disable still exercises the solver once.
        return

    stats = benchmark.stats
    median = stats['median']
    assert np.isfinite(median) and median > 0
    baseline, saved_median = saved_result(pytestconfig, benchmark.fullname)
    measurement = Measurement(
        scenario=scenario.name,
        index_mode=scenario.index_mode,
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
        peak_cuda_bytes=peak_bytes,
        baseline=baseline,
        saved_speedup=saved_median / median if saved_median else None,
    )
    benchmark.extra_info.update(
        solver=scenario.solver, index_mode=scenario.index_mode,
        layers=scenario.layers, wavelengths=scenario.wavelengths,
        angles=scenario.angles, stacks_per_second=measurement.stacks_per_second,
        optical_points_per_second=measurement.optical_points_per_second,
        peak_cuda_bytes=peak_bytes,
        baseline=baseline, saved_speedup=measurement.saved_speedup,
    )
    print(f'\n{scenario.name}, {backend}/{device}, batch {batch_size}: '
          f'{median * 1e3:.3f} ms, {measurement.stacks_per_second:.1f} stacks/s')
    measurements.append(measurement)
    if batch_size in CPU_BATCH_SIZES:
        check_batch_efficiency(measurements, scenario.name, backend, device.type)


def check_batch_efficiency(measurements, scenario, backend, device):
    # A filtered run may omit any batch size. Check each group once it is complete.
    rates = {m.batch_size: m.stacks_per_second for m in measurements
             if (m.scenario, m.backend, m.device) == (scenario, backend, device)}
    if not all(size in rates for size in CPU_BATCH_SIZES):
        return
    single = rates[1]
    best = max(CPU_BATCH_SIZES[1:], key=rates.get)
    assert rates[best] >= single * MINIMUM_BATCH_EFFICIENCY, (
        f'{scenario} with {backend} inputs on {device} lost more than '
        f'{1 - MINIMUM_BATCH_EFFICIENCY:.0%} of singleton per-stack throughput when batched: '
        f'{single:.1f} stacks/s at batch 1, best was {rates[best]:.1f} stacks/s at batch {best}'
    )


def plot_reports(results):
    for mode in ('repeated', 'shared', 'varying'):
        selected = [m for m in results if SCENARIO_BY_NAME[m.scenario].index_mode == mode]
        if not selected:
            continue
        suffix = '' if mode == 'repeated' else f'-{mode}'
        scenarios = [SCENARIO_BY_NAME[s.name + suffix] for s in SCENARIOS]
        plot_index_mode(selected, scenarios, suffix)


def plot_index_mode(results, scenarios, suffix):
    plot_measurements(results, 'median_seconds', 'Median runtime [ms]',
                      f'performance_runtime{suffix}.png', scenarios, scale=1e3)
    plot_measurements(results, 'stacks_per_second', 'Throughput [stacks s⁻¹]',
                      f'performance_throughput{suffix}.png', scenarios)
    plot_ratios(results, {device: (('numpy', device), ('torch', device)) for device in DEVICES},
                'Runtime ratio, NumPy/Torch', f'performance_numpy_overhead{suffix}.png', scenarios)
    plot_ratios(results, {backend: ((backend, 'cpu'), (backend, 'cuda')) for backend in BACKENDS},
                'Speedup, CPU/GPU runtime [×]', f'performance_gpu_speedup{suffix}.png', scenarios)


def subplot_grid():
    figure, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    return figure, axes.flatten()


def finish_plot(figure, axes, ylabel, filename):
    for axis in axes:
        if not axis.axison:
            continue
        sizes = sorted({size for line in axis.lines if line.get_marker() == 'o'
                        for size in line.get_xdata()})
        axis.set_xscale('log', base=2)
        axis.set_xticks(sizes)
        axis.set_xticklabels(sizes, rotation=35 if len(sizes) > 4 else 0)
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


def plot_measurements(results, field, ylabel, filename, scenarios, scale=1):
    figure, axes = subplot_grid()
    for axis, scenario in zip(axes, scenarios):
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


def plot_ratios(results, pairs, ylabel, filename, scenarios):
    medians = {(m.scenario, m.backend, m.device, m.batch_size): m.median_seconds
               for m in results}
    figure, axes = subplot_grid()
    for axis, scenario in zip(axes, scenarios):
        for label, (numerator, denominator) in pairs.items():
            ratios = {}
            for batch in CUDA_BATCH_SIZES:
                top = medians.get((scenario.name, *numerator, batch))
                bottom = medians.get((scenario.name, *denominator, batch))
                if top is not None and bottom is not None:
                    ratios[batch] = top / bottom
            if ratios:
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
