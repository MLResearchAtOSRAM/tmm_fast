"""Exercise the solver benchmark reports and memory guard without requiring a GPU."""

import csv
from dataclasses import replace
from types import SimpleNamespace

import pytest

import test_performance as performance
from benchmark_report import Measurement, gpu_peaks, group_by_batch, summary_rows, write_summary


def sample(size, rate, backend='torch', device='cuda', peak=None):
    scenario = performance.SCENARIOS[0]
    seconds = size / rate
    return Measurement(
        scenario=scenario.name, solver=scenario.solver, backend=backend, device=device,
        layers=scenario.layers, wavelengths=scenario.wavelengths, angles=scenario.angles,
        batch_size=size, median_seconds=seconds, minimum_seconds=seconds, maximum_seconds=seconds,
        stacks_per_second=rate, optical_points_per_second=rate * scenario.wavelengths * scenario.angles,
        samples_seconds=(seconds,), peak_cuda_bytes=peak,
    )


def test_device_batches():
    cpu = list(performance.device_batches(['cpu']))
    assert [case.values for case in cpu] == [('cpu', b) for b in (1, 4, 16, 64)]
    both = list(performance.device_batches(['cpu', 'cuda']))
    assert both[:len(cpu)] == cpu
    assert [case.id for case in both[len(cpu):]] == [
        f'cuda-batch{b}' for b in (1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096)
    ]


def test_index_modes_keep_thickness_sweep_fixed():
    torch = performance.torch
    inputs = []
    for suffix in ('', '-shared', '-varying'):
        scenario = performance.SCENARIO_BY_NAME['mixed-coherence' + suffix]
        inputs.append(performance.stack(scenario, 4, 'torch', torch.device('cpu')))
    (repeated, d, *grid), (shared, ds, *gs), (varying, dv, *gv) = inputs
    assert shared.shape[0] == 1
    torch.testing.assert_close(shared.expand_as(repeated), repeated)
    assert varying.shape == repeated.shape
    assert torch.unique(varying[:, 1, 0].real).numel() == len(d)
    torch.testing.assert_close((d, grid), (ds, gs))
    torch.testing.assert_close((d, grid), (dv, gv))


def test_shared_speedup_uses_only_matching_repeated_case():
    repeated = sample(64, 250)
    shared = replace(sample(64, 1000), scenario=repeated.scenario + '-shared', index_mode='shared')
    varying = replace(sample(64, 300), scenario=repeated.scenario + '-varying', index_mode='varying')
    rows = list(summary_rows([shared, varying, repeated]))
    assert [r['shared_speedup'] for r in rows] == [None, 4, None]
    unmatched = [shared, varying, sample(1, 200), sample(64, 150, device='cpu')]
    assert all(r['shared_speedup'] is None for r in summary_rows(unmatched))


def test_native_tables_keep_saved_and_current_timings_in_the_same_batch():
    small = {'params': {'scenario': 'mixed', 'batch_size': 4}}
    large = {'params': {'scenario': 'mixed', 'batch_size': 1024}}
    saved = dict(small, source='baseline')
    expected = [('mixed / batch 4', [saved, small]), ('mixed / batch 1024', [large])]
    assert group_by_batch(expected[::-1], 'group') == expected
    assert group_by_batch([('mixed', [large, saved, small])], 'func') == expected


def test_saved_result_matches_full_case_id():
    session = SimpleNamespace(compared_mapping={
        '0001_baseline.json': {'test[torch-cuda-batch4]': {'stats': {'median': .01}}}
    })
    config = SimpleNamespace(pluginmanager=SimpleNamespace(getplugin=lambda name: session))
    assert performance.saved_result(config, 'test[torch-cuda-batch4]') == ('0001_baseline', .01)
    assert performance.saved_result(config, 'test[torch-cuda-batch64]') == (None, None)


def test_comparisons_only_use_matching_cases():
    results = [sample(1, 100), sample(4, 150, device='cpu'), sample(4, 300),
               sample(4, 240, backend='numpy'), sample(1024, 400, backend='numpy')]
    rows = list(summary_rows(results))
    torch = next(r for r in rows if r['batch_size'] == 4 and r['backend'] == 'torch'
                 and r['device'] == 'cuda')
    assert torch['median_ms'] == pytest.approx(1000 * 4 / 300)
    assert torch['gpu_speedup'] == 2
    assert torch['batch_speedup'] == 3
    assert torch['batch_efficiency_percent'] == 75
    numpy = next(r for r in rows if r['backend'] == 'numpy')
    assert numpy['numpy_overhead_percent'] == pytest.approx(25)
    assert numpy['gpu_speedup'] is None
    for key in ('gpu_speedup', 'numpy_overhead_percent', 'batch_speedup', 'batch_efficiency_percent'):
        assert rows[-1][key] is None


def test_summary_separates_batch_sizes(tmp_path):
    text = write_summary([sample(128, 500), sample(4, 10, device='cpu')], tmp_path)
    small, large = text.split('Batch 128\n')
    assert 'Batch 4\n' in small and 'torch/cpu' in small and 'torch/cuda' not in small
    assert 'torch/cuda' in large and 'torch/cpu' not in large
    with (tmp_path / 'performance_results.csv').open() as report:
        rows = list(csv.DictReader(report))
    assert [row['batch_size'] for row in rows] == ['4', '128']
    assert rows[-1]['gpu_speedup'] == ''


@pytest.mark.parametrize('rates, plateau', [
    ((94, 95, 100, 96), 256),
    ((95, 90, 100, 96), None),
    ((60, 75, 90, 100), None),
])
def test_plateau_needs_two_larger_batches_and_no_later_drop(rates, plateau):
    results = [sample(size, rate) for size, rate in zip((128, 256, 512, 1024), rates)]
    results.append(sample(64, 200, device='cpu'))
    peak, = gpu_peaks(results)
    assert peak[2:] == (results[rates.index(100)].batch_size, 100, plateau)


def test_plateau_at_1024_requires_both_larger_measurements():
    results = [sample(1024, 97), sample(2048, 100)]
    assert next(gpu_peaks(results))[-1] is None
    results.append(sample(4096, 98))
    assert next(gpu_peaks(results))[-1] == 1024


def test_large_batches_use_the_largest_completed_peak(monkeypatch):
    cuda = performance.torch.cuda
    mib = 2 ** 20
    monkeypatch.setattr(cuda, 'mem_get_info', lambda device: (5000 * mib, 8192 * mib))
    monkeypatch.setattr(cuda, 'empty_cache', lambda: None)
    scenario = performance.SCENARIOS[0]
    prior = [sample(1024, 300, peak=900 * mib)]
    performance.check_cuda_capacity(prior, scenario, 'torch', 'cuda', 2048)
    prior.append(sample(2048, 320, peak=2100 * mib))
    with pytest.raises(pytest.skip.Exception, match=r'Batch 4096.*coherent-balanced.*torch.*4200 MiB'):
        performance.check_cuda_capacity(prior, scenario, 'torch', 'cuda', 4096)


def test_capacity_uses_measured_peak_and_reusable_cuda_memory(monkeypatch):
    cuda = performance.torch.cuda
    mib = 2 ** 20
    free = 100 * mib

    def release_cache():
        nonlocal free
        free = 160 * mib

    monkeypatch.setattr(cuda, 'mem_get_info', lambda device: (free, 200 * mib))
    monkeypatch.setattr(cuda, 'empty_cache', release_cache)
    prior = [sample(64, 300, peak=64 * mib)]
    scenario = performance.SCENARIOS[0]
    performance.check_cuda_capacity(prior, scenario, 'torch', 'cuda', 128)
    with pytest.raises(pytest.skip.Exception, match='Batch 256'):
        performance.check_cuda_capacity(prior, scenario, 'torch', 'cuda', 256)
    with pytest.raises(pytest.skip.Exception, match='Batch 128'):
        performance.check_cuda_capacity(prior, scenario, 'numpy', 'cuda', 128)


def test_cuda_oom_skips_only_the_failed_case(monkeypatch):
    cuda = performance.torch.cuda
    cleaned = []

    def fail(*args):
        raise cuda.OutOfMemoryError()

    monkeypatch.setattr(performance, 'measure_solver', fail)
    monkeypatch.setattr(cuda, 'memory_allocated', lambda device: 0)
    monkeypatch.setattr(cuda, 'reset_peak_memory_stats', lambda device: None)
    monkeypatch.setattr(cuda, 'empty_cache', lambda: cleaned.append(True))
    measurements = []
    with pytest.raises(pytest.skip.Exception, match='CUDA out of memory'):
        performance.test_batch_throughput(SimpleNamespace(), measurements, performance.SCENARIOS[0],
                                          'torch', performance.torch.device('cuda'), 64, None)
    assert cleaned == [True]
    assert not measurements

