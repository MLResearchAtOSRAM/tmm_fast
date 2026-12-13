import os
import sys
from pathlib import Path

import pytest

from benchmark_report import SUMMARY, group_by_batch


@pytest.hookimpl(optionalhook=True, hookwrapper=True)
def pytest_benchmark_group_stats(group_by):
    """Keep solver batches separate even with a custom --benchmark-group-by."""
    outcome = yield
    outcome.force_result(group_by_batch(outcome.get_result(), group_by))


@pytest.hookimpl(trylast=True)
def pytest_terminal_summary(terminalreporter, config):
    if SUMMARY in config.stash and not config.getoption('benchmark_quiet', default=False):
        terminalreporter.section('tmm_fast performance summary')
        terminalreporter.write_line(config.stash[SUMMARY])


@pytest.fixture(scope='session', autouse=True)
def cuda_runtime_path():
    """Allow Windows test runners to use Conda's CUDA libraries without activation."""
    # NVRTC loads its builtins via PATH when PyTorch compiles complex operations.
    # os.add_dll_directory alone doesn't affect that lookup.
    with pytest.MonkeyPatch.context() as env:
        if sys.platform == 'win32':
            dll_dir = Path(sys.prefix) / 'Library' / 'bin'
            if (dll_dir not in map(Path, os.get_exec_path())
                    and any(dll_dir.glob('nvrtc-builtins*.dll'))):
                env.setenv('PATH', str(dll_dir), prepend=os.pathsep)
        yield


def pytest_addoption(parser):
    parser.addoption(
        '--run-performance',
        action='store_true',
        default=False,
        help='include solver benchmarks in the test run',
    )


def pytest_collection_modifyitems(config, items):
    enabled = (config.getoption('benchmark_only', default=False) or
               config.getoption('--run-performance') or
               os.environ.get('TMM_FAST_RUN_PERFORMANCE') == '1')
    if enabled:
        return

    skip = pytest.mark.skip(reason='use --benchmark-only or --run-performance to run benchmarks')
    for item in items:
        if 'performance' in item.keywords:
            item.add_marker(skip)
