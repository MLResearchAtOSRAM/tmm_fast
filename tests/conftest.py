import os

import pytest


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
