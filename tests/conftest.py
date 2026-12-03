import sys
from unittest import mock

import pytest

# Turn off import of modules that cnnot be installed in CI
sys.modules["indica.readers.st40reader"] = mock.MagicMock()
sys.modules["indica.readers.st40reader.ST40Reader"] = mock.MagicMock()
sys.modules["indica.writers.bda_tree"] = mock.Mock()


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "network: mark test as requiring network access")


def pytest_collection_modifyitems(config, items):
    """Skip network tests if --skip-network flag is set or if running in CI."""
    skip_network = config.getoption("--skip-network", default=False)
    if skip_network:
        for item in items:
            if "network" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="Network tests skipped"))


def pytest_addoption(parser):
    """Add custom command-line options."""
    parser.addoption(
        "--skip-network",
        action="store_true",
        default=False,
        help="Skip tests that require network access",
    )
