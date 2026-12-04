import socket
import sys
from unittest import mock

import pytest

# Turn off import of modules that cnnot be installed in CI
sys.modules["indica.readers.st40reader"] = mock.MagicMock()
sys.modules["indica.readers.st40reader.ST40Reader"] = mock.MagicMock()
sys.modules["indica.writers.bda_tree"] = mock.Mock()


def _check_network_connectivity():
    """Check if network connection is available."""
    try:
        # Try to connect to a reliable DNS server (Google's public DNS)
        socket.create_connection(("8.8.8.8", 53), timeout=2)
        return True
    except (socket.timeout, socket.error):
        return False


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "network: mark test as requiring network access")


# Network required to read OpenADAS files
# Tests will fail if site not online or SSL certificates not up to date
def pytest_collection_modifyitems(config, items):
    """Skip network tests if network is unavailable or --skip-network flag is set."""
    skip_network = config.getoption("--skip-network", default=False)
    network_available = _check_network_connectivity()

    if skip_network or not network_available:
        reason = (
            "Network tests skipped"
            if skip_network
            else "Network connection unavailable"
        )
        for item in items:
            if "network" in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))


def pytest_addoption(parser):
    """Add custom command-line options."""
    parser.addoption(
        "--skip-network",
        action="store_true",
        default=False,
        help="Skip tests that require network access",
    )
