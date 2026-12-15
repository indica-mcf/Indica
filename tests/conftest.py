import socket
import sys
from unittest import mock
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request
from urllib.request import urlopen

import pytest

# Turn off import of modules that cnnot be installed in CI
sys.modules["indica.readers.st40reader"] = mock.MagicMock()
sys.modules["indica.readers.st40reader.ST40Reader"] = mock.MagicMock()
sys.modules["indica.writers.bda_tree"] = mock.Mock()

OPENADAS_URL = "https://open.adas.ac.uk/"

# Errors meaning the remote server/network is unavailable, not that the code is wrong
NETWORK_ERRORS = (URLError, socket.timeout, ConnectionError)


def _is_network_failure(exc: BaseException) -> bool:
    if isinstance(exc, HTTPError):
        return exc.code >= 500
    return isinstance(exc, NETWORK_ERRORS)


def _check_network_connectivity(url: str = OPENADAS_URL, timeout: float = 5.0):
    """Return (available, reason) after querying the OpenADAS server itself."""
    try:
        with urlopen(Request(url, method="HEAD"), timeout=timeout):
            pass
    except HTTPError as e:
        if e.code >= 500:
            return False, f"{url} returned HTTP {e.code}"
    except NETWORK_ERRORS as e:
        return False, f"{url} unreachable: {e}"
    return True, ""


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "network: mark test as requiring network access")


# Network required to read OpenADAS files
# Tests will fail if site not online or SSL certificates not up to date
def pytest_collection_modifyitems(config, items):
    """Skip network tests if OpenADAS is unavailable or --skip-network flag is set."""
    network_items = [item for item in items if "network" in item.keywords]
    if not network_items:
        return

    if config.getoption("--skip-network", default=False):
        reason = "Network tests skipped"
    else:
        available, reason = _check_network_connectivity()
        if available:
            return
        reason = f"Network unavailable: {reason}"

    for item in network_items:
        item.add_marker(pytest.mark.skip(reason=reason))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Turn server-side/network failures during network tests into skips."""
    outcome = yield
    report = outcome.get_result()
    if (
        call.excinfo is not None
        and "network" in item.keywords
        and _is_network_failure(call.excinfo.value)
    ):
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path),
            item.location[1] or 0,
            f"Skipped: network failure ({call.excinfo.value!r})",
        )


def pytest_addoption(parser):
    """Add custom command-line options."""
    parser.addoption(
        "--skip-network",
        action="store_true",
        default=False,
        help="Skip tests that require network access",
    )
