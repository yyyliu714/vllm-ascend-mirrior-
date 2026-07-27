# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the host-argument validation functions in
``examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py``.
"""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = REPO_ROOT / "examples" / "disaggregated_prefill_v1" / "load_balance_proxy_layerwise_server_example.py"
MODULE_NAME = "load_balance_proxy_layerwise_server_example"

spec = importlib.util.spec_from_file_location(MODULE_NAME, str(EXAMPLE_PATH))
assert spec and spec.loader
_proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_proxy)

validate_host = lambda host, index=0: _proxy._validate_host(host, "--test-hosts", index)
validate_hosts = _proxy._validate_hosts

# -- tests --------------------------------------------------------------


class TestValidateHost:
    """Unit tests for ``validate_host``."""

    # ---- valid inputs (must not raise) --------------------------------

    @pytest.mark.parametrize(
        "host",
        [
            # IPv4
            "127.0.0.1",
            "192.168.1.1",
            "0.0.0.0",
            "255.255.255.255",
            # IPv6
            "::1",
            "2001:db8::1",
            "fe80::1%lo0",
            "::ffff:192.0.2.1",
            # Plain hostnames
            "localhost",
            "my-server",
            "a",
            "a" * 63,  # max label length
            # Multi-label hostnames
            "foo.example.com",
            "my-host.example.com",
            "a.b.c.d",
            ("a" * 63) + "." + ("b" * 63),  # max label length per label
        ],
    )
    def test_valid_hosts(self, host):
        """Valid IPs and hostnames must not raise."""
        validate_host(host)

    # ---- invalid: empty ----------------------------------------------

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="valid IP or hostname"):
            validate_host("")

    # ---- invalid: concatenated IPs (heuristic) -----------------------

    @pytest.mark.parametrize(
        "host",
        [
            # Classic missing-space typo: 192.0.0.3\ + newline + 192.0.0.3
            "192.0.0.3192.0.0.3",
            "10.0.0.110.0.0.2",
            "192.168.1.1192.168.1.2",
            # all-numeric non-IP labels
            "1.2.3.4.5",
            "10.20.30.40.50.60",
        ],
    )
    def test_rejects_concatenated_ips(self, host):
        with pytest.raises(ValueError, match="concatenated IP"):
            validate_host(host)


class TestValidateHosts:
    """Unit tests for ``validate_hosts`` (batch helper)."""

    def test_all_valid(self):
        validate_hosts(["127.0.0.1", "localhost", "::1"], "--my-hosts")

    def test_first_invalid_raises(self):
        with pytest.raises(ValueError) as exc:
            validate_hosts(["1.2.3.4.5", "192.0.0.3192.0.0.3"], "--my-hosts")
        # Must report index 0, not index 1
        assert "[0]" in str(exc.value)
        assert "1.2.3.4.5" in str(exc.value)

    def test_second_invalid_raises(self):
        with pytest.raises(ValueError) as exc:
            validate_hosts(["localhost", "192.0.0.3192.0.0.3"], "--my-hosts")
        assert "[1]" in str(exc.value)
        assert "192.0.0.3192.0.0.3" in str(exc.value)

    def test_arg_name_in_error(self):
        with pytest.raises(ValueError, match="--decoder-hosts"):
            validate_hosts(["192.0.0.3192.0.0.3"], "--decoder-hosts")


class TestEndToEndShellEscapingScenarios:
    """Scenarios that mirror real-world shell-escaping typos."""

    def test_symmetric_typo_passes_length_check(self):
        """When BOTH hosts and ports have the same concatenation bug,
        the length check (len(hosts)==len(ports)) passes, so the
        malformed values would reach runtime.  Our validation must
        catch this."""

        # Simulates shell behaviour:
        #   192.0.0.3\          <-- missing space before backslash
        #   192.0.0.3  \
        #   192.0.0.4\
        #   192.0.0.4  \
        #   → ['192.0.0.3192.0.0.3', '192.0.0.4192.0.0.4']
        hosts = ["192.0.0.3192.0.0.3", "192.0.0.4192.0.0.4"]

        with pytest.raises(ValueError, match="concatenated IP"):
            validate_hosts(hosts, "--decoder-hosts")

    def test_mixed_valid_and_invalid_ips(self):
        """Regression: a mix of valid and invalid hosts should still
        catch the invalid ones."""
        hosts = [
            "192.0.0.1",
            "192.0.0.2",
            "192.0.0.3192.0.0.3",  # concatenated
            "192.0.0.4",
        ]
        with pytest.raises(ValueError, match="concatenated IP"):
            validate_hosts(hosts, "--decoder-hosts")
