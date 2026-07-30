# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
from pathlib import Path


PROXY_PATH = (
    Path(__file__).parents[3]
    / "examples"
    / "disaggregated_prefill_v1"
    / "load_balance_proxy_server_example.py"
)
MODULE_NAME = "load_balance_proxy_server_example"


def load_proxy_module():
    spec = importlib.util.spec_from_file_location(MODULE_NAME, PROXY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def test_request_dump_start_stop_and_restart(tmp_path):
    proxy = load_proxy_module()
    scheduler = proxy.SharedProxyScheduler([], [])
    output_file = tmp_path / "requests.jsonl"

    assert not scheduler.dump_request("/completions", {"prompt": "before"})
    assert scheduler.start_request_dump(str(output_file))["status"] == "started"
    assert scheduler.dump_request("/completions", {"prompt": "你好"})

    stopped = scheduler.stop_request_dump()
    assert stopped["status"] == "stopped"
    assert stopped["dumped_request_num"] == 1
    assert not scheduler.dump_request("/completions", {"prompt": "after"})

    assert scheduler.start_request_dump(str(output_file))["status"] == "started"
    assert scheduler.dump_request("/chat/completions", {"messages": []})
    scheduler.stop_request_dump()

    records = [json.loads(line) for line in output_file.read_text(encoding="utf-8").splitlines()]
    assert [record["endpoint"] for record in records] == ["/completions", "/chat/completions"]
    assert records[0]["request"] == {"prompt": "你好"}


def test_request_dump_start_and_stop_are_idempotent(tmp_path):
    proxy = load_proxy_module()
    scheduler = proxy.SharedProxyScheduler([], [])
    output_file = tmp_path / "requests.jsonl"

    first_start = scheduler.start_request_dump(str(output_file))
    second_start = scheduler.start_request_dump(str(tmp_path / "ignored.jsonl"))
    assert first_start["status"] == "started"
    assert second_start["status"] == "already_started"
    assert second_start["output_file"] == str(output_file.resolve())

    assert scheduler.stop_request_dump()["status"] == "stopped"
    assert scheduler.stop_request_dump()["status"] == "already_stopped"
