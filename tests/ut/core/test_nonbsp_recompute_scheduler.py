# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock

import vllm_ascend.core.recompute_scheduler as recompute_scheduler_module
from tests.ut.kv_offload.utils import (
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm_ascend.core.nonbsp_policy import NonBSPPolicyMixin
from vllm_ascend.core.recompute_scheduler import (
    AsyncNonBSPRecomputeScheduler,
    NonBSPRecomputeScheduler,
)


def _create_nonbsp_recompute_scheduler():
    vllm_config = create_vllm_config()
    vllm_config.kv_transfer_config = None
    vllm_config.additional_config = {
        "scheduler_config": {
            "nonbsp_config": {
                "enabled": True,
            }
        }
    }
    return create_scheduler(
        vllm_config,
        scheduler_cls=NonBSPRecomputeScheduler,
    )


def test_nonbsp_recompute_schedulers_use_policy_mixin():
    assert issubclass(NonBSPRecomputeScheduler, NonBSPPolicyMixin)
    assert issubclass(AsyncNonBSPRecomputeScheduler, NonBSPPolicyMixin)
    assert (
        NonBSPRecomputeScheduler._apply_load_balance_modifications
        is NonBSPPolicyMixin._apply_load_balance_modifications
    )
    assert AsyncNonBSPRecomputeScheduler._can_admit_waiting_request is NonBSPPolicyMixin._can_admit_waiting_request


def test_nonbsp_recompute_invokes_policy_hooks():
    scheduler = _create_nonbsp_recompute_scheduler()
    request = create_request(request_id=1)
    scheduler.add_request(request)
    scheduler._apply_load_balance_modifications = MagicMock()
    scheduler._can_admit_waiting_request = MagicMock(return_value=False)

    scheduler_output = scheduler.schedule()

    scheduler._apply_load_balance_modifications.assert_called_once_with()
    scheduler._can_admit_waiting_request.assert_called_once_with(request)
    assert request in scheduler.skipped_waiting
    assert request not in scheduler.running
    assert request.request_id not in scheduler_output.num_scheduled_tokens


def test_nonbsp_recompute_emits_scheduler_diagnostics(monkeypatch):
    scheduler = _create_nonbsp_recompute_scheduler()
    summaries = []
    monkeypatch.setattr(
        recompute_scheduler_module,
        "diagnostics_enabled",
        lambda _config: True,
    )
    monkeypatch.setattr(
        recompute_scheduler_module,
        "print_scheduler_summary",
        lambda *args: summaries.append(args),
    )

    scheduler.schedule()

    assert len(summaries) == 1
