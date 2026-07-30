# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, cast

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.ascend_config import NonBSPConfig
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler as _SchedulerBase
else:
    _SchedulerBase = object


class NonBSPPolicyMixin(_SchedulerBase):
    """Provide NonBSP planning and request-lifecycle policy to a scheduler.

    Scheduler implementations remain responsible for invoking
    ``_apply_load_balance_modifications`` before scheduling running requests
    and ``_can_admit_waiting_request`` while traversing waiting requests.
    """

    running: list[Request]
    prefill_capacity_bound: bool
    connector_prefix_cache_stats: PrefixCacheStats | None
    finished_req_ids: set[str]
    reset_preempted_req_ids: set[str]

    def __init__(self, vllm_config: VllmConfig, *args, **kwargs) -> None:
        super().__init__(*args, vllm_config=vllm_config, **kwargs)

        additional_config = vllm_config.additional_config or {}
        scheduler_extension_config = additional_config.get("scheduler_config") or {}
        nonbsp_user_config = scheduler_extension_config.get("nonbsp_config") or {}
        self._enable_diagnostics = NonBSPConfig(nonbsp_user_config).enable_diagnostics
        self.modifications: dict | None = None
        self.lb_freeze: bool = False
        self._lb_paused_req_ids: set[str] = set()
        self._lb_kv_prefetch_enabled: bool = False
        self._lb_admission_candidates: list[Request] = []
        self._lb_admit_req_ids: set[str] | None = None

    def _waiting_requests_in_schedule_order(self) -> list[Request]:
        if self.policy == SchedulingPolicy.FCFS:
            return [*self.skipped_waiting, *self.waiting]

        waiting = list(self.waiting)
        skipped = list(self.skipped_waiting)
        ordered: list[Request] = []
        waiting_idx = skipped_idx = 0
        while waiting_idx < len(waiting) and skipped_idx < len(skipped):
            if waiting[waiting_idx] < skipped[skipped_idx]:
                ordered.append(waiting[waiting_idx])
                waiting_idx += 1
            else:
                ordered.append(skipped[skipped_idx])
                skipped_idx += 1
        ordered.extend(waiting[waiting_idx:])
        ordered.extend(skipped[skipped_idx:])
        return ordered

    def _refresh_blocked_waiting_requests(self) -> None:
        for request in list(self.skipped_waiting):
            if self._is_blocked_waiting_status(request.status):
                self._try_promote_blocked_waiting_request(request)

    def _run_lb_kv_prefetch(self) -> set[str]:
        if self.connector is None or not self._lb_kv_prefetch_enabled:
            return set()

        kv_prefetch_limit = 2 * self.max_num_running_reqs - len(self.running)
        kv_prefetch_count = 0
        kv_not_ready_req_ids: set[str] = set()
        requests_to_move: list[Request] = []
        for request in self._waiting_requests_in_schedule_order():
            if request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                continue
            if request.num_computed_tokens != 0:
                continue
            if kv_prefetch_count >= kv_prefetch_limit:
                kv_not_ready_req_ids.add(request.request_id)
                continue
            kv_prefetch_count += 1

            computed_result = self.kv_cache_manager.get_computed_blocks(request)
            if vllm_version_is("0.25.1"):
                new_computed_blocks, num_new_local_computed_tokens = cast(
                    tuple[KVCacheBlocks, int],
                    computed_result,
                )
            else:
                (
                    new_computed_blocks,
                    num_new_local_computed_tokens,
                    request.shared_prefix_boundary,
                ) = cast(
                    tuple[KVCacheBlocks, int, int],
                    computed_result,
                )
            ext_tokens, load_async = self.connector.get_num_new_matched_tokens(
                request,
                num_new_local_computed_tokens,
            )
            if ext_tokens is None:
                kv_not_ready_req_ids.add(request.request_id)
                continue
            if not load_async or not ext_tokens:
                continue

            new_blocks = self.kv_cache_manager.allocate_slots(
                request,
                0,
                num_new_computed_tokens=num_new_local_computed_tokens,
                new_computed_blocks=new_computed_blocks,
                num_lookahead_tokens=0,
                num_external_computed_tokens=ext_tokens,
                delay_cache_blocks=True,
                full_sequence_must_fit=self.scheduler_reserve_full_isl,
            )
            if new_blocks is None:
                kv_not_ready_req_ids.add(request.request_id)
                continue

            self.connector.update_state_after_alloc(
                request,
                self.kv_cache_manager.get_blocks(request.request_id),
                ext_tokens,
            )
            request.num_computed_tokens = num_new_local_computed_tokens + ext_tokens
            request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
            self._inflight_prefills.add(request)
            if request in self.waiting:
                requests_to_move.append(request)

        if requests_to_move:
            self.waiting.remove_requests(requests_to_move)
            for request in requests_to_move:
                self.skipped_waiting.add_request(request)
        return kv_not_ready_req_ids

    def prepare_nonbsp_step(self) -> list[Request]:
        """Prepare requests for the next cross-rank load-balancing decision."""
        self._refresh_blocked_waiting_requests()
        kv_not_ready_req_ids = self._run_lb_kv_prefetch()
        self._lb_admission_candidates = [
            request
            for request in self._waiting_requests_in_schedule_order()
            if request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            and request.request_id not in kv_not_ready_req_ids
        ]
        return self._lb_admission_candidates

    def _apply_load_balance_modifications(self) -> None:
        self._lb_admit_req_ids = None
        if self.modifications is None:
            self.lb_freeze = False
            return

        out_blks = self.modifications["out_blk"]
        in_blks = self.modifications["in_blk"]
        self.lb_freeze = self.modifications["freeze"]
        scheduled_timestamp = time.monotonic()
        block_size = self.block_size

        def req_blk_num(req: Request) -> int:
            return (len(req.all_token_ids) + block_size - 1) // block_size

        remaining_out = list(out_blks)
        for priority_filter in (
            lambda r: getattr(r, "lb_newly_added", False),
            lambda r: True,
        ):
            if not remaining_out:
                break
            for req in list(self.running):
                if not remaining_out:
                    break
                blk_num = req_blk_num(req)
                if blk_num in remaining_out and priority_filter(req):
                    remaining_out.remove(blk_num)
                    self.running.remove(req)
                    self._lb_pause_request(req, scheduled_timestamp)

        remaining_in = [] if self.lb_freeze else list(in_blks)
        admit_req_ids: set[str] = set()
        for req in self._lb_admission_candidates:
            if not remaining_in:
                break
            blk_num = req_blk_num(req)
            if blk_num in remaining_in:
                remaining_in.remove(blk_num)
                admit_req_ids.add(req.request_id)
        self._lb_admit_req_ids = admit_req_ids

    def _can_admit_waiting_request(self, request: Request) -> bool:
        return self._lb_admit_req_ids is None or request.request_id in self._lb_admit_req_ids

    def _preempt_request(self, request: Request, timestamp: float) -> None:
        self._lb_paused_req_ids.discard(request.request_id)
        super()._preempt_request(request, timestamp)

    def _lb_pause_request(self, request: Request, timestamp: float) -> None:
        """Pause a request for NonBSP load balancing without freeing KV."""
        assert request.status == RequestStatus.RUNNING, "Only running requests can be lb-paused"
        request.status = RequestStatus.PREEMPTED
        self._lb_paused_req_ids.add(request.request_id)
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)
        self.waiting.prepend_request(request)

    def _handle_stopped_request(self, request: Request) -> bool:
        was_preempted = request.status != RequestStatus.RUNNING
        finished = super()._handle_stopped_request(request)
        if was_preempted:
            self.skipped_waiting.remove_requests((request,))
        return finished

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        for req_id in scheduler_output.num_scheduled_tokens:
            self._lb_paused_req_ids.discard(req_id)

    def _free_request(
        self,
        request: Request,
        delay_free_blocks: bool = False,
    ) -> dict[str, Any] | None | tuple[dict[str, Any] | None, dict[str, Any] | None]:
        self._lb_paused_req_ids.discard(request.request_id)
        return super()._free_request(request, delay_free_blocks)
