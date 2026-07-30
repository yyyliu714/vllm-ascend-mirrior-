#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

from unittest.mock import MagicMock

import pytest

from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE


def test_register_additional_buffer_is_incremental():
    global_te = GlobalTE()
    global_te.transfer_engine = MagicMock()
    global_te.transfer_engine.register_memory.return_value = 0

    global_te.register_additional_buffer([100], [20])
    global_te.register_additional_buffer([100, 200], [20, 30])

    assert global_te.transfer_engine.register_memory.call_args_list == [
        ((100, 20),),
        ((200, 30),),
    ]


def test_register_additional_buffer_failure_can_be_retried():
    global_te = GlobalTE()
    global_te.transfer_engine = MagicMock()
    global_te.transfer_engine.register_memory.side_effect = [-1, 0]

    with pytest.raises(RuntimeError, match="ptr=100, size=20, ret=-1"):
        global_te.register_additional_buffer([100], [20])

    global_te.register_additional_buffer([100], [20])

    assert global_te.transfer_engine.register_memory.call_count == 2
