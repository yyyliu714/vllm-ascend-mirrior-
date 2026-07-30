#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Dump lifecycle phase (explicit FSM view over Dumper flags)."""

from __future__ import annotations

from enum import Enum


class DumpPhase(str, Enum):
    """Coarse dump arming / activation phase.

    Fine-grained forward gating still uses ``_dump_needs_forward`` /
    ``_dump_forward_seen`` inside ``Dumper``.
    """

    IDLE = "idle"
    PENDING = "pending"
    ACTIVE = "active"
