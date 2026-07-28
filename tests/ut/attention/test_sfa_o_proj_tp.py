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
#
import sys
import unittest
from unittest.mock import MagicMock

import torch

if "torch_npu._inductor" not in sys.modules:
    sys.modules["torch_npu._inductor"] = MagicMock()

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.quantization.tp_weight_switch import (
    TPWeightGatherSpec,
    TPWeightSwitchMixin,
)


class _OProjLinearMethod(TPWeightSwitchMixin):
    supports_tp_weight_switch = True
    tp_weight_gather_specs = (
        TPWeightGatherSpec("weight"),
        TPWeightGatherSpec("weight_scale"),
    )


class _UnsupportedOProjLinearMethod(TPWeightSwitchMixin):
    pass


class TestAscendSFAOProjTPParams(unittest.TestCase):
    class _OProj(torch.nn.Module):
        def __init__(self, linear_method):
            super().__init__()
            self.input_size = 8
            self.input_size_per_partition = 4
            self.output_size = 3
            self.output_size_per_partition = 3
            self.weight = torch.nn.Parameter(torch.randn(4, 3), requires_grad=False)
            self.weight_scale = torch.nn.Parameter(torch.randn(2, 3), requires_grad=False)
            self.quant_method = linear_method

    def setUp(self):
        AscendSFAImpl.o_proj_full_pools.clear()

    def _make_impl(self, linear_method=None):
        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.tp_size = 2
        impl.o_proj = self._OProj(linear_method or _OProjLinearMethod())
        impl._o_proj_tp_weight_switch_enabled = False
        impl.o_proj_tp_weight_state = None
        return impl

    def test_enable_o_proj_switch_uses_mixin_state_and_is_idempotent(self):
        impl = self._make_impl()
        original_weight_ptr = impl.o_proj.weight.data_ptr()
        original_scale_ptr = impl.o_proj.weight_scale.data_ptr()

        impl._enable_o_proj_tp_full_weight_switch()

        state = impl.o_proj_tp_weight_state
        self.assertTrue(impl._o_proj_tp_weight_switch_enabled)
        self.assertEqual(state.gather_parts["weight"].tp_tensor.data_ptr(), original_weight_ptr)
        self.assertEqual(state.gather_parts["weight_scale"].tp_tensor.data_ptr(), original_scale_ptr)
        self.assertEqual(state.gather_parts["weight"].full_tensor.shape, (8, 3))
        self.assertEqual(state.gather_parts["weight_scale"].full_tensor.shape, (4, 3))
        self.assertEqual(len(AscendSFAImpl.o_proj_full_pools), 2)

        impl._enable_o_proj_tp_full_weight_switch()
        self.assertIs(impl.o_proj_tp_weight_state, state)

    def test_o_proj_full_weight_forward_restores_tp_storage(self):
        impl = self._make_impl()
        impl._enable_o_proj_tp_full_weight_switch()
        state = impl.o_proj_tp_weight_state
        original_weight_ptr = impl.o_proj.weight.data_ptr()
        original_scale_ptr = impl.o_proj.weight_scale.data_ptr()
        full_weight_ptr = state.gather_parts["weight"].full_tensor.data_ptr()
        full_scale_ptr = state.gather_parts["weight_scale"].full_tensor.data_ptr()

        def _apply_with_full_weight(_attn_output):
            self.assertEqual(impl.o_proj.weight.data_ptr(), full_weight_ptr)
            self.assertEqual(impl.o_proj.weight_scale.data_ptr(), full_scale_ptr)
            return torch.ones(2, 3)

        impl._apply_o_proj_full_weight = MagicMock(side_effect=_apply_with_full_weight)

        output, require_o_proj_forward = impl._handle_o_proj_weight_switch_and_forward(
            attn_output=torch.randn(2, 8),
            output=torch.empty(2, 3),
            should_shard_weight=True,
        )

        self.assertEqual(impl.o_proj.weight.data_ptr(), original_weight_ptr)
        self.assertEqual(impl.o_proj.weight_scale.data_ptr(), original_scale_ptr)
        self.assertFalse(require_o_proj_forward)
        self.assertTrue(torch.equal(output, torch.ones(2, 3)))

    def test_enable_o_proj_switch_rejects_unsupported_method(self):
        impl = self._make_impl(_UnsupportedOProjLinearMethod())

        with self.assertRaisesRegex(RuntimeError, "TP weight-switch capable"):
            impl._enable_o_proj_tp_full_weight_switch()
