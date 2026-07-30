import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()


@torch.inference_mode()
def test_npu_swiglu_group_quant_glu_parameters():
    torch.manual_seed(0)
    x = torch.randn((4, 256), dtype=torch.bfloat16, device="npu")
    clamp_value = 7.0
    glu_alpha = 1.702
    glu_bias = 1.0

    expected = torch.ops.npu.npu_clipped_swiglu(
        x,
        dim=-1,
        alpha=glu_alpha,
        limit=clamp_value,
        bias=glu_bias,
        interleaved=False,
    )
    _, _, actual = torch.ops._C_ascend.npu_swiglu_group_quant(
        x,
        topk_weight=None,
        group_index=None,
        dst_type=torch.float8_e4m3fn,
        quant_mode=2,
        output_origin=True,
        clamp_value=clamp_value,
        glu_alpha=glu_alpha,
        glu_bias=glu_bias,
    )

    torch.testing.assert_close(actual, expected)
