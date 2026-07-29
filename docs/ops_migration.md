# DeepSeek-V4 算子解耦迁移总结

> 本文档记录 vllm-ascend 中 DeepSeek-V4 调用链上所有 `torch.ops._C_ascend.*` 算子迁移到外部 CANN 仓库或替代方案的情况。
> 后续如有新改动，请同步更新本文档。

---

## 1. 背景

将 vllm-ascend 中 DeepSeek-V4 调用链上的所有 `_C_ascend` 算子替换为 CANN 仓库提供的算子。仅修改 vllm-ascend，不修改 CANN 仓库。csrc 不清理。目标平台 A5 (Ascend 910C)，兼容 A3 (Ascend 910B)。

**算子来源优先级**：ops-transformer > cann-recipes-infer > torch_npu 原生 > vllm-ascend csrc（保留）。

**同名算子覆盖原则**：同一个 aclnn 算子如果在 vllm-ascend、cann-recipes-infer 或 ops-transformer 的 `.run`/SO 中同名注册，运行时会优先命中 vllm-ascend 已安装的实现。因此迁移方案不仅要修改 Python 调用命名空间，还必须同步调整 `csrc/build_aclnn.sh` 编译列表，避免 vllm-ascend SO 覆盖外部实现。

**V4 调用链**：
```
AscendDeepseekV4ForCausalLM
  → DeepseekV2DecoderLayer
    ├── DeepseekV4Attention → AscendDeepseekSparseAttention (ops/dsa.py)
    │     → AscendDSAImpl (attention/dsa_v1.py) 或 AscendDSACPImpl (dsa_cp.py)
    ├── DeepseekV4MoE → FusedMoE → AscendMoERunner
    │     → select_experts (experts_selector.py) / fused_experts (moe_comm_method.py)
    │     → unified_apply_mlp (moe_mlp.py)
    └── RMSNorm (layernorm.py)
```

---

## 2. 已迁移的算子

| # | 算子 | 原 `_C_ascend` | 迁移到 | 调用文件 | 签名调整 |
|---|------|---------------|--------|---------|---------|
| 1 | inplace_partial_rotary_mul | `inplace_partial_rotary_mul` | `cann_ops_transformer.inplace_partial_rotary_mul` | dsa_v1.py, dsa_cp.py (13处) | 无 |
| 2 | compressor | `compressor` | `cann_ops_transformer.compressor` (12参) + Python `npu_rms_norm` + `inplace_partial_rotary_mul` | device_op.py, dsa_v1.py (4处), dsa_cp.py (2处) | 拆融合：去掉 norm_weight/rope_sin/rope_cos/norm_eps/rotary_mode/rope_head_dim；cmp_ratio 改 positional；Python 层补 RMSNorm+RoPE；A3/A5 统一 |
| 3 | npu_quant_lightning_indexer | `npu_vllm_quant_lightning_indexer` | `custom.npu_quant_lightning_indexer` | dsa_v1.py, dsa_cp.py (4处) | 多可选参数 |
| 4 | npu_quant_lightning_indexer_metadata | `npu_vllm_quant_lightning_indexer_metadata` | `custom.npu_quant_lightning_indexer_metadata` | dsa_v1.py, dsa_cp.py (3处) | device 默认值差异 |
| 5 | npu_rms_norm_dynamic_quant | `npu_rms_norm_dynamic_quant` | `custom.npu_rms_norm_dynamic_quant` | dsa_v1.py, dsa_cp.py (4处) | 无 |
| 6 | npu_sparse_attn_sharedkv | `npu_sparse_attn_sharedkv` | `custom.npu_sparse_attn_sharedkv` | device_op.py (BaseAdaptor) | 默认值差异，显式传参 |
| 7 | npu_sparse_attn_sharedkv_metadata | 同上 | `custom.npu_sparse_attn_sharedkv_metadata` | device_op.py (BaseAdaptor) | 同上 |
| 8 | npu_kv_quant_sparse_attn_sharedkv | `npu_kv_quant_sparse_attn_sharedkv` | `custom.npu_kv_quant_sparse_attn_sharedkv` | device_op.py (A5Adaptor) | A5 路径需与 `kv_compress_epilog` 配套 |
| 9 | npu_kv_quant_sparse_attn_sharedkv_metadata | 同上 | `custom.npu_kv_quant_sparse_attn_sharedkv_metadata` | device_op.py (A5Adaptor) | 同上 |
| 10 | scatter_nd_update_asc | `npu_scatter_nd_update_v2` | `torch_npu.npu_scatter_nd_update_` | device_op.py (BaseAdaptor, 7处) | 纯改名；保留 `[:x_flat.shape[0]]` 截取逻辑 |
| 11 | kv_compress_epilog | `kv_compress_epilog` | `cann_ops_transformer.kv_compress_epilog` | device_op.py (A5Adaptor) | `quant_mode="fp8_bf16"`；cache 保持 4D（tiling 要求 4D `[blockNum, blockSize, 1, headDim]`） |
| 12 | indexer_compress_epilog_v2 | `indexer_compress_epilog_v2` | `cann_ops_transformer.indexer_quant_cache` | device_op.py (A5Adaptor, 3处) | `cache_scale` 必须 float32；cache/cache_scale 保持 4D（`ValidateCache4D`）；参数名 `indexer_full_cache`→`indexer_scale_cache` |
| 13 | npu_hc_pre | `npu_hc_pre_v2` | `cann_ops_transformer.mhc_pre_sinkhorn` | deepseek_v4.py (1处) | 参数改名+顺序交换；输入 unsqueeze 3D→4D；返回 8 元组取前 3；comb `unflatten`+`squeeze` |
| 14 | npu_hc_post | `npu_hc_post` | `cann_ops_transformer.mhc_post` | deepseek_v4.py (1处) | 参数顺序重排 `(x,residual,post,comb)`→`(residual,comb,x,post)`；去掉 unsqueeze/squeeze |
| 15 | moe_gating_top_k_hash | `moe_gating_top_k_hash` | `custom.npu_moe_gating_top_k` | experts_selector.py (1处) | hash 路径保留 `custom`（torch_npu 不支持 `input_ids`/`tid2eid`） |
| 16 | moe_gating_top_k (非hash) | `moe_gating_top_k` | `torch_npu.npu_moe_gating_top_k` | device_op.py (BaseAdaptor, 1处) | 去掉 `input_ids`/`tid2eid` |
| 17 | npu_moe_init_routing_custom | `npu_moe_init_routing_custom` | `torch_npu.npu_moe_init_routing_v2` | device_op.py (BaseAdaptor, 1处) | 纯改名 |
| 18 | npu_swiglu_group_quant | `npu_swiglu_group_quant` | `custom.npu_swiglu_group_quant` | device_op.py, fused_moe.py, fused_moe_0_23_0.py (3处) | `quant_mode=2`→`1`(MX_QUANT)；`round_scale=True` |
| 19 | npu_dequant_swiglu_quant | `npu_dequant_swiglu_quant` | `torch_npu.npu_dequant_swiglu_quant` | fused_moe.py, fused_moe_0_23_0.py, moe_mlp.py (3处) | 去掉 `bias`/`quant_offset`；条件传参：无 limit 时 `swiglu_mode=0`（默认不钳位），有 limit 时共享专家 `swiglu_mode=2`，路由专家 `swiglu_mode=1` |
| 20 | dispatch_ffn_combine | `dispatch_ffn_combine` | `super().fused_experts()` (基类非融合路径) | moe_comm_method.py (1处) | 分解为 dispatch + 3阶段 FFN + combine |
| 21 | dispatch_gmm_combine_decode | `dispatch_gmm_combine_decode` | `super().fused_experts()` (基类非融合路径) | moe_comm_method.py (1处) | 同上 |
| 22 | npu_add_rms_norm_bias | `npu_add_rms_norm_bias` | `torch_npu.npu_add_rms_norm` + `x.add_(bias)` | layernorm.py (2处) | bias 不再融合但功能等价 |

---

## 3. 待迁移的算子

### 3.1 compressor_metadata（保留 `_C_ascend`，graph capture 不兼容）

| 算子 | 调用文件 | 原因 |
|------|---------|------|
| compressor_metadata | dsa_v1.py (6处), dsa_cp.py (2处) | Python 预计算在 metadata build 阶段执行，结果被冻结为常量。graph replay 时 `start_pos` 已更新但预计算结果未更新，导致首 token 正确后续 token 精度错误。必须作为 graph node 在 forward 路径执行 |

### 3.2 GMM 模块（保留 `_C_ascend`，有可行方案）

| 算子 | 调用文件 | 原因 |
|------|---------|------|
| grouped_matmul_swiglu_quant_weight_nz | device_op.py (1处) | ops-transformer 有 aclnn 源码但无 torch binding；vllm-ascend 版多 `swiglu_limit` 参数 |
| grouped_matmul_swiglu_quant_weight_nz_tensor_list | moe_mlp.py (2处) | vllm-ascend 独有，无外部对应 |
| grouped_matmul_swiglu_quant_v2 | moe_mlp.py (1处) | ops-transformer 有 aclnn 源码但无 torch binding；vllm-ascend 版多 `swigluLimit` 参数 |

**可行方案**：gmm1 不传 scale、`output_dtype=int32` → `npu_dequant_swiglu_quant` 反量化+swiglu+quant → gmm2 传 scale+per_token_scale、`output_dtype=bf16`。A5 路径不受影响（用 `torch_npu.npu_grouped_matmul_swiglu_quant_v2`）。

### 3.3 第三组 HARD（有方案，待实现）

#### quant_lightning_indexer V1→V2

| 算子 | 当前来源 | 迁移到 | 调用文件 |
|------|---------|--------|---------|
| quant_lightning_indexer + metadata | `custom.npu_quant_lightning_indexer` (V1) | `cann_ops_transformer.quant_lightning_indexer` (V2) | dsa_v1.py (5处), dsa_cp.py (2处) |

**方案**：切换到 V2，`layout_k` 从 `PA_BSND` 改为 `PA_BBND`。
- 参数改名：`actual_seq_lengths_query`→`cu_seqlens_q`（累加 `[B+1]`），`actual_seq_lengths_key`→`seqused_k`（值变为 `seq_lens // cmp_ratio`），`sparse_count`→`topk`，`sparse_mode`→`mask_mode`
- 新增参数：`cmp_residual_k`（`seq_lens % cmp_ratio`），`seqused_q`
- 删除参数：`query_quant_mode`、`key_quant_mode`、`pre_tokens`、`next_tokens`、`device`
- `quant_mode` 按 arch 锁定：A5=1(FP8)，A3=2(INT8)，禁止 0
- KV cache 物理布局不变——`PA_BSND` 和 `PA_BBND` 物理 shape 相同，只是 tiling 标志不同

#### sparse_attn_sharedkv → sparse_flash_mla

| 算子 | 当前来源 | 迁移到 | 调用文件 |
|------|---------|--------|---------|
| sparse_attn_sharedkv + metadata | `custom.npu_sparse_attn_sharedkv` (非A5)，`custom.npu_kv_quant_sparse_attn_sharedkv` (A5) | `cann_ops_transformer.sparse_flash_mla` (非A5)，`cann_ops_transformer.mixed_quant_sparse_flash_mla` (A5) | dsa_v1.py (9处), dsa_cp.py (6处), device_op.py (7个 selector 方法) |

**方案**：
- 参数改名：`seqused_kv`→`seqused_ori_kv`，`max_seqlen_kv`→`max_seqlen_ori_kv`+`max_seqlen_cmp_kv`
- 新增参数：`seqused_cmp_kv`（`seqused_kv // cmp_ratio`），`cmp_residual_kv`（`seqused_kv % cmp_ratio`），`topk_value_mode`
- A5: `kv_quant_mode`→`quant_mode`（keyword），删除 `tile_size`
- metadata: 删除 `device` 参数（自动推断）
- A5 op 选择从"按设备类型"改为"按 kv_cache_quant_mode"
- `layout_kv` 从 `PA_ND` 改为 `PA_BBND`（需验证）

---

## 4. 修改的文件列表

| 文件 | 改动内容 |
|------|---------|
| `vllm_ascend/ops/__init__.py` | 添加 `import custom_ops`（注册 `torch.ops.custom.*`） |
| `vllm_ascend/attention/dsa_v1.py` | inplace_partial_rotary_mul→cann_ops_transformer；compressor→cann_ops_transformer (拆 norm/rope)；rms_norm_dynamic_quant/quant_lightning_indexer→custom；compressor_metadata 保留 `_C_ascend` |
| `vllm_ascend/attention/context_parallel/dsa_cp.py` | 同上 |
| `vllm_ascend/models/deepseek_v4.py` | mhc_pre_sinkhorn/mhc_post→cann_ops_transformer |
| `vllm_ascend/device/device_op.py` | compressor→cann_ops_transformer；kv_compress_epilog/indexer_quant_cache→cann_ops_transformer；sparse_attn_sharedkv/scatter_nd_update→custom/torch_npu；moe_gating_top_k/moe_init_routing→torch_npu；swiglu_group_quant→custom |
| `vllm_ascend/ops/fused_moe/experts_selector.py` | moe_gating_top_k_hash→custom |
| `vllm_ascend/ops/fused_moe/fused_moe.py` | swiglu_group_quant→custom；dequant_swiglu_quant→torch_npu |
| `vllm_ascend/ops/fused_moe/fused_moe_0_23_0.py` | 同上 |
| `vllm_ascend/ops/fused_moe/moe_mlp.py` | dequant_swiglu_quant→torch_npu（GMM 3 阶段分解已回退） |
| `vllm_ascend/ops/fused_moe/moe_comm_method.py` | dispatch_ffn_combine/dispatch_gmm_combine_decode→基类非融合路径 |
| `vllm_ascend/ops/layernorm.py` | npu_add_rms_norm_bias→torch_npu.npu_add_rms_norm + bias add |
| `csrc/build_aclnn.sh` | A3 编译列表移除已迁移算子（保留 22 个）；A5 编译列表移除已迁移算子（保留 6 个） |

---

## 5. 汇总

### 5.1 算子迁移统计

| 状态 | 数量 | 算子 |
|------|:---:|------|
| **已迁移到 ops-transformer** | 6 | inplace_partial_rotary_mul, kv_compress_epilog, indexer_quant_cache, mhc_pre_sinkhorn, mhc_post, compressor |
| **已迁移到 torch_npu 原生** | 5 | npu_add_rms_norm, scatter_nd_update_, moe_init_routing_v2, moe_gating_top_k(非hash), dequant_swiglu_quant |
| **保留 cann-recipes** | 5 | moe_gating_top_k_hash, rms_norm_dynamic_quant, swiglu_group_quant, sparse_attn_sharedkv+metadata, kv_quant_sparse_attn_sharedkv+metadata |
| **已迁移到基类非融合路径** | 2 | dispatch_ffn_combine, dispatch_gmm_combine_decode |
| **暂未迁移（graph capture 不兼容）** | 1 | compressor_metadata |
| **暂未迁移（GMM 模块，有可行方案）** | 3 | grouped_matmul_swiglu_quant_weight_nz, _tensor_list, _v2 |
| **待迁移（HARD，有方案）** | 2 | quant_lightning_indexer V1→V2, sparse_attn_sharedkv→sparse_flash_mla |
| **合计** | 24 | |

### 5.2 命名空间分布

| 命名空间 | 算子数 |
|---------|:---:|
| `torch.ops.cann_ops_transformer.*` | 6 |
| `torch_npu.npu_*` | 5 |
| `torch.ops.custom.*` | 5 |
| 基类非融合路径 | 2 |
| `torch.ops._C_ascend.*`（暂未迁移） | 4 |

### 5.3 V4 路径上 `_C_ascend` 残留

V4 DSA + MoE 调用链上有 **4 个 `_C_ascend` 算子**未迁移：`compressor_metadata`（graph capture 不兼容）+ GMM 模块 3 个（有可行方案待实现）。

### 5.4 关键技术决策

| 决策 | 原因 |
|------|------|
| 同名算子需同步调整编译列表 | `.run`/SO 中同名 aclnn 算子会优先命中 vllm-ascend 实现，需移除避免覆盖 |
| compressor_metadata 保留 `_C_ascend` | Python 预计算与 graph capture/replay 不兼容，必须作为 graph node 在 forward 路径执行 |
| compressor 拆融合 norm/rope | ops-transformer 版 12 参不含 RMSNorm+RoPE，Python 层用 `npu_rms_norm` + `inplace_partial_rotary_mul` 补偿 |
| GMM 模块暂未迁移 | A3 上 `npu_grouped_matmul` A8W8 dtype 不兼容，有可行方案待实现 |
| swiglu_group_quant/rms_norm_dynamic_quant 暂留 cann-recipes | ops-nn 版本不配套，后续处理 |
| dequant_swiglu_quant 条件传参 | 无 `swiglu_limit` 时用默认 `swiglu_mode=0`（不钳位），避免 `clamp_limit=-1.0` 导致输出错误 |

---

## 6. 算子编译

> 仅编译 vllm-ascend V4 路径实际用到的算子，减少编译时间。

### 6.1 ops-transformer 编译（.run 包 + whl 包）

**用到的算子（6 个，A3/A5 统一）：**

```
inplace_partial_rotary_mul,kv_compress_epilog,indexer_quant_cache,mhc_pre_sinkhorn,mhc_post,compressor
```

**A3 (ascend910_93)：**

```bash
cd ops-transformer

# 编译 .run 包（仅上述 6 个算子）
bash build.sh --pkg --soc=ascend910_93 \
  --ops=inplace_partial_rotary_mul,kv_compress_epilog,indexer_quant_cache,mhc_pre_sinkhorn,mhc_post,compressor

# 安装 .run 包
./build_out/cann-ops-transformer-custom_linux-*.run

# 编译并安装 whl 包（torch_extension，JIT 编译 C++ binding）
cd torch_extension
python3 -m build --wheel -n
pip3 install dist/*.whl --force-reinstall --no-deps
```

**A5 (ascend950)：**

```bash
cd ops-transformer

# 编译 .run 包
bash build.sh --pkg --soc=ascend950 \
  --ops=inplace_partial_rotary_mul,kv_compress_epilog,indexer_quant_cache,mhc_pre_sinkhorn,mhc_post,compressor

# 安装 .run 包
./build_out/cann-ops-transformer-custom_linux-*.run

# 编译并安装 whl 包
cd torch_extension
python3 -m build --wheel -n
pip3 install dist/*.whl --force-reinstall --no-deps
```

> - `.run` 包提供 aclnn API（AscendC 内核），安装到 `$ASCEND_HOME_PATH/opp/vendors/`
> - whl 包提供 torch Python binding（JIT 编译），通过 `import cann_ops_transformer` 注册 `torch.ops.cann_ops_transformer.*` 命名空间
> - `--ops` 参数指定算子目录名，多个用英文逗号分隔

### 6.2 ops-nn 编译

> **暂不需要**。`swiglu_group_quant` 和 `rms_norm_dynamic_quant` 已回退到 cann-recipes，ops-nn 版本不配套，后续处理。

### 6.3 cann-recipes-infer 编译

V4 仍使用 cann-recipes 的算子（`moe_gating_top_k_hash`、`rms_norm_dynamic_quant`、`swiglu_group_quant`、`sparse_attn_sharedkv` 系列），需编译 cann-recipes：

```bash
cd cann-recipes-infer/ops/ascendc

# 编译 .run 包
bash build.sh -c ascend910_93   # A3
# 或
bash build.sh -c ascend950      # A5

# 安装 .run 包
bash CANN-custom_ops-*.run --install

# 编译并安装 whl 包
cd torch_ops_extension
pip3 install .
```

### 6.4 vllm-ascend 编译（csrc 保留算子）

csrc 仍需编译保留的 `_C_ascend` 算子（`compressor_metadata`、GMM 模块 3 个）：

```bash
COMPILE_CUSTOM_KERNELS=1 pip install -e .
```

`csrc/build_aclnn.sh` 已按 SOC 版本精简编译列表（A3 保留 22 个，A5 保留 6 个），仅编译无法迁移的算子。

### 6.5 编译顺序

1. ops-transformer .run + whl（提供 aclnn 内核 + Python binding）
2. cann-recipes-infer .run + whl
3. vllm-ascend csrc（保留算子）

---

## 7. 架构映射

| 标识 | 硬件 | 宏 |
|------|------|-----|
| arch22 | Ascend 910B (A3) | `__CCE_AICORE__ == 220` |
| arch35 | Ascend 910C (A5) | `__CCE_AICORE__ == 310` / `__DAV_C310__` |
| ascend950 | Ascend 910C (A5) | cann-recipes A5 编译目标 |
