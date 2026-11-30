# Copyright 2026 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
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

"""FineART-VLA: joint flow/text training and hierarchical language inference.

Derived from Physical Intelligence's pi0.5/openpi and LeRobot's PI05 implementation.
Original architecture and implementation: https://github.com/Physical-Intelligence/openpi

===============================================================================
模块总览：FineART-VLA 在 π0.5 之上扩展了什么
===============================================================================
继承关系（本文件只重写"关键训练 / 推理路径"，网络主干完全复用 π0.5）：

    FineARTVLAPytorch(PI05Pytorch)  —— 底层网络：PaliGemma(VLM) + Gemma Action Expert
    FineARTVLAPolicy(PI05Policy)    —— 上层策略：三种损失、文本生成、动作推理、优化器分组

    π0.5 的双专家结构在这里仍然存在，并没有被替换：
      * PaliGemma Config
          - SigLIP Vision Encoder（图像编码）
          - Gemma Language Transformer（语言建模）
      * Action Expert Config
          - Gemma Action Transformer（动作去噪 / Flow Matching）

    结论：FineART-VLA 没有额外引入一个独立 LLM；它复用同一个 PaliGemma，
    让 PaliGemma 同时承担"视觉语言理解"和"低层 Subtask 文本生成"两项职责。

---------------------------------------------------------------------------
1) 高层语言 -> 低层 Subtask（语言生成）
---------------------------------------------------------------------------
    Observation（多视角图像 + High-Level Language）
        -> PaliGemma（SigLIP + Gemma）
        -> 复用原有 lm_head 自回归预测 Subtask token
        -> Tokenizer 解码得到可读文本，例如 "Grasp the red block"
    对应代码入口：FineARTVLAPolicy.select_message() / generate_text()

---------------------------------------------------------------------------
2) 低层 Subtask -> 机器人动作（动作生成）
---------------------------------------------------------------------------
    [图像 + High-Level Language + Subtask] + Noisy Actions + Time
        -> PaliGemma Prefix（VLM 分支）与 Action Expert Suffix（Flow 分支）
           通过双专家联合 Attention 交互（两个专家参数独立，但可共享 K/V 可见性）
        -> action_out_proj -> Flow Matching 目标速度场 v_t
        -> 迭代去噪得到 Action Chunk
    对应代码入口：FineARTVLAPolicy.predict_action_chunk() -> model.sample_actions()

---------------------------------------------------------------------------
3) 联合训练：一次前向传播里同时算三种损失
---------------------------------------------------------------------------
    总损失： L = λ_flow * L_Flow + λ_text * L_TextCE + λ_fast * L_FASTCE

    | 损失            | 监督对象               | 主要训练对象                    |
    | --------------- | ---------------------- | ------------------------------- |
    | flow_loss       | 连续动作轨迹（速度场） | Action Expert + 动作投影头      |
    | text_loss       | Subtask 等文本标签     | PaliGemma（经共享 lm_head）     |
    | fast_action_loss| FAST 离散动作 token    | PaliGemma（同一 lm_head）       |

    关键设计：当 Flow 与 Text CE 同时启用时，代码不会跑两遍完整 Transformer，
    而是共享一次 Prefix 编码 + 一次联合 Transformer Forward（见
    _compute_all_losses_fused / _embed_supervised_prefix），这是本文件的性能核心。

---------------------------------------------------------------------------
4) Subtask 是如何进入 Action Expert 的？
---------------------------------------------------------------------------
    Subtask 不是"先解码成字符串、再喂给另一个网络"，而是作为语言 token 序列的一部分
    进入 PaliGemma Prefix（见 _embed_supervised_prefix）。训练时使用数据提供的真实
    Subtask（Teacher Forcing），推理时使用模型自己生成的 Subtask。
    随后 Action Expert 在联合 Attention 中直接读取这段 Prefix 的 K/V 表示。

    训练期文本监督的位置约定：待监督的语言区位于 Prefix 语言序列的尾部，
    由 _mark_target_span_causal() 把目标区改成 causal、Prompt 区保持双向可见，
    从而既保留"理解"所需的双向注意力，又保证"生成"所需的因果性。

---------------------------------------------------------------------------
5) Knowledge Insulation（KI）
---------------------------------------------------------------------------
    允许 Action Expert 前向时使用 VLM 的 K/V，但阻断"动作侧损失"经该注意力连接
    反向更新 VLM。开关在 __init__ 写入 knowledge_insulation；真正的 detach / 梯度
    切断发生在底层联合层（paligemma_with_expert 的 compute_layer_complete）。
    本文件通过 _ki_forward_kwargs() 下发 suppress_prefix_grads / attention_fn /
    norm_backend 三类钩子。

---------------------------------------------------------------------------
6) 两阶段推理的执行位置（重要边界）
---------------------------------------------------------------------------
    本文件提供两个独立入口，但"先生成 Subtask、再把结果拼回动作输入"的调度逻辑
    属于上层 Runtime / Processor（processor_fineart_vla.py）：predict_action_chunk()
    内部不会自动先调用 select_message()。
    推理时用 OBS_LANGUAGE_CAUSAL_MARKS 标记生成文本所在位置，使动作推理阶段的
    Attention Mask 与训练期保持一致。

---------------------------------------------------------------------------
7) 推荐阅读顺序（按数据流）
---------------------------------------------------------------------------
    1. FineARTVLAPolicy.forward()      —— 三种损失如何开关与加权
    2. _embed_supervised_prefix()      —— 图像 / 语言 / Subtask / FAST 如何拼成 Prefix
    3. _combined_prefix_and_flow()     —— 语言与动作的联合 Attention + Flow Loss
    4. _prefix_ce_losses()             —— Text CE / FAST CE 从哪段 hidden 计算
    5. select_message()                —— 自回归生成 Subtask
    6. predict_action_chunk()          —— 生成的 Subtask 如何参与动作推理
    7. _ki_forward_kwargs()            —— KI 如何改变梯度路径
===============================================================================
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Unpack

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

# 批次键约定（由 processor_fineart_vla.py 产出）：
#   OBS_LANGUAGE_TOKENS / OBS_LANGUAGE_ATTENTION_MASK —— 语言 token 及其有效位 mask
#   OBS_LANGUAGE_CAUSAL_MARKS —— 推理期标记"模型生成的文本"位置，供 causal mask 使用
#   ACTION_TOKENS / ACTION_TOKEN_MASK / ACTION_CODE_TOKEN_MASK —— FAST 离散动作 token 及其 mask
from lerobot.utils.constants import (
    ACTION,
    ACTION_CODE_TOKEN_MASK,
    ACTION_TOKEN_MASK,
    ACTION_TOKENS,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_CAUSAL_MARKS,
    OBS_LANGUAGE_TOKENS,
)
from lerobot.utils.device_utils import resolve_safetensors_device
from lerobot.utils.import_utils import (
    _kernels_available,
    _liger_kernel_available,
    _transformers_available,
    require_package,
)

from ..common.vla_utils import make_att_2d_masks
# 继承来源：π0.5 的 PyTorch 主干与 Policy。本文件所有扩展都建立在这两个基类之上，
# 只在必要处重写训练 / 推理方法，其余（embed_suffix、sample_actions 主循环等）直接复用。
from ..pi05.modeling_pi05 import (
    PI05Policy,
    PI05Pytorch,
)
from ..pretrained import RTCActionSelectKwargs
from ..utils import log_model_loading_keys
from .configuration_fineart_vla import FineARTVLAConfig
from .processor_fineart_vla import (  # noqa: F401
    make_fineart_vla_pre_post_processors,
    register_paligemma_loc_tokens,
)

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoTokenizer

    from ..pi_gemma import sdpa_attention_forward
else:
    AutoTokenizer = None
    sdpa_attention_forward = None

# Optional fused training kernels (lerobot[fineart_vla_kernels]); checked again where used.
if TYPE_CHECKING or _liger_kernel_available:
    from liger_kernel.transformers import apply_liger_kernel_to_paligemma
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
if TYPE_CHECKING or _kernels_available:
    from kernels import get_kernel

logger = logging.getLogger(__name__)

# Tokenizers with PaliGemma's <loc> tokens registered, cached per name for text generation.
# PaliGemma 预训练词表包含 <loc0000>..<loc1023> 这类定位 token；LeRobot 侧 tokenizer
# 需要显式补注册，词表长度才能和 checkpoint 对齐。按 tokenizer 名字缓存，避免每次
# 文本生成都重新构建（from_pretrained 有 IO 开销）。
_LOC_TOKENIZER_CACHE: dict[str, Any] = {}


def _get_loc_tokenizer(tok_name: str, auto_tokenizer_cls: Any, register_loc_fn: Any) -> Any:
    """取（并缓存）已注册 <loc> 特殊 token 的 tokenizer。

    仅在需要把模型输出 token 解码成可读文本时使用（select_message 的末尾）。
    """
    tokenizer = _LOC_TOKENIZER_CACHE.get(tok_name)
    if tokenizer is None:
        tokenizer = register_loc_fn(auto_tokenizer_cls.from_pretrained(tok_name))
        _LOC_TOKENIZER_CACHE[tok_name] = tokenizer
    return tokenizer


def _last_valid_prefix_hidden(hidden: Tensor, mask: Tensor) -> Tensor:
    """Select the prompt endpoint, including noncontiguous masked image/text padding.

    为什么需要它：共享 runtime 对 prompt 做右填充（right padding），并且图像 token
    可能在序列中间形成空洞。若直接取 ``hidden[:, -1]``，拿到的是 padding 位置的表示，
    自回归生成就会从"填充位"开始。这里按 mask 取每行最后一个有效位置作为生成起点。

    参数：
        hidden: (B, L, D) 语言塔输出
        mask:   (B, L)    有效位 bool mask
    返回：
        (B, 1, D) 每条样本最后一个有效 token 的隐藏状态
    """
    # positions: (B, L) 递增下标；masked_fill 把无效位压成 -1，再用 amax 取"最右有效位"
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    indices = positions.masked_fill(~mask.bool(), -1).amax(dim=1).clamp_min(0)
    return hidden.gather(1, indices[:, None, None].expand(-1, 1, hidden.shape[-1]))


class FineARTVLAPytorch(PI05Pytorch):  # see openpi `PI0Pytorch`
    """FineART-VLA core model: PI0.5 with KI-aware joint layers and text supervision.

    职责边界（与 FineARTVLAPolicy 明确分开）：
      * 本类只做"张量级"前向：Prefix / Suffix 编码、双专家联合 Attention、
        Flow 去噪、单次训练前向的逐元素 MSE、以及带 lang_causal_marks 的推理采样。
      * 损失加权、三种损失之间的调度、文本自回归生成都在 FineARTVLAPolicy 中实现。

    下面这些类属性是把 π0.5 的实现选择固化下来（缓存策略 / mask 类型 / fp32 注意力等），
    它们会直接影响训练与推理的数值行为，修改前需要确认下游兼容性。
    """

    # 使用 HF 原生 gradient checkpointing API：视觉塔按层切分重算，降低显存峰值。
    use_hf_vision_checkpointing_api = True
    # 不缓存视觉 embedding（用重算换显存）。
    checkpoint_vision_embeddings = False
    # 联合注意力在 fp32 下计算，避免 bf16 累加误差影响 Flow 训练稳定性。
    fp32_joint_attention = True
    # 使用带类型的注意力 mask（bool / int），而不是纯 float 的 additive bias。
    use_typed_attention_masks = True
    # Suffix mask 直接在设备上构造，避免 host->device 同步带来的性能损失。
    use_on_device_suffix_mask = True
    # 预计算去噪时间步，减少推理阶段重复计算。
    precompute_denoise_times = True

    def forward(
        self,
        images,
        img_masks,
        tokens,
        masks,
        actions,
        noise,
        time,
        prefix_mask: Tensor | None = None,
        states=None,
        state_masks=None,
    ) -> Tensor:
        """Do a full training forward pass and compute the loss.

        这是"底层模型"的训练前向：给定 (x_t, t) 预测 Flow 速度场 v_t，
        返回逐元素 MSE（reduction 由调用方决定，本方法不做 batch 归约）。
        注意它只覆盖 flow 一项；Text CE / FAST CE 由 FineARTVLAPolicy 统一调度。
        """
        if prefix_mask is not None or states is not None or state_masks is not None:
            # 训练期 RTC（real-time chunking）/ 本体感受记忆输入由 π0.5 原有分支处理：
            # 这类场景需要额外的前缀 mask 与 state 条件，直接回退基类避免语义分叉。
            return super().forward(
                images,
                img_masks,
                tokens,
                masks,
                actions,
                noise,
                time,
                prefix_mask=prefix_mask,
                states=states,
                state_masks=state_masks,
            )

        # ---- Flow Matching 的插值与目标速度 ----------------------------------
        # x_t = t*ε + (1-t)*a  （a 为 GT 动作，ε 为高斯噪声，t 为采样时间）
        # u_t = ε - a          （回归目标：从噪声指向真实动作的速度场）
        # 与 π0.5 完全一致；这里不做加权，逐元素误差留给上层归约。
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # ---- KI 下的 Prefix 梯度裁剪 ----------------------------------------
        # 纯 Flow 损失在 KI 下不通过 Prefix 回传梯度：前向仍需要 Prefix 的 K/V 参与
        # 联合注意力，但反向传播无须穿过它，因此这里可以不建图（省显存、省反向时间）。
        # 注意：只有"纯 flow"训练步才安全；同时算 Text CE 时 Prefix 必须保留计算图。
        suppress_prefix = bool(getattr(self.config, "knowledge_insulation", False))
        with torch.no_grad() if suppress_prefix else nullcontext():
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, tokens, masks
            )
        # Suffix = 加噪动作 x_t + 时间条件（AdaRMS 调制），对应 Action Expert 分支。
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, time)

        # bf16 对齐：PaliGemma 权重是 bf16 时，embedding 也必须同 dtype，
        # 否则联合层里的线性投影会触发隐式类型提升，既慢又可能改变数值。
        if (
            self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        # ---- 拼接 Prefix + Suffix，构造联合注意力 ----------------------------
        # att_masks 是"分段标记"：0 表示块内双向（Prefix），1 表示因果（Suffix），
        # make_att_2d_masks 据此生成 (B, L, L) 的布尔可见性矩阵。
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        # RoPE 位置编号：只在有效 token 上递增（padding 不占位置）。
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks, dtype=prefix_embs.dtype)

        # Transformer 与视觉层各自负责自己的 checkpoint 边界；
        # 这里只把 KI 开关透传下去（suppress_prefix_grads=True 表示动作损失不更新 Prefix）。
        ki_kwargs: dict[str, Any] = {"suppress_prefix_grads": True} if suppress_prefix else {}
        # 双专家联合前向：inputs_embeds=[prefix(VLM), suffix(Action Expert)]，
        # 返回两个分支各自的隐藏状态；VLM 分支在这里用不上，故用 `_` 丢弃。
        (_, suffix_out), _ = self.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
            **ki_kwargs,
        )

        # 只取最后 chunk_size 个位置（动作 token 区），并升到 fp32 计算损失。
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        def action_out_proj_func(suffix_out):
            # 包一层函数是为了让 _apply_checkpoint 能对投影头做 activation checkpointing。
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        # 逐元素 MSE：返回形状 (B, chunk, action_dim)，归约交给上层。
        return functional.mse_loss(u_t, v_t, reduction="none")

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep.

        推理期的单步去噪：Prefix 的 K/V 已经在缓存里（只需算一次），
        每个去噪步只前向 Suffix（当前 x_t + t），再投影出速度 v_t。
        """
        # 当前步的 Suffix 编码（加噪动作 + 时间条件）。
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        # Suffix 的每一行 query 都能看到整个 Prefix（用 prefix_pad 展开成 (B, suffix_len, prefix_len)），
        # 但 Suffix 内部仍按 suffix_att 决定双向还是因果。
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        # RoPE 位置从 Prefix 的有效长度之后继续递增，保证与训练期位置编号一致。
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks, dtype=suffix_embs.dtype)
        # 单步去噪用 eager 实现：序列短、调用频繁，eager 反而比切换 kernel 更稳。
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        # 每步结束后把追加到 cache 里的 Suffix K/V 裁掉，只保留只读的 Prefix cache，
        # 避免复制整份 prefix cache（显存敏感）。
        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )
        for layer in past_key_values.layers:
            layer.crop(prefix_len - layer.get_seq_length())

        # 取动作 token 区，升 fp32 后投影成速度场 v_t。
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)

    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        noise=None,
        num_steps=None,
        lang_causal_marks=None,
        **kwargs,
    ) -> Tensor:
        """Sample actions, optionally marking trailing language positions causal.

        ``lang_causal_marks`` (B, L_lang bool) flags generated-subtask tokens so
        joint-sequence checkpoints see the same causal prefix layout at
        inference as during training (``_mark_target_span_causal``).

        推理主循环仍然复用 π0.5 的实现；本方法只做一件事：
        把"生成文本所在位置"的 causal 标记临时挂到 self 上，让 embed_prefix
        在构造 prefix_att_masks 时把这些位置改成因果可见（与训练时的布局对齐）。
        用 try/finally 保证异常时也会清理状态，避免污染下一次推理。
        """
        self._lang_causal_marks = lang_causal_marks
        try:
            return super().sample_actions(
                images, img_masks, tokens, masks, noise=noise, num_steps=num_steps, **kwargs
            )
        finally:
            self._lang_causal_marks = None

    def embed_prefix(self, images, img_masks, tokens, masks, states=None, state_masks=None):
        """在 π0.5 的 Prefix 编码之上，叠加生成的 Subtask 位置的 causal 标记。

        正常情况下：图像 + 语言 → (embs, pad_mask, att_mask)。
        推理时如果上层通过 sample_actions(lang_causal_marks=...) 传入了标记，
        则把语言段尾部那些"模型生成"的位置改为 causal，使动作推理看到的
        Attention 布局与训练期一致（训练期见 _mark_target_span_causal）。
        """
        prefix_embs, prefix_pad, prefix_att = super().embed_prefix(
            images, img_masks, tokens, masks, states, state_masks
        )
        marks = getattr(self, "_lang_causal_marks", None)
        if marks is not None:
            prefix_att = _apply_causal_language_marks(prefix_att, marks.to(prefix_att.device))
        return prefix_embs, prefix_pad, prefix_att


# The universal `physical-intelligence/fast` tokenizer (and dataset refits of it)
# uses 1024 BPE codes; text generation must mask any that map below the <loc> range.
# FAST 动作编码共 1024 个码字；它们落在语言词表的尾部。文本生成时必须把这些 id
# 屏蔽掉，否则模型会"说出"动作码而不是自然语言（见 select_message 的 fast_lo 计算）。
_FAST_ACTION_VOCAB_SIZE = 1024


_HF_KERNELS_ENABLED = False


def _enable_hf_kernels() -> None:
    """Patch supported PaliGemma operations before constructing the model.

    在构造 PaliGemma 之前把受支持的算子替换成 Liger 的融合实现（RoPE / GeGLU）。
    - 必须在建模之前调用（module patch 而非实例 patch）；
    - 幂等：通过 _HF_KERNELS_ENABLED 保证多次初始化只打一次补丁；
    - LayerNorm / RMSNorm 不启用：在 SigLIP 的 shape 下 Liger 版本数值会退化。
    """
    global _HF_KERNELS_ENABLED
    if _HF_KERNELS_ENABLED:
        return
    if not _liger_kernel_available:
        # 可选依赖缺失时只告警，不阻塞训练（走原生 PyTorch 实现）。
        logger.warning(
            "FineART-VLA: liger-kernel is not installed; skipping fused Triton "
            "kernels. Install with ``pip install 'lerobot[fineart_vla_kernels]'``."
        )
        return
    apply_liger_kernel_to_paligemma(
        rope=True,
        geglu=True,
        # Liger LayerNorm regresses at SigLIP shapes; RoPE and GeGLU remain enabled.
        layer_norm=False,
        rms_norm=False,
        cross_entropy=False,
        fused_linear_cross_entropy=False,
    )
    _HF_KERNELS_ENABLED = True
    logger.info("FineART-VLA: HF kernels (Liger) enabled — rope, geglu fused.")


def _reduce_action_loss(per_sample: Tensor, predict_actions_t: Tensor | None, reduction: str) -> Tensor:
    """Mask non-action samples and apply the requested batch reduction.

    批次里可能混有"只做文本监督、不做动作预测"的样本（predict_actions=False）。
    这些样本的 flow loss 必须被剔除，否则会把文本样本的动作噪声当成监督信号。
    实现上用 mask 加权求和再除以有效样本数，保证不同 batch 组成本下 loss 尺度一致。
    """
    if predict_actions_t is None:
        # 没有路由信息时视为整个 batch 都预测动作。
        return per_sample if reduction == "none" else per_sample.mean()
    mask = predict_actions_t.to(per_sample.dtype)
    if reduction == "none":
        return per_sample * mask
    # 按有效样本数归一化（clamp 防止全 False 时除零）。
    return (per_sample * mask).sum() / mask.sum().clamp(min=1.0)


# Materialized logits win at VLA token counts; larger dense targets use Liger.
# 少于该 token 数时，直接物化 [N, V] logits 更划算（VLA 场景 N 很小）；
# 超过该数量再转 Liger 的 fused linear CE（不物化 logits，省显存）。
_LOGITS_CE_MAX_POSITIONS = 2048


def _lin_ce_small(
    flat_hidden: Tensor,
    lm_head_weight: Tensor,
    flat_labels: Tensor,
    z_loss_weight: float = 0.0,
) -> Tensor:
    """Small-N linear CE on materialized logits (see ``_lin_ce_flat``).

    这是 Text CE / FAST CE 的数值核心：直接用 PaliGemma 的 lm_head 权重做
    一次矩阵乘得到 logits，再算标准 Next-Token Cross Entropy。

        logits = hidden @ W_lm^T
        loss   = -Σ_{i∈有效位} log softmax(logits_i)[label_i] / N_valid

    与普通 CE 的区别：
      - labels == -100 的位置被忽略（Prompt、padding、非监督区）；
      - 分母是"有效 token 数"而非 batch*token 数，避免 padding 稀释梯度；
      - 可选 z-loss（对 logsumexp 的平方做正则），用于稳定大词表下的 logit 尺度。
    """
    logits = (flat_hidden @ lm_head_weight.t()).float()
    n_valid = (flat_labels != -100).sum().clamp(min=1)
    loss = functional.cross_entropy(logits, flat_labels, ignore_index=-100, reduction="sum") / n_valid
    if z_loss_weight > 0:
        # z-loss 只作用在有效位，防止整体 logit 幅度漂移导致训练不稳定。
        lse = torch.logsumexp(logits, dim=-1)
        valid = (flat_labels != -100).to(lse.dtype)
        loss = loss + float(z_loss_weight) * (lse.square() * valid).sum() / n_valid
    return loss


# Built lazily so importing this module does not invoke Dynamo.
# 延迟到首次使用时才 torch.compile：导入模块不应触发编译（Dynamo 初始化有开销）。
_compiled_lin_ce_small = None


def _get_compiled_lin_ce_small():
    global _compiled_lin_ce_small
    if _compiled_lin_ce_small is None:
        _compiled_lin_ce_small = torch.compile(_lin_ce_small, dynamic=False)
    return _compiled_lin_ce_small


def _lin_ce_flat(
    flat_hidden: Tensor,
    lm_head_weight: Tensor,
    flat_labels: Tensor,
    z_loss_weight: float = 0.0,
    compiled: bool = False,
) -> Tensor:
    """Dispatch sparse targets to fixed logits buckets and dense targets to Liger.

    这是 CE 的"调度器"：按 token 数量在三条实现路径之间切换。
      1) token 数 <= _LOGITS_CE_MAX_POSITIONS：直接用物化 logits 的小实现；
      2) token 数更多但有效位稀疏：先压实掉 -100 的位置，再把行数补齐到
         2 的幂（固定 bucket），必要时分块，最后按行数加权平均；
      3) token 数更多且几乎全有效：交给 Liger fused linear CE（不物化 logits）。
    为什么要按 2 的幂对齐：torch.compile 在静态 shape 下收益最大，bucket 化可以
    避免每个 batch 尺寸都触发一次重新编译（shape churn）。
    """
    if flat_hidden.shape[0] > _LOGITS_CE_MAX_POSITIONS:
        valid = flat_labels != -100
        compact_hidden = flat_hidden[valid]
        compact_labels = flat_labels[valid]
        compact_rows = compact_hidden.shape[0]

        if compact_rows == 0:
            # 整个 chunk 没有可监督 token：补一行 -100 走正常路径，返回 0 损失，
            # 同时避免上层出现空张量（保持计算图连续）。
            return _lin_ce_flat(
                functional.pad(compact_hidden, (0, 0, 0, 1)),
                lm_head_weight,
                functional.pad(compact_labels, (0, 1), value=-100),
                z_loss_weight,
                compiled=compiled,
            )

        # Fixed power-of-two buckets avoid shape churn while keeping sparse
        # supervision on the materialized-logits path.
        bucket_rows = 1 << (compact_rows - 1).bit_length()
        if bucket_rows < flat_hidden.shape[0]:
            # 有效 token 足够稀疏：分块计算后按 chunk 的真实行数加权还原。
            weighted_losses = []
            for start in range(0, compact_rows, _LOGITS_CE_MAX_POSITIONS):
                end = min(start + _LOGITS_CE_MAX_POSITIONS, compact_rows)
                rows = end - start
                chunk_rows = 1 << (rows - 1).bit_length()
                hidden_chunk = compact_hidden[start:end]
                labels_chunk = compact_labels[start:end]
                pad_rows = chunk_rows - rows
                if pad_rows:
                    # 用 -100 填充，不会贡献 loss，但能让 shape 落在固定 bucket 上。
                    hidden_chunk = functional.pad(hidden_chunk, (0, 0, 0, pad_rows))
                    labels_chunk = functional.pad(labels_chunk, (0, pad_rows), value=-100)
                chunk_loss = _lin_ce_flat(
                    hidden_chunk,
                    lm_head_weight,
                    labels_chunk,
                    z_loss_weight,
                    compiled=compiled,
                )
                weighted_losses.append(chunk_loss * rows)
            return torch.stack(weighted_losses).sum() / compact_rows

    if flat_hidden.shape[0] <= _LOGITS_CE_MAX_POSITIONS:
        # 小规模：物化 logits。compiled=True 时使用 torch.compile 版本以减少 kernel 启动开销。
        fn = _get_compiled_lin_ce_small() if compiled else _lin_ce_small
        return fn(flat_hidden, lm_head_weight, flat_labels, z_loss_weight)

    # Keep Liger optional for inference-only installations.
    # 大规模且高密度：Liger 融合实现，逐 token 计算 CE 而不物化 [N, V] logits。
    require_package("liger-kernel", extra="fineart_vla_kernels", import_name="liger_kernel")

    loss_fn = LigerFusedLinearCrossEntropyLoss(
        ignore_index=-100,
        lse_square_scale=float(z_loss_weight),
        reduction="mean",
    )
    return loss_fn(lm_head_weight, flat_hidden, flat_labels)


def _shifted_lin_ce(
    hidden: Tensor,
    lm_head_weight: Tensor,
    labels: Tensor,
    z_loss_weight: float = 0.0,
    compiled: bool = False,
    reduction: str = "mean",
) -> Tensor:
    """Compute next-token CE through the shape-aware linear-CE dispatcher.

    标准 Next-Token Prediction 的错位：用位置 i 的隐藏状态预测位置 i+1 的 token。

        shift_hidden = hidden[:, :-1, :]   # 去掉最后一个位置的输出
        shift_labels = labels[:, 1:]       # 去掉第一个位置的标签

    因此 Text CE 学的是  P(y_i | I, L, y_<i)，也就是让 PaliGemma 具备生成
    Subtask 文本的能力 —— 这一步并不需要新建 LLM Head，直接复用原 lm_head。
    """
    shift_hidden = hidden[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous().long()
    if reduction == "none":
        # 逐样本损失：batch 内各样本的有效 token 数可能不同，先分开算再由上层归约。
        return torch.stack(
            [
                _lin_ce_flat(
                    sample_hidden.to(lm_head_weight.dtype),
                    lm_head_weight,
                    sample_labels,
                    z_loss_weight,
                    compiled=compiled,
                )
                for sample_hidden, sample_labels in zip(shift_hidden, shift_labels, strict=True)
            ]
        )
    batch_size, target_length, hidden_size = shift_hidden.shape
    flat_hidden = shift_hidden.reshape(batch_size * target_length, hidden_size)
    flat_labels = shift_labels.reshape(batch_size * target_length)
    # Match the dtype the eager path used: cast hidden to the lm_head's
    # weight dtype so bf16 weights see bf16 activations.
    flat_hidden = flat_hidden.to(lm_head_weight.dtype)
    return _lin_ce_flat(flat_hidden, lm_head_weight, flat_labels, z_loss_weight, compiled=compiled)


def _mark_target_span_causal(
    prefix_att_masks: Tensor, text_labels: Tensor, lang_start: int, lang_end: int
) -> Tensor:
    """Make supervised language targets causal while leaving prompts bidirectional.

    训练期把"待监督的 Subtask 区"改成 causal，Prompt 区保持双向：
      * Prompt 需要双向注意力才能充分理解高层指令；
      * Subtask 是自回归生成目标，必须 causal，否则目标 token 会"看到自己"，
        造成标签泄漏，Text CE 会虚假地降到 0。

    参数：
        prefix_att_masks: (B, L) 分段标记（0=双向块，1=causal 块）
        text_labels:      (B, n) 标签，-100 表示不监督
        lang_start/lang_end: 待监督语言区在 Prefix 中的起止位置
    返回：
        修改后的 att mask（不改动原张量，clone 后返回）
    """
    att = prefix_att_masks.clone()
    n = min(text_labels.shape[1], lang_end - lang_start)
    if n <= 0:
        return att
    target = text_labels[:, :n] != -100  # (B, n) bool：哪些位置真的被监督
    seg = att[:, lang_start : lang_start + n].bool()
    # 只把"有标签"的位置置为 causal，未监督的 prompt 尾部仍保持双向。
    att[:, lang_start : lang_start + n] = seg | target
    return att


def _apply_causal_language_marks(prefix_att_masks: Tensor, marks: Tensor) -> Tensor:
    """OR per-token causal marks into the trailing language segment of a prefix.

    推理期的对称操作：上层用 OBS_LANGUAGE_CAUSAL_MARKS 标出"这些 token 是模型生成的"，
    这里把语言段尾部对应的位置 OR 上 causal 标记，使推理时的 Attention 布局与
    训练时 _mark_target_span_causal 的结果一致。
    """
    att = prefix_att_masks.clone()
    n = min(marks.shape[1], att.shape[1])
    if n <= 0:
        return att
    seg = att[:, -n:].bool()
    att[:, -n:] = (seg | marks[:, -n:].bool()).to(att.dtype)
    return att


def _fast_lin_ce(
    hidden: Tensor,
    lm_head_weight: Tensor,
    action_tokens: Tensor,
    action_code_mask: Tensor,
    predict_actions_t: Tensor | None,
    compiled: bool = False,
    reduction: str = "mean",
) -> Tensor:
    """Compute FAST token CE over the enabled action-code positions.

    FAST 损失：把连续动作离散化成 1024 码字的 token 序列，追加在语言 Prefix 之后，
    再用同一个 PaliGemma lm_head 做 Next-Token CE。它和 Flow 是两条独立的动作监督
    路径（并行监督，不是"先 FAST 解码再送进 Flow"）。

    与 Text CE 的差异：
      * 监督位置由 action_code_mask 指定（FAST token 序列里只有部分是有效码字）；
      * 可再用 predict_actions 过滤掉"本步不预测动作"的样本；
      * 因为每个样本的有效 token 数不同，按"有效 token 数"分组计算再加权，
        保证不同长度样本对总损失的贡献一致。
    """
    shift_hidden = hidden[:, :-1, :].contiguous()
    shift_targets = action_tokens[:, 1:].contiguous().long()
    shift_valid = action_code_mask[:, 1:].contiguous().bool()
    if predict_actions_t is not None:
        # 广播到 (B, T)，把未被选中的样本整体标为无效。
        sample_mask = predict_actions_t[:, None].expand_as(shift_valid)
        shift_valid = shift_valid & sample_mask
    # Encode the mask with ignore_index to avoid a host sync and preserve graph capture.
    # 用 -100 表示"不监督"而不是 Python if 过滤：无需 host 同步，也能保持图可捕获。
    shift_targets = torch.where(shift_valid, shift_targets, torch.full_like(shift_targets, -100))

    if reduction == "none":
        return torch.stack(
            [
                _lin_ce_flat(
                    sample_hidden.to(lm_head_weight.dtype),
                    lm_head_weight,
                    sample_labels,
                    compiled=compiled,
                )
                for sample_hidden, sample_labels in zip(shift_hidden, shift_targets, strict=True)
            ]
        )

    # ---- mean reduction：按"有效 token 数"分组，组内 CE 再按组大小加权 ----
    valid_counts = shift_valid.sum(dim=1)
    active_samples = valid_counts > 0
    if not bool(active_samples.any().item()):
        # 整个 batch 都没有 FAST 监督：返回 0 但保留计算图（可安全反传）。
        return shift_hidden.sum() * 0.0

    weighted_losses = []
    active_count = active_samples.sum()
    for token_count in torch.unique(valid_counts[active_samples]).tolist():
        group = active_samples & valid_counts.eq(token_count)
        group_size = group.sum()
        # 同一组内有效 token 数相同，可以拼成一个规整的 [N, D] 张量一次算完。
        group_hidden = shift_hidden[group].reshape(-1, shift_hidden.shape[-1]).to(lm_head_weight.dtype)
        group_labels = shift_targets[group].reshape(-1)
        group_loss = _lin_ce_flat(
            group_hidden,
            lm_head_weight,
            group_labels,
            compiled=compiled,
        )
        weighted_losses.append(group_loss * group_size)
    # 除以活跃样本数：得到"每个样本的平均 FAST CE"。
    return torch.stack(weighted_losses).sum() / active_count


# ----------------------------------------------------------------------
# Knowledge insulation helpers
# ----------------------------------------------------------------------
# Action queries consume detached VLM K/V. Flow-only callers may additionally
# suppress the now-dead prefix graph without changing forward values.
#
# 这里是 KI（Knowledge Insulation）的"加速实现层"，不是 KI 的语义定义处。
# 语义：动作 query 可以使用 VLM 的 K/V 信息，但动作损失不能通过该连接回传梯度
# 去更新 VLM。下面三组工具分别负责：
#   1) FlexAttention 掩码 + 编译加速（在大 batch / 多路 flow 采样时避免 O(L^2) 显存）；
#   2) FlashRT AdaRMS 融合算子（把条件归一化 + 残差门控合并成一个 kernel）；
#   3) 手写 attention（物化 logits + fp32 softmax），作为 FlexAttention 不可用时的回退，
#      同时也用于"动作行需要独立 softmax 语义"的场景。
# 三者都只是"同一个前向语义的不同实现"，换成哪一个都不改变数学结果。


# Consumer GPUs need smaller FlexAttention backward tiles at head_dim=256.
# head_dim=256 时反向的 tile 很大，显存较小的消费级 GPU 会 OOM；
# 这里给出一组缩小后的 tile 配置，运行时按共享显存容量自动选择。
_FLEX_SHRUNK_TILES = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
_flex_kernel_options: dict[int, dict | None] = {}
_flex_fns: tuple | None | bool = None


def _get_flex_kernel_options(device: torch.device) -> dict | None:
    """按设备共享显存大小决定 FlexAttention 是否使用缩小的反向 tile。"""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    if device_index not in _flex_kernel_options:
        smem = torch.cuda.get_device_properties(
            device_index
        ).shared_memory_per_block_optin  # spellchecker:disable-line
        # < 128KB 共享显存视为受限设备，使用缩小 tile；否则用默认 tile。
        _flex_kernel_options[device_index] = _FLEX_SHRUNK_TILES if smem < 128 * 1024 else None
    return _flex_kernel_options[device_index]


def _get_flex_fns(device: torch.device):
    """Return compiled FlexAttention helpers when available.

    返回 (编译后的 flex_attention, 编译后的 create_block_mask)。
    首次调用时才编译；编译失败（旧 GPU / 驱动 / Triton 版本不匹配）则记一条告警并
    永久回退到 SDPA（_flex_fns=False），避免每个 step 重复尝试编译。
    """
    global _flex_fns
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    if _flex_fns is None:
        try:
            _flex_fns = (
                torch.compile(flex_attention, dynamic=False),
                torch.compile(create_block_mask, dynamic=False),
            )
            _get_flex_kernel_options(device)
        except Exception as exc:
            logger.warning("FineART-VLA: FlexAttention unavailable (%s); using SDPA.", exc)
            _flex_fns = False
    return _flex_fns or None


class _FlexMaskBuilder:
    """Build KI masks while retaining stable compiled mask callables.

    为"一个 Prefix + K 组独立噪声采样"的摊销训练构造两张块掩码：

    - ``vlm_block_mask``：Prefix 行（query 属于 VLM）能看到什么。
      使用 cumsum(att) 比较来实现"双向 Prompt 区 + 因果目标区"的混合语义，
      与普通 2D mask 的 make_att_2d_masks 结果等价，但以 block 粒度表达，省显存。

    - ``action_block_mask``：动作行（query 属于第 j 组 flow）能看到什么。
      规则是：可以看到全部非 FAST 的 Prefix（条件信息），
      以及自己那一组动作块内部（同块因果/双向），绝不能跨组看其他噪声采样，
      否则 K 组采样互相泄漏，摊销训练就退化成"一次采样"。

    掩码里的 ``pad`` / ``cum`` 是写入式缓存（copy_），不重新分配内存，
    因此编译后的 mask 函数可以稳定复用，避免每次 step 重建闭包导致重编译。
    """

    def __init__(self):
        self._key = None

    def build(self, prefix_pad, prefix_att, non_fast_prefix_len, k, chunk):
        _, create_bm = _get_flex_fns(prefix_pad.device)
        b, p = prefix_pad.shape
        a = k * chunk
        device = prefix_pad.device
        # 用形状作为缓存键：形状不变时复用同一组掩码函数，避免重编译。
        key = (b, p, a, int(non_fast_prefix_len), device)
        if self._key != key:
            self._key = key
            self._pad = torch.empty(b, p, dtype=torch.bool, device=device)
            self._cum = torch.empty(b, p, dtype=torch.long, device=device)
            pad, cum = self._pad, self._cum
            nf = int(non_fast_prefix_len)

            def vlm_rows(bi, h, q_idx, kv_idx):
                # VLM 行：kv 位置必须有效，且 cum(kv) <= cum(q)。
                # cum 是 att mask 的前缀和：在"双向段"cum 不增，因此整段互相可见；
                # 进入"因果段"后 cum 递增，自然形成 causal 约束。
                kv_p = kv_idx.clamp(max=p - 1)
                ok = (cum[bi, kv_p] <= cum[bi, q_idx]) & pad[bi, kv_p] & pad[bi, q_idx]
                return (kv_idx < p) & ok

            def action_rows(bi, h, q_idx, kv_idx):
                # 动作行：可看非 FAST Prefix，且只能看自己那一组动作块。
                kv_p = kv_idx.clamp(max=p - 1)
                to_prefix = (kv_idx < nf) & pad[bi, kv_p]
                same_block = (q_idx // chunk) == ((kv_idx - p) // chunk)
                return to_prefix | ((kv_idx >= p) & same_block)

            self._vlm_mod, self._action_mod = vlm_rows, action_rows

        # 写入式更新：把本 step 的 pad / att 拷进缓存张量，闭包读到的就是最新值。
        self._pad.copy_(prefix_pad)
        self._cum.copy_(torch.cumsum(prefix_att.to(torch.long), dim=1))
        s = p + a
        # 两张掩码分别对应两类 query：Prefix 行（VLM）与动作行（Action Expert）。
        bm_vlm = create_bm(self._vlm_mod, B=b, H=None, Q_LEN=p, KV_LEN=s, device=device)
        bm_action = create_bm(self._action_mod, B=b, H=None, Q_LEN=a, KV_LEN=s, device=device)
        return bm_vlm, bm_action


# Lazily loaded FlashRT AdaRMS backend; unsupported cases use eager PyTorch.
# 可选融合算子：把 "AdaRMSNorm 条件调制 + 残差 + 门控" 合成一个 CUDA kernel。
# 延迟加载 + 失败缓存（False）——缺依赖或算子不兼容时静默回退 eager 路径。
_flashrt_adarms_cache = None


def _get_adarms_backend():
    """尝试加载 flashrt/flashrt-adarms-train 算子；失败时返回 None（走 eager 实现）。"""
    global _flashrt_adarms_cache
    if _flashrt_adarms_cache is None:
        try:
            require_package("kernels", extra="fineart_vla_kernels")
            _flashrt_adarms_cache = get_kernel("flashrt/flashrt-adarms-train", revision="v1")
        except Exception as exc:
            logger.warning(
                "FineART-VLA: flashrt-adarms-train unavailable (%s); using the eager norm path.",
                exc,
            )
            _flashrt_adarms_cache = False
    return _flashrt_adarms_cache or None


class _FlashRTNorms:
    """FlashRT AdaRMS kernels behind PI0.5's ``norm_backend`` hooks for the joint layers.

    这是给 π0.5 联合层预留的 ``norm_backend`` 钩子实现：只要对象提供
    ``input_norm`` / ``residual_norm`` 两个方法，联合层就会在每层调用它们，
    从而把归一化换成融合 kernel。它不改变语义，只改变实现（更快、更省显存）。

        input_norm:     x -> AdaRMS(x, cond)            （带条件缩放/平移）
        residual_norm:  (residual, out, gate) -> 残差 + 门控后的输出
    """

    def __init__(self, kernels: Any) -> None:
        self._kernels = kernels

    def input_norm(self, norm, x, cond):
        # 有条件且存在调制投影：用 kernel 直接消费 dense(cond) 的结果。
        if cond is not None and norm.dense is not None:
            return self._kernels.adarms(x, norm.dense(cond), norm.eps, True)
        # 无 dense 投影：退化为普通 RMSNorm（无条件的可学习缩放）。
        if norm.dense is None:
            return self._kernels.adarms(x, norm.weight, norm.eps, False)
        return norm(x, cond=cond)

    def residual_norm(self, norm, residual, out, gate, cond):
        # 融合 "残差相加 + 门控 + AdaRMS"，避免多层中间张量。
        if cond is not None and norm.dense is not None:
            return self._kernels.resgate_adarms(residual, out, gate, norm.dense(cond), norm.eps, True)
        return self._kernels.resgate_adarms(residual, out, gate, norm.weight, norm.eps, False)


def _manual_attention_part(qs, ks, vs, m, scale):
    """Materialized-logits GQA with an FP32 softmax.

    手写注意力（回退实现）：
      1) 处理 GQA：num_kv_heads < num_heads 时把 query 头按组展开，与 KV 头对齐；
      2) logits = QK^T * scale + mask（mask 为 additive bias）；
      3) 在 fp32 上做 softmax 再转回原 dtype —— 大 logits 下比 bf16 softmax 更稳；
      4) 与 V 相乘，最后转置回 (B, L, H, D) 布局。

    输入约定：qs/ks/vs 为 (B, H, L, D) 布局（注意这里尚未转置）。
    """
    batch_size, num_heads, query_length, head_dim = qs.shape
    num_kv_heads = ks.shape[1]
    if num_kv_heads != num_heads:
        groups = num_heads // num_kv_heads
        grouped_queries = qs.reshape(batch_size, num_kv_heads, groups * query_length, head_dim)
        logits = (grouped_queries @ ks.transpose(-1, -2)).reshape(batch_size, num_heads, query_length, -1)
    else:
        logits = qs @ ks.transpose(-1, -2)
    logits = logits * scale + m
    # 关键：softmax 在 fp32 上进行，避免 bf16 下 max/sum 的数值误差。
    p = logits.float().softmax(dim=-1).to(qs.dtype)
    out = (
        (p.reshape(batch_size, num_kv_heads, groups * query_length, -1) @ vs).reshape(
            batch_size, num_heads, query_length, head_dim
        )
        if num_kv_heads != num_heads
        else p @ vs
    )
    return out.transpose(1, 2).contiguous()


# Knowledge insulation keeps the forward equivalent while detaching VLM K/V for action-query gradients.
_manual_attention = None


def _get_manual_attention():
    """Load the Hub implementation, with the inline function as fallback.

    优先使用 Hub 上的 flashrt-flex-attention-train 手写注意力（通常是融合/更快的版本）；
    取不到时回退到本文件内的 _manual_attention_part。两条路径都包一层 torch.compile，
    并且只在首次使用时编译。
    """
    global _manual_attention
    if _manual_attention is None:
        part = _manual_attention_part
        try:
            require_package("kernels", extra="fineart_vla_kernels")
            _hub = getattr(
                get_kernel("flashrt/flashrt-flex-attention-train", revision="v1"),
                "manual_attention_part",
                None,
            )
            if _hub is not None:

                def part(qs, ks, vs, m, scale, _hub=_hub):
                    # Hub 版本返回 (B, L, H, D)，统一转成与本地实现一致的布局。
                    return _hub(qs, ks, vs, m, scale).transpose(1, 2).contiguous()

                logger.info("FineART-VLA: manual attention backed by flashrt-flex-attention-train (Hub).")
        except Exception as exc:
            logger.info(
                "FineART-VLA: flashrt-flex-attention-train unavailable (%s); using the inline manual-attention path.",
                exc,
            )
        _manual_attention = torch.compile(part, dynamic=False)
    return _manual_attention


def _flex_attention_fn(flex_masks):
    """Knowledge-insulation attention through FlexAttention block masks (one per query group)."""
    vlm_block_mask, action_block_mask = flex_masks

    def attend(self_attn, query, key, value, mask, scaling, part):
        # `part` 由联合层传入："vlm" 表示当前 query 属于 Prefix/VLM 行，
        # 其余（"action"）表示动作行。两类行使用不同的块掩码：
        #   - VLM 行：Prefix 内部双向 + 目标区因果；
        #   - 动作行：可看非 FAST Prefix + 自己那组动作块。
        flex_attn, _ = _get_flex_fns(query.device)
        return flex_attn(
            query,
            key,
            value,
            block_mask=vlm_block_mask if part == "vlm" else action_block_mask,
            scale=scaling,
            enable_gqa=self_attn.num_key_value_groups > 1,
            kernel_options=_get_flex_kernel_options(query.device),
        ).transpose(1, 2)

    return attend


def _manual_attention_fn(scope: str):
    """Knowledge-insulation attention with materialized FP32-softmax logits (``all`` or ``action`` rows)."""
    manual_fn = _get_manual_attention()

    def attend(self_attn, query, key, value, mask, scaling, part):
        # SDPA 和手写 kernel 都需要与 query 同 dtype 的 additive bias。
        mask = mask.to(dtype=query.dtype)
        # scope="action" 时，VLM 行仍走 SDPA（够快），只有动作行走手写 fp32-softmax 路径；
        # scope="all" 时两类行都走手写实现。
        if part == "vlm" and scope == "action":
            return sdpa_attention_forward(self_attn, query, key, value, mask, scaling)[0]
        return manual_fn(query, key, value, mask, scaling)

    return attend


class FineARTVLAPolicy(PI05Policy):
    """FineART-VLA, extending Physical Intelligence's π0.5 with language supervision.

    It inherits unchanged PI0.5 policy behavior and replaces the core model with
    the joint flow/text implementation below.

    本类是整个文件"最值得先读"的入口，负责四件事：
      1) 训练：调度 Flow / Text CE / FAST CE 三种损失并按权重求和（forward）；
      2) 训练加速：共享 Prefix、摊销多组噪声采样、KI 钩子、分组学习率；
      3) 推理阶段一：自回归生成低层 Subtask 文本（select_message / generate_text）；
      4) 推理阶段二：给定包含 Subtask 的语言条件，预测动作 chunk（predict_action_chunk）。
    """

    config_class = FineARTVLAConfig
    name = "fineart_vla"
    model_class = FineARTVLAPytorch
    # 使用 LeRobot 原生的 safetensors 加载路径（支持把 π0.5/OpenPI 权重转换过来）。
    use_native_pretrained_loader = True

    def __init__(self, config: FineARTVLAConfig, **kwargs: Any) -> None:
        # Patch before constructing Gemma/SigLIP layers; the operation is optional and idempotent.
        # 注意顺序：必须在 super().__init__ 建模之前打 Liger 补丁，否则替换的是实例而非模块类。
        if config.use_liger_kernels:
            _enable_hf_kernels()
        super().__init__(config, **kwargs)

        # Knowledge insulation runs inside PI0.5's joint layer; stock PI0.5 keeps it off.
        # 把 KI 开关写进底层联合层：真正的 detach 在 compute_layer_complete 里执行，
        # 本文件只负责把开关和加速钩子传下去。
        self.model.paligemma_with_expert.knowledge_insulation = config.knowledge_insulation
        if config.knowledge_insulation:
            logger.info(
                "FineART-VLA: knowledge insulation enabled — action→VLM K/V gradients are blocked in attention."
            )
            if config.use_flashrt_adarms:
                # 可选：用融合 kernel 替换 AdaRMS 归一化（不改变语义）。
                kernels = _get_adarms_backend()
                if kernels is not None:
                    self._flashrt_adarms = _FlashRTNorms(kernels)
                    logger.info("FineART-VLA: FlashRT adaRMS training kernels enabled.")

        if config.use_compiled_vision:
            # 只在 no_grad（推理 / 纯文本前向）时使用编译后的视觉塔；
            # 训练时需要 autograd，走 eager 以保证反向可用。
            _tower = self.model.paligemma_with_expert.paligemma.model.vision_tower
            _tower_eager_fwd = _tower.forward
            _tower_compiled_fwd = torch.compile(_tower_eager_fwd, dynamic=False)

            def _tower_dispatch(*args, _e=_tower_eager_fwd, _c=_tower_compiled_fwd, **kwargs):
                if torch.is_grad_enabled():
                    return _e(*args, **kwargs)
                return _c(*args, **kwargs)

            _tower.forward = _tower_dispatch
            logger.info("FineART-VLA: SigLIP vision tower compiled for no-grad passes.")

        # Cache the fixed K-repeat action mask outside the training step.
        # 摊销训练时动作行掩码是"块对角"结构（每组 flow 只能看自己），
        # 它是固定常量，提前注册成 buffer，避免每个 step 重新构造。
        if config.flow_num_repeats > 1:
            self.register_buffer(
                "_flow_block_diag",
                torch.block_diag(
                    *[
                        torch.ones(
                            config.chunk_size, config.chunk_size, dtype=torch.bool, device=config.device
                        )
                        for _ in range(config.flow_num_repeats)
                    ]
                ),
                persistent=False,
            )

    def forward(
        self,
        batch: dict[str, Tensor],
        reduction: str = "mean",
    ) -> tuple[Tensor, dict]:
        """Compute the enabled flow, text and FAST training losses.

        这是整个训练流程的总入口（对应架构图里的"联合训练"分支）：

            L = λ_flow * L_Flow + λ_text * L_TextCE + λ_fast * L_FASTCE

        三种损失并非每次都会计算，而是由"批次内容 + 配置权重"共同决定：
          - 有 text_labels 且 text_loss_weight > 0  -> 计算 Text CE
          - flow_loss_weight > 0 且该批次需要预测动作 -> 计算 Flow
          - 开启 enable_fast_action_loss 且有权重 -> 计算 FAST CE

        返回值： (总损失张量, 指标字典)。指标字典里存放的是 Python float
        （MetricsTracker 不接受 tensor），包含 loss / flow_loss / text_loss 等。
        """
        if reduction not in {"mean", "none"}:
            raise ValueError(f"Unsupported loss reduction: {reduction!r}")
        # 这两类标签由 processor 层注入：没有它们说明是"普通 π0.5 批次"。
        text_labels = batch.get("text_labels")
        predict_actions_t = batch.get("predict_actions")

        # Delegate only unannotated batches; PI0.5 ignores recipe action-routing masks.
        # 完全没有本模型专属标注（也没有开 FAST）时，说明是纯 π0.5 训练批次，
        # 直接回退基类，避免在通用路径上引入额外开销。
        if (
            text_labels is None
            and predict_actions_t is None
            and not getattr(self.config, "enable_fast_action_loss", False)
        ):
            return super().forward(batch, reduction=reduction)

        # Compute the host-side action-routing decision once for both flow and FAST.
        # 注意 predict_actions 可能是"每样本布尔"，这里只做一次 host 读取，
        # 后续 flow / FAST 共用同一个判断，避免多次同步 GPU。
        predict_any = predict_actions_t is None or bool(predict_actions_t.any().item())
        run_flow = self.config.flow_loss_weight > 0 and predict_any
        run_text = self.config.text_loss_weight > 0 and text_labels is not None

        loss_dict: dict[str, Any] = {}
        total: Tensor | None = None

        # Decide which losses fire this step.
        run_fast = (
            getattr(self.config, "enable_fast_action_loss", False)
            and self.config.fast_action_loss_weight > 0
            and predict_any
        )
        action_tokens = action_mask = action_code_mask = None
        if run_fast:
            # FAST 监督需要三个键：离散动作 token、其有效位 mask、码字有效位 mask。
            action_tokens = batch.get(ACTION_TOKENS)
            action_mask = batch.get(ACTION_TOKEN_MASK)
            action_code_mask = batch.get(ACTION_CODE_TOKEN_MASK)
            if action_tokens is None or action_mask is None or action_code_mask is None:
                # 缺键属于数据管线配置错误，直接报错比静默跳过更好定位。
                missing = [
                    key
                    for key, value in (
                        (ACTION_TOKENS, action_tokens),
                        (ACTION_TOKEN_MASK, action_mask),
                        (ACTION_CODE_TOKEN_MASK, action_code_mask),
                    )
                    if value is None
                ]
                raise ValueError(
                    "FineART-VLA FAST action loss is enabled, but the preprocessor did not produce "
                    f"required batch keys: {missing}."
                )

        # Flow uses one fused prefix/suffix pass; text-only batches skip the suffix.
        # 关键分支：只要算 Flow，就走"共享一次 Prefix + 联合 Forward"的融合路径，
        # Text/FAST 损失复用同一次前向得到的 prefix hidden，避免重复计算 VLM。
        if run_flow:
            flow_loss, text_loss, fast_loss = self._compute_all_losses_fused(
                batch,
                text_labels=text_labels if run_text else None,
                action_tokens=action_tokens if run_fast else None,
                action_mask=action_mask if run_fast else None,
                action_code_mask=action_code_mask if run_fast else None,
                predict_actions_t=predict_actions_t,
                reduction=reduction,
            )
            # 指标统一 detach + mean，避免把计算图带进日志系统。
            loss_dict["flow_loss"] = flow_loss.detach().mean()
            total = self.config.flow_loss_weight * flow_loss
            if text_loss is not None:
                loss_dict["text_loss"] = text_loss.detach().mean()
                total = total + self.config.text_loss_weight * text_loss
            if fast_loss is not None:
                loss_dict["fast_action_loss"] = fast_loss.detach().mean()
                total = total + self.config.fast_action_loss_weight * fast_loss
        elif run_text or run_fast:
            # 纯文本 / 纯 FAST 批次：不需要动作 Suffix，只跑一次 Prefix 前向。
            text_loss, fast_loss = self._compute_text_and_fast_loss(
                batch,
                text_labels=text_labels if run_text else None,
                action_tokens=action_tokens if run_fast else None,
                action_mask=action_mask if run_fast else None,
                action_code_mask=action_code_mask if run_fast else None,
                predict_actions_t=predict_actions_t,
                reduction=reduction,
            )
            if text_loss is not None:
                loss_dict["text_loss"] = text_loss.detach().mean()
                weighted = self.config.text_loss_weight * text_loss
                total = weighted if total is None else total + weighted
            if fast_loss is not None:
                loss_dict["fast_action_loss"] = fast_loss.detach().mean()
                weighted = self.config.fast_action_loss_weight * fast_loss
                total = weighted if total is None else total + weighted

        if total is None:
            # Both flow and text disabled — make this an obvious bug
            # rather than a silent zero loss.
            # 配置错误（权重全 0 或缺少标签）时显式抛错，避免"训练正常但什么都没学"。
            raise RuntimeError(
                "FineARTVLAPolicy.forward: both flow_loss_weight and "
                "text_loss_weight are 0 (or text_labels missing) — "
                "nothing to train."
            )

        # The shared MetricsTracker accepts Python scalars, not detached tensors.
        # Transfer the small metric vector once so flow/text losses are not dropped.
        # 一次性 stack + tolist，避免每个指标单独触发一次 GPU->CPU 同步。
        loss_dict["loss"] = total.detach().mean()
        values = torch.stack(list(loss_dict.values())).tolist()
        return total, dict(zip(loss_dict, values, strict=True))

    def _embed_supervised_prefix(
        self,
        batch: dict[str, Tensor],
        text_labels: Tensor | None,
        action_tokens: Tensor | None,
        action_mask: Tensor | None,
        *,
        suppress_prefix_grads: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, int, int]:
        """Embed images, language, and optional FAST supervision once.

        这是"Subtask 到底在哪里输入"的答案所在（架构关键点）：

            Prefix = [ 图像 token | 语言 token（高层指令 + 低层 Subtask 标签） | (可选) FAST 动作 token ]

        要点：
          1) Subtask 没有单独的网络入口，它就是语言 token 的一部分，随 PaliGemma
             一起编码；训练时用的是数据给出的"真实 Subtask"（Teacher Forcing）。
          2) text_labels 对应的位置在语言序列尾部，这里用 _mark_target_span_causal
             把那一段改成 causal，其余 Prompt 仍双向（防止标签泄漏）。
          3) 若启用 FAST，则在 Prefix 末尾再拼一段离散动作 token 的 embedding，
             它们共享同一个 lm_head 做 CE 监督。

        返回：
            prefix_embs / prefix_pad / prefix_att,
            non_fast_prefix_len（不含 FAST 的 Prefix 长度）,
            fast_len（FAST 段长度，0 表示未启用）
        """
        images, img_masks = self._preprocess_images(batch)
        # 纯 flow 的 KI 训练步里 Prefix 不参与反传，可跳过建图（省显存）。
        with torch.no_grad() if suppress_prefix_grads else nullcontext():
            prefix_embs, prefix_pad, prefix_att = self.model.embed_prefix(
                images,
                img_masks,
                batch[OBS_LANGUAGE_TOKENS],
                batch[OBS_LANGUAGE_ATTENTION_MASK],
            )
        non_fast_prefix_len = prefix_embs.shape[1]

        if text_labels is not None:
            # 约定：被监督的语言区在 Prefix 的最尾部，长度等于标签长度。
            lang_start = non_fast_prefix_len - text_labels.shape[1]
            if lang_start >= 0:
                prefix_att = _mark_target_span_causal(
                    prefix_att, text_labels, lang_start, non_fast_prefix_len
                )

        fast_len = 0
        if action_tokens is not None and action_mask is not None:
            # FAST 段：把离散动作 token 也当作"语言 token"嵌入，追加到 Prefix 末尾。
            fast_emb = self.model.paligemma_with_expert.embed_language_tokens(action_tokens)
            fast_len = action_tokens.shape[1]
            prefix_embs = torch.cat([prefix_embs, fast_emb], dim=1)
            prefix_pad = torch.cat([prefix_pad, action_mask.to(prefix_pad.dtype)], dim=1)
            # FAST 段整体按 causal 处理（自回归预测下一个动作码字）。
            prefix_att = torch.cat(
                [
                    prefix_att,
                    torch.ones(
                        (action_tokens.shape[0], fast_len),
                        dtype=torch.bool,
                        device=prefix_embs.device,
                    ),
                ],
                dim=1,
            )

        return prefix_embs, prefix_pad, prefix_att, non_fast_prefix_len, fast_len

    def _compute_all_losses_fused(
        self,
        batch: dict[str, Tensor],
        text_labels: Tensor | None,
        action_tokens: Tensor | None,
        action_mask: Tensor | None,
        action_code_mask: Tensor | None,
        predict_actions_t: Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Compute flow, text and FAST losses from one shared prefix.

        联合训练的性能核心：一次 Prefix 编码 + 一次联合 Transformer Forward，
        同时得到：
          - flow_loss  ：来自 Action Expert 的 suffix hidden
          - text_loss  ：来自 VLM 的 prefix hidden（语言目标位置）
          - fast_loss  ：来自 VLM 的 prefix hidden（FAST 段）
        相比"分别跑两遍完整前向"，这里省掉一整次 PaliGemma 前向。
        """
        # ---- preamble (mirrors PI05Pytorch.forward) ------------------
        actions = self.prepare_action(batch)

        # Flow-only KI steps have no live gradient path through the prefix.
        # 只有"纯 flow"（没有文本/FAST 监督）时才允许丢掉 Prefix 的梯度路径；
        # 一旦有语言或 FAST 监督，Prefix 必须保留计算图，否则 Text/FAST 损失无法训练。
        suppress_prefix_grads = (
            text_labels is None
            and action_tokens is None
            and getattr(self.config, "knowledge_insulation", False)
        )

        prefix_embs, prefix_pad, prefix_att, non_fast_prefix_len, fast_len = self._embed_supervised_prefix(
            batch,
            text_labels,
            action_tokens,
            action_mask,
            suppress_prefix_grads=suppress_prefix_grads,
        )

        # Amortized flow reuses one VLM prefix across fresh denoising targets.
        # flow_num_repeats > 1：同一个 Prefix 配 K 组独立 (噪声, 时间) 采样，
        # 提高单位算力下的 flow 监督密度（Prefix 只算一次）。
        num_repeats = int(getattr(self.config, "flow_num_repeats", 1))
        if num_repeats > 1:
            prefix_out, flow_loss = self._amortized_prefix_and_flow(
                actions,
                prefix_embs,
                prefix_pad,
                prefix_att,
                non_fast_prefix_len,
                fast_len,
                predict_actions_t,
                num_repeats,
                suppress_prefix_grads=suppress_prefix_grads,
                reduction=reduction,
            )
        else:
            prefix_out, flow_loss = self._combined_prefix_and_flow(
                actions,
                prefix_embs,
                prefix_pad,
                prefix_att,
                non_fast_prefix_len,
                fast_len,
                predict_actions_t,
                suppress_prefix_grads=suppress_prefix_grads,
                reduction=reduction,
            )

        # Text / FAST CE 复用同一次前向得到的 prefix_out，不再重跑 VLM。
        text_loss, fast_loss = self._prefix_ce_losses(
            prefix_out,
            text_labels,
            action_tokens,
            action_code_mask,
            fast_len,
            predict_actions_t,
            reduction,
        )
        return flow_loss, text_loss, fast_loss

    def _combined_prefix_and_flow(
        self,
        actions: Tensor,
        prefix_embs: Tensor,
        prefix_pad: Tensor,
        prefix_att: Tensor,
        non_fast_prefix_len: int,
        fast_len: int,
        predict_actions_t: Tensor | None,
        suppress_prefix_grads: bool = False,
        reduction: str = "mean",
    ) -> tuple[Tensor, Tensor]:
        """Run the single-repeat combined prefix and action path.

        这是"语言与动作如何联合 Attention"的主路径（flow_num_repeats == 1）：
          1) 采样 (t, ε) 构造 x_t / u_t；
          2) 把 x_t 编码成 Suffix（动作分支）；
          3) 与 Prefix（图像 + 高层指令 + Subtask + 可选 FAST）拼成一个序列；
          4) 双专家联合前向，同时拿到 prefix_out（供 CE）与 suffix_out（供 Flow）；
          5) 只对真实动作维度算 Flow MSE。
        """

        # ---- 采样与插值：x_t = t·ε + (1-t)·a，目标速度 u_t = ε - a ----
        noise = self.model.sample_noise(actions.shape, actions.device)
        time = self.model.sample_time(actions.shape[0], actions.device)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # ---- suffix: noisy actions ----------------------------------
        suffix_embs, suffix_pad, suffix_att, adarms_cond = self.model.embed_suffix(x_t, time)

        # ---- bf16 alignment (mirrors PI05Pytorch.forward) -----------
        # 与模型权重的 dtype 对齐，避免联合层内部隐式类型转换。
        first_layer = self.model.paligemma_with_expert.paligemma.model.language_model.layers[0]
        if first_layer.self_attn.q_proj.weight.dtype == torch.bfloat16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)

        # Block suffix-to-FAST attention to prevent trivial action leakage.
        # 防泄漏关键：Flow Suffix 不能看到 FAST 动作 token。否则 Action Expert 在训练时
        # 可以直接"抄"真实动作的离散编码，Flow 损失会虚假下降，推理时却没有这个输入。
        if fast_len > 0:
            fast_start = non_fast_prefix_len
            fast_end = non_fast_prefix_len + fast_len  # = prefix_pad.shape[1]
            att_2d_masks[:, fast_end:, fast_start:fast_end] = False

        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        if fast_len > 0:
            # Position flow parallel to FAST so its RoPE offsets match inference without FAST.
            # 训练时前缀多了 FAST 段，但推理时没有。为了让动作 Suffix 的 RoPE 位置
            # 与推理一致，这里按"不含 FAST 的有效前缀长度"重新计算 Suffix 起始位置。
            non_fast_valid = prefix_pad[:, :non_fast_prefix_len].sum(dim=1, keepdim=True)
            suffix_pos = non_fast_valid + torch.cumsum(suffix_pad, dim=1) - 1
            position_ids = torch.cat([position_ids[:, : prefix_pad.shape[1]], suffix_pos], dim=1)
        att_2d_masks_4d = self.model._prepare_attention_masks_4d(att_2d_masks, dtype=prefix_embs.dtype)

        # ---- forward (capture BOTH expert outputs) ------------------
        # 与底层 forward 的区别：这里必须保留 prefix_out，因为 Text CE / FAST CE 要用它。
        ki_kwargs = self._ki_forward_kwargs(suppress_prefix_grads=suppress_prefix_grads)
        (prefix_out, suffix_out), _ = self.model.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
            **ki_kwargs,
        )

        # ---- flow loss (mirrors PI05Pytorch.forward) ----------------
        suffix_out_slice = suffix_out[:, -self.model.config.chunk_size :].to(dtype=torch.float32)
        v_t = self.model.action_out_proj(suffix_out_slice)
        flow_per_dim = functional.mse_loss(u_t, v_t, reduction="none")
        # Truncate to the actual action dimensionality (PI05 pads
        # internally to max_action_dim).
        # 重要：π0.5 内部会把动作补齐到 max_action_dim，补齐维度没有监督意义，
        # 若计入平均会稀释真实动作维度的 loss，因此这里按真实维度截断。
        if self.config.output_features is None:
            raise ValueError("output_features must be configured before computing actions")
        original_action_dim = self.config.output_features[ACTION].shape[0]
        flow_per_dim = flow_per_dim[:, :, :original_action_dim]
        per_sample_flow = flow_per_dim.mean(dim=(1, 2))
        flow_loss = _reduce_action_loss(per_sample_flow, predict_actions_t, reduction)
        return prefix_out, flow_loss

    def _ki_forward_kwargs(self, suppress_prefix_grads: bool = False, flex_masks=None) -> dict[str, Any]:
        """Joint-layer hooks for PaliGemmaWithExpertModel.forward (see ``compute_layer_complete``).

        把 KI 相关的三类钩子打包成 kwargs 透传给底层联合层：
          - suppress_prefix_grads：动作损失不通过注意力更新 Prefix（真正的 detach 在底层）；
          - attention_fn：替换注意力实现（FlexAttention 块掩码 / 手写 fp32-softmax）；
          - norm_backend：替换 AdaRMS 归一化的实现（FlashRT 融合 kernel）。
        优先级：有 flex_masks 时用 FlexAttention；否则按配置决定是否用手写注意力。
        """
        kwargs: dict[str, Any] = {}
        if suppress_prefix_grads:
            kwargs["suppress_prefix_grads"] = True
        if flex_masks is not None:
            kwargs["attention_fn"] = _flex_attention_fn(flex_masks)
        elif self.config.use_manual_attention:
            kwargs["attention_fn"] = _manual_attention_fn(self.config.manual_attention_scope)
        norm_backend = getattr(self, "_flashrt_adarms", None)
        if norm_backend is not None:
            kwargs["norm_backend"] = norm_backend
        return kwargs

    def _amortized_prefix_and_flow(
        self,
        actions: Tensor,
        prefix_embs: Tensor,
        prefix_pad: Tensor,
        prefix_att: Tensor,
        non_fast_prefix_len: int,
        fast_len: int,
        predict_actions_t: Tensor | None,
        num_repeats: int,
        suppress_prefix_grads: bool = False,
        reduction: str = "mean",
    ) -> tuple[Tensor, Tensor]:
        """Run K independent action draws against one shared VLM prefix.

        摊销（amortized）训练：Prefix（图像 + 语言，计算最贵）只编码一次，
        然后为它配 K 组互相独立的 (噪声 ε, 时间 t) 采样，得到 K 个动作监督信号。
        等价于把 batch 放大 K 倍做 flow 训练，但省掉 K-1 次 VLM 前向。

        实现要点：
          * 动作 Suffix 按 (B, K*chunk, D) 排列，K 个块在序列维度拼接；
          * 注意力掩码必须保证"块对角"：第 j 组只能看自己这一组动作，
            否则不同噪声采样之间互相泄漏，K 组就退化成同一组；
          * 每组使用独立的 AdaRMS 条件（时间），因此 cond 需要按块广播；
          * 最终 Flow Loss 在 K 个块上取平均。
        """

        model = self.model
        k = num_repeats
        chunk = self.config.chunk_size
        batch_size, prefix_len = prefix_pad.shape

        first_layer = model.paligemma_with_expert.paligemma.model.language_model.layers[0]
        use_bf16 = first_layer.self_attn.q_proj.weight.dtype == torch.bfloat16
        if use_bf16:
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        # ---- K suffix blocks: independent noise/time draws ----------
        # Embed all independent K draws in one flattened batch.
        # 把 K*B 个样本摊平后一次性 embed_suffix，再 reshape 回 (B, K*chunk, D)，
        # 这样只调用一次算子，避免 K 次 Python 循环。
        noise = model.sample_noise((k * batch_size, *actions.shape[1:]), actions.device)
        time = model.sample_time(k * batch_size, actions.device)
        actions_rep = actions.repeat(k, 1, 1)  # (k*B, chunk, motor_dim)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions_rep
        u_t = (noise - actions_rep).view(k, batch_size, chunk, -1).transpose(0, 1)  # (B, k, chunk, motor)
        s_embs, suffix_pad, suffix_att, adarms = model.embed_suffix(x_t, time)
        if use_bf16:
            s_embs = s_embs.to(dtype=torch.bfloat16)
        # K 组共用同一份 suffix_pad / suffix_att（形状相同），取前 B 份即可。
        suffix_pad = suffix_pad[:batch_size]
        suffix_att = suffix_att[:batch_size]
        suffix_embs = (
            s_embs.view(k, batch_size, chunk, -1).transpose(0, 1).reshape(batch_size, k * chunk, -1)
        )  # (B, k*chunk, D)
        # Broadcast each draw's AdaRMS condition over its action chunk.
        # 每个采样有自己的时间条件，但该条件要广播到它对应的整段 chunk 上。
        adarms_cond = (
            adarms.view(k, batch_size, 1, adarms.shape[-1])
            .expand(k, batch_size, chunk, adarms.shape[-1])
            .transpose(0, 1)
            .reshape(batch_size, k * chunk, adarms.shape[-1])
        )  # (B, k*chunk, cond_dim)

        # Prefix rows cannot see action blocks; each action block sees only itself and the prefix.
        # 选择掩码实现：满足条件时用 FlexAttention（省显存、速度快）；
        # 任何一步失败（编译/初始化异常）就永久关闭 FlexAttention，回退到显式 SDPA mask。
        use_flex = (
            self.config.use_flex_attention
            and getattr(self.config, "knowledge_insulation", False)
            and not getattr(self, "_flex_attention_disabled", False)
            and _get_flex_fns(prefix_pad.device) is not None
        )
        flex_masks = None
        if use_flex:
            try:
                if not hasattr(self, "_flex_mask_builder"):
                    self._flex_mask_builder = _FlexMaskBuilder()
                flex_masks = self._flex_mask_builder.build(
                    prefix_pad, prefix_att, non_fast_prefix_len, k, chunk
                )
            except Exception as exc:
                logger.warning("FineART-VLA: FlexAttention initialization failed (%s); using SDPA.", exc)
                self._flex_attention_disabled = True
        if flex_masks is not None:
            att_2d_4d = None
        else:
            # ---- 显式 2D mask 回退路径 ----------------------------------
            device = prefix_pad.device
            prefix_att_2d = make_att_2d_masks(prefix_pad, prefix_att)  # (B, P, P)
            # Prefix 行看不到任何动作块：右侧补零。
            prefix_rows = torch.cat(
                [
                    prefix_att_2d,
                    torch.zeros(batch_size, prefix_len, k * chunk, dtype=torch.bool, device=device),
                ],
                dim=2,
            )

            # 动作行可以看到 Prefix；若启用 FAST，则屏蔽 FAST 段（防泄漏，同单路路径）。
            action_to_prefix = prefix_pad[:, None, :].expand(batch_size, k * chunk, prefix_len).clone()
            if fast_len > 0:
                action_to_prefix[:, :, non_fast_prefix_len:prefix_len] = False
            # 动作块内部的可见性来自预注册的块对角 buffer：第 j 块只能看第 j 块。
            action_to_action = self._flow_block_diag[None].expand(batch_size, k * chunk, k * chunk)
            action_rows = torch.cat([action_to_prefix, action_to_action], dim=2)

            att_2d = torch.cat([prefix_rows, action_rows], dim=1)  # (B, P + k*chunk, P + k*chunk)
            att_2d_4d = model._prepare_attention_masks_4d(att_2d, dtype=prefix_embs.dtype)

        # Restart every independent flow block after the non-FAST prefix to match inference RoPE.
        # 每个动作块的位置编号都从"非 FAST Prefix 的有效长度"重新开始，
        # 保证与推理阶段（没有 FAST 段）的 RoPE 偏移一致；K 个块共享同一套偏移。
        if fast_len > 0:
            prefix_offsets = prefix_pad[:, :non_fast_prefix_len].sum(dim=-1)[:, None]
        else:
            prefix_offsets = torch.sum(prefix_pad, dim=-1)[:, None]
        block_positions = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1  # (B, chunk)
        position_ids = torch.cat([torch.cumsum(prefix_pad, dim=1) - 1, block_positions.repeat(1, k)], dim=1)

        ki_kwargs = self._ki_forward_kwargs(suppress_prefix_grads, flex_masks)
        (prefix_out, suffix_out), _ = model.paligemma_with_expert.forward(
            attention_mask=att_2d_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
            **ki_kwargs,
        )

        # ---- flow loss averaged over the K blocks -------------------
        # Project all blocks together before averaging their losses.
        # 一次性投影全部 K*chunk 个位置，避免 K 次投影调用。
        if self.config.output_features is None:
            raise ValueError("output_features must be configured before computing actions")
        original_action_dim = self.config.output_features[ACTION].shape[0]
        v_t = model.action_out_proj(suffix_out.to(dtype=torch.float32))
        v_t = v_t.view(batch_size, k, chunk, -1)  # (B, k, chunk, motor)
        # 只在真实动作维度上算 MSE（补齐维度不计入），再对 k/chunk/dim 取平均。
        flow_per_dim = functional.mse_loss(u_t, v_t, reduction="none")[..., :original_action_dim]
        per_sample_flow = flow_per_dim.mean(dim=(1, 2, 3))
        flow_loss = _reduce_action_loss(per_sample_flow, predict_actions_t, reduction)
        return prefix_out, flow_loss

    def _prefix_ce_losses(
        self,
        prefix_out: Tensor | None,
        text_labels: Tensor | None,
        action_tokens: Tensor | None,
        action_code_mask: Tensor | None,
        fast_len: int,
        predict_actions_t: Tensor | None,
        reduction: str = "mean",
    ) -> tuple[Tensor | None, Tensor | None]:
        """Compute enabled text and FAST losses from the shared prefix output.

        Text CE 与 FAST CE 的"取数位置"都在这里确定，二者共用同一个 lm_head：

            Prefix 布局： [ 图像 | 语言(Prompt + Subtask 标签) | FAST 动作 token ]
                                      ↑ text_hidden                ↑ fast_hidden

        - text_hidden 取语言标签对应的那一段（如果后面接了 FAST 段，
          需要从倒数 (fast_len + lang_len) 到 -fast_len 的位置切出来）；
        - fast_hidden 取最末尾的 fast_len 个位置。
        """
        lm_head = self.model.paligemma_with_expert.paligemma.lm_head

        text_loss: Tensor | None = None
        if text_labels is not None and prefix_out is not None:
            lang_len = text_labels.shape[1]
            if fast_len > 0:
                # FAST 段在最后，语言目标区要整体前移 fast_len。
                text_hidden = prefix_out[:, -(fast_len + lang_len) : -fast_len, :]
            else:
                text_hidden = prefix_out[:, -lang_len:, :]
            # Liger avoids materializing the full vocabulary logits tensor.
            # 复用 PaliGemma 的 lm_head 权重做 Next-Token CE（没有新建 LLM Head）。
            text_loss = _shifted_lin_ce(
                text_hidden,
                lm_head.weight,
                text_labels,
                z_loss_weight=getattr(self.config, "text_ce_z_loss_weight", 0.0),
                compiled=self.config.use_compiled_text_ce,
                reduction=reduction,
            )

        fast_loss: Tensor | None = None
        if fast_len > 0 and prefix_out is not None and action_code_mask is not None:
            # FAST 段位于 Prefix 最末尾。
            fast_hidden = prefix_out[:, -fast_len:, :]
            fast_loss = _fast_lin_ce(
                fast_hidden,
                lm_head.weight,
                action_tokens,
                action_code_mask,
                predict_actions_t,
                compiled=self.config.use_compiled_text_ce,
                reduction=reduction,
            )

        return text_loss, fast_loss

    def _compute_text_and_fast_loss(
        self,
        batch: dict[str, Tensor],
        text_labels: Tensor | None,
        action_tokens: Tensor | None,
        action_mask: Tensor | None,
        action_code_mask: Tensor | None,
        predict_actions_t: Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[Tensor | None, Tensor | None]:
        """Single prefix forward → text CE + FAST CE.

        Embed [images, language] (and FAST when requested) once, run
        one backbone forward, then slice the resulting hidden states
        at the language and FAST positions to compute both CE losses.
        Bit-equivalent to running the two losses in separate forwards
        because the segment-aware ``make_att_2d_masks`` keeps FAST
        tokens invisible to language tokens, so adding FAST to the
        prefix doesn't perturb the hidden states at language positions.

        Returns ``(text_loss, fast_loss)``. Either can be ``None`` if
        the caller doesn't want that head.

        与 _compute_all_losses_fused 的区别：这条路径不含动作 Suffix（不算 Flow），
        因此只需要一次 Prefix 前向，适合"纯文本 / 纯 FAST"训练批次。
        """

        prefix_embs, prefix_pad, prefix_att, _, fast_len = self._embed_supervised_prefix(
            batch,
            text_labels,
            action_tokens,
            action_mask,
        )
        att_2d = make_att_2d_masks(prefix_pad, prefix_att)
        position_ids = torch.cumsum(prefix_pad, dim=1) - 1
        att_2d_4d = self.model._prepare_attention_masks_4d(att_2d, dtype=prefix_embs.dtype)

        (vlm_out, _), _ = self.model.paligemma_with_expert.forward(
            attention_mask=att_2d_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=False,
        )
        if vlm_out is None:
            raise RuntimeError("FineART-VLA text+fast loss: VLM forward returned no hidden states.")
        return self._prefix_ce_losses(
            vlm_out,
            text_labels,
            action_tokens,
            action_code_mask,
            fast_len,
            predict_actions_t,
            reduction,
        )

    def supports_text_generation(self) -> bool:
        # 只有训练过 Text CE（text_loss_weight > 0）的 checkpoint 才具备生成能力。
        return self.config.text_loss_weight > 0

    @torch.no_grad()
    def generate_text(self, batch: dict[str, Tensor]) -> str:
        """Generate from the checkpoint recipe rendered by the shared runtime pipeline.

        这是"推理阶段一"的统一入口：输入一条 observation，输出低层 Subtask 文本。
        约束：
          - 只支持单条 observation（自回归采样按 batch=1 实现）；
          - memory_scratchpad 类型的 checkpoint 需要专门的控制器，这里显式拒绝。
        """
        if self.config.memory_scratchpad:
            raise ValueError(
                "Combined memory/subtask checkpoints require a scratchpad-aware controller; "
                "the shared autosteer runtime accepts only a subtask response."
            )
        if self._batch_size_from_observation(batch) != 1:
            raise ValueError("FineART-VLA text generation requires one observation.")
        return self.select_message(batch)

    def select_message(
        self,
        batch: dict[str, Tensor],
        *,
        max_new_tokens: int = 128,
        min_new_tokens: int = 0,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        tokenizer: Any = None,
        suppress_loc_tokens: bool = False,
        use_kv_cache: bool = True,
    ) -> str:
        """Generate text continuation from a multimodal prefix (used by the runtime CLI).

        ``suppress_loc_tokens=True`` masks PaliGemma's reserved ``<locDDDD>`` ids
        ([256000, 257024)) before sampling — the pretraining prior drifts back to
        them on small text-CE budgets. Pass ``True`` for subtask/memory/plan,
        ``False`` for VQA (spatial answers legitimately emit ``<loc>``).

        自回归生成流程（推理阶段一）：
          1) 编码 [图像 + 语言 Prompt] 得到 Prefix；
          2) 用 PaliGemma 前向得到隐藏状态，经复用的 lm_head 取最后一个位置的 logits；
          3) 贪心 / 温度 / top-p 采样下一个 token；
          4) 把新 token 的 embedding 接回序列，循环直到 EOS 或达到上限；
          5) Tokenizer 解码成可读字符串（这就是"语言模块输出能否变成文本"的答案：可以）。

        两个重要工程细节：
          - 采样前会屏蔽 FAST 动作码字，避免模型把动作 token 当成文本"说"出来；
          - 共享 runtime 会对 prompt 做右填充，因此起始位置必须取"最后一个有效位"，
            不能直接取 hidden[:, -1]。
        """
        self.eval()

        # tokenizer 需要补注册 <loc> token 才能与 checkpoint 词表对齐；按名字缓存。
        if tokenizer is None:
            tokenizer = _get_loc_tokenizer(
                self.config.text_tokenizer_name, AutoTokenizer, register_paligemma_loc_tokens
            )
        if eos_token_id is None:
            eos_token_id = tokenizer.eos_token_id

        # 收集需要强制屏蔽的 special token id（用于 min_new_tokens 阶段防止开局就 EOS）。
        special_ids: set[int] = set()
        try:
            for sid in tokenizer.all_special_ids or []:
                if sid is not None:
                    special_ids.add(int(sid))
        except Exception:  # noqa: BLE001  # nosec B110
            pass
        if eos_token_id is not None:
            special_ids.add(int(eos_token_id))

        images, img_masks = self._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        # 只编码一次 Prefix（图像最贵），后续 token 逐个增量解码。
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(
            images, img_masks, tokens, masks
        )

        device = prefix_embs.device
        bsize = prefix_embs.shape[0]
        ones_step = torch.ones((bsize, 1), dtype=torch.bool, device=device)

        current_embs = prefix_embs
        current_pad = prefix_pad_masks
        current_att = prefix_att_masks
        generated: list[int] = []
        new_emb = None

        # Cache the image-heavy prefix; disabling the cache retains the full-recompute parity path.
        # use_kv_cache=True：Prefix 的 K/V 只算一次，每步只喂新 token（快）；
        # False：每步重算整个序列（慢但便于对拍 / 规避 cache 兼容问题）。
        cache = None

        backbone = self.model.paligemma_with_expert
        lm_head = backbone.paligemma.lm_head

        # Use q_proj's dtype because norms and embeddings may remain fp32 while SDPA queries are bf16.
        backbone_dtype = backbone.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype

        for _ in range(max_new_tokens):
            if cache is None:
                # 首次（或关闭 cache）：跑完整双向 Prefix。
                step_embs = current_embs
                att_2d = make_att_2d_masks(current_pad, current_att)
                position_ids = torch.cumsum(current_pad, dim=1) - 1
                att_2d_4d = self.model._prepare_attention_masks_4d(att_2d, dtype=backbone_dtype)
            else:
                # 增量解码：只喂最后一个 token，但 mask 仍是"整段有效位"（历史 K/V 在 cache 里）。
                step_embs = new_emb
                att_2d = current_pad[:, None, :]
                att_2d_4d = self.model._prepare_attention_masks_4d(att_2d, dtype=backbone_dtype)
                position_ids = (torch.cumsum(current_pad, dim=1) - 1)[:, -1:]
            (vlm_out, _), new_cache = backbone.forward(
                attention_mask=att_2d_4d,
                position_ids=position_ids,
                past_key_values=cache,
                inputs_embeds=[step_embs, None],
                use_cache=use_kv_cache,
            )
            if use_kv_cache:
                cache = new_cache
            if vlm_out is None:
                break
            # Shared runtime tokenization right-pads prompts; generation must not
            # start from a padded position. Cached steps already contain one token.
            # 见 _last_valid_prefix_hidden：右填充下必须取"最后一个有效位置"。
            last = _last_valid_prefix_hidden(vlm_out, current_pad) if vlm_out.shape[1] > 1 else vlm_out
            last = last.to(lm_head.weight.dtype)
            logits_step = lm_head(last)[:, -1]  # (B, V)
            # 生成前 min_new_tokens 个 token 时禁止 special token，避免空回答。
            if special_ids and len(generated) < min_new_tokens:
                for sid in special_ids:
                    logits_step[..., sid] = float("-inf")
            # Suppress FAST-only vocabulary that otherwise leaks into generated text.
            # FAST 码字落在词表尾部，必须屏蔽，否则模型可能输出"动作码"而不是语言。
            vocab_size = logits_step.shape[-1]
            fast_skip = int(getattr(self.config, "fast_skip_tokens", 128))
            fast_lo = vocab_size - 1 - fast_skip - (_FAST_ACTION_VOCAB_SIZE - 1)
            if 0 < fast_lo < 256000:
                logits_step[..., fast_lo:256000] = float("-inf")
            # <locDDDD> 是 PaliGemma 的定位 token；做 Subtask/计划生成时应屏蔽，
            # 做 VQA（空间坐标回答）时才允许出现。
            if suppress_loc_tokens:
                logits_step[..., 256000:257024] = float("-inf")
            next_ids = self._sample_next_token(logits_step, temperature, top_p)
            tok_id = int(next_ids[0].item())
            generated.append(tok_id)
            if eos_token_id is not None and tok_id == eos_token_id:
                break

            # embed_language_tokens already applies the Gemma sqrt(hidden) scale (tf>=5.4.0).
            new_emb = backbone.embed_language_tokens(next_ids.unsqueeze(0))
            # Both paths track valid keys, but only recompute retains full embedding history.
            current_pad = torch.cat([current_pad, ones_step], dim=1)
            if not use_kv_cache:
                # 无 cache 路径必须把新 token 拼回 embedding 序列，下一步整体重算。
                current_embs = torch.cat([current_embs, new_emb], dim=1)
                current_att = torch.cat([current_att, ones_step], dim=1)

        # 解码成可读文本：这就是完整的两阶段推理中的"语言输出"。
        decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not decoded and generated:
            logger.debug("FineART-VLA generated an empty text response; raw token IDs: %s", generated[:16])
        return decoded

    @staticmethod
    def _batch_size_from_observation(batch: dict[str, Any]) -> int:
        """从 observation 推断 batch size：优先用 state，其次用任一图像键。

        文本生成目前只支持 batch=1，这个函数用于在入口处做快速校验。
        """
        state = batch.get("observation.state")
        if isinstance(state, Tensor) and state.ndim > 0:
            return int(state.shape[0])
        for key, value in batch.items():
            if isinstance(key, str) and key.startswith("observation.images.") and torch.is_tensor(value):
                return int(value.shape[0])
        return 1

    @staticmethod
    def _sample_next_token(logits: Tensor, temperature: float, top_p: float) -> Tensor:
        """按温度 / top-p 从 logits 采样下一个 token。

        temperature <= 0 视为贪心（确定性解码，适合 Subtask 这种要求稳定的场景）；
        top_p < 1 时使用 nucleus sampling：只保留累计概率不超过 p 的最小集合。
        """
        if temperature <= 0.0:
            return logits.argmax(dim=-1)
        scaled = logits / max(temperature, 1e-6)
        probs = torch.softmax(scaled, dim=-1)
        if top_p < 1.0:
            sorted_p, sorted_ix = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sorted_p, dim=-1)
            # 累计概率超过 p 之后的位置全部置零；保留第一个（mask[...,0]=False）。
            mask = cum > top_p
            mask[..., 0] = False
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            # 重新归一化，避免 masked 之后概率和不等于 1。
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            choice = torch.multinomial(sorted_p, num_samples=1)
            return sorted_ix.gather(-1, choice).squeeze(-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @classmethod
    def _load_as_safetensor(cls, model, model_file: str, map_location: str, strict: bool):
        """Load native FineART-VLA weights, converting PI0.5/OpenPI ones such as ``lerobot/pi05_base``.

        权重加载的两种情形：
          * 原生 FineART-VLA checkpoint：所有键都以 "model." 开头，直接走基类加载；
          * π0.5 / OpenPI 格式 checkpoint：先用 _convert_openpi_state_dict 做键名映射，
            再用 load_state_dict 加载（因此可以直接拿 lerobot/pi05_base 当初始化）。
        """
        with safe_open(model_file, framework="pt") as checkpoint:
            # safe_open handles expose .keys() but are not iterable themselves.
            native = all(key.startswith("model.") for key in checkpoint.keys())  # noqa: SIM118
        if native:
            return super()._load_as_safetensor(model, model_file, map_location, strict)
        logger.info("FineART-VLA: converting PI0.5-format checkpoint %s", model_file)
        state_dict = load_file(model_file, device=resolve_safetensors_device(map_location))
        state_dict = model._convert_openpi_state_dict(state_dict)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
        log_model_loading_keys(missing_keys, unexpected_keys)
        return model

    def _prepare_pretrained_state_dict(self, remapped_state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        """预训练权重预处理：缺失 lm_head 时用语言 embedding 权重初始化。

        为什么可以这样做：Text CE 复用 PaliGemma 的 lm_head；许多 π0.5 checkpoint
        并不带独立的 lm_head 权重（原本不做文本生成）。PaliGemma 的语言头与
        embed_tokens 是"绑定权重"设计，因此用 embedding 权重复制初始化是合理的，
        可以让 Text CE 从一个"语义上已经对齐"的起点开始训练，而不是随机初始化。
        """
        remapped_state_dict = super()._prepare_pretrained_state_dict(remapped_state_dict)
        lm_head_key = "model.paligemma_with_expert.paligemma.lm_head.weight"
        embed_tokens_key = "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        if lm_head_key not in remapped_state_dict and embed_tokens_key in remapped_state_dict:
            remapped_state_dict[lm_head_key] = remapped_state_dict[embed_tokens_key].clone()
        return remapped_state_dict

    def get_optim_params(self):
        """Return policy parameters, optionally split into LR-scaled groups.

        Three orthogonal multipliers scale the base ``optimizer_lr``:
        ``lm_head_lr_scale`` (PaliGemma ``lm_head`` + tied ``embed_tokens``),
        ``backbone_lr_scale`` (the rest of the PaliGemma tower), and
        ``action_expert_lr_scale`` (the Gemma expert + action/time projection
        heads). The cosine scheduler multiplies every group by the same lambda
        each step so the ratios are preserved across decay. AdamW backend
        options stay in these policy-local parameter groups. Optional conditioning
        controls split time MLPs and adaptive normalization projections from the
        expert; their LR is additionally multiplied by ``conditioning_lr_scale``.

        为什么要分组：FineART-VLA 同时训练"语言生成"和"动作预测"，两部分对学习率的
        敏感度差别很大（语言头容易过拟合、动作专家需要更快适应）。分组后可以：
          - lm_head / embed_tokens：同一组（两者权重绑定，必须一起更新）；
          - backbone（PaliGemma 其余部分）：通常最慢；
          - action_expert（Gemma Expert + 动作/时间投影）：通常最快；
          - conditioning（时间 MLP / AdaRMS 调制投影）：可选再乘一个系数做稳定化。
        所有组共享同一个 cosine 调度乘子，因此组间比例在整个训练过程中保持不变。
        """
        head_scale = float(getattr(self.config, "lm_head_lr_scale", 1.0))
        backbone_scale = float(getattr(self.config, "backbone_lr_scale", 1.0))
        expert_scale = float(getattr(self.config, "action_expert_lr_scale", 1.0))
        conditioning_scale = self.config.conditioning_lr_scale
        split_conditioning = conditioning_scale != 1.0
        # AdamW 后端选项（foreach / fused）随组下发，保持全局一致。
        backend = {
            "foreach": getattr(self.config, "optimizer_foreach", False),
            "fused": getattr(self.config, "optimizer_fused", True),
        }
        if head_scale == 1.0 and backbone_scale == 1.0 and expert_scale == 1.0 and not split_conditioning:
            # 所有缩放都是 1：退化成单个参数组，避免无意义的分组开销。
            return [{"params": self.parameters(), **backend}]

        # Keep the tied LM projection and embeddings in the same optimizer group.
        head_substrings = (
            "paligemma_with_expert.paligemma.lm_head.",
            "paligemma_with_expert.paligemma.model.language_model.embed_tokens.",
        )
        backbone_substring = "paligemma_with_expert.paligemma."
        head_params: list[torch.nn.Parameter] = []
        backbone_params: list[torch.nn.Parameter] = []
        expert_params: list[torch.nn.Parameter] = []
        conditioning_params: list[torch.nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                # 冻结参数（如冻结视觉塔）不进入优化器。
                continue
            if any(s in name for s in head_substrings):
                head_params.append(p)
            elif backbone_substring in name:
                backbone_params.append(p)
            elif split_conditioning and (
                name.startswith(("model.time_mlp_in.", "model.time_mlp_out."))
                or (
                    "paligemma_with_expert.gemma_expert." in name
                    and any(
                        part in name
                        for part in (
                            ".input_layernorm.dense.",
                            ".post_attention_layernorm.dense.",
                            ".norm.dense.",
                        )
                    )
                )
            ):
                # 条件调制相关的参数（时间 MLP / AdaRMS 的 dense 投影）单独成组。
                conditioning_params.append(p)
            else:
                expert_params.append(p)
        base_lr = float(self.config.optimizer_lr)
        groups: list[dict[str, object]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": base_lr * backbone_scale, "name": "backbone"})
        if expert_params:
            groups.append({"params": expert_params, "lr": base_lr * expert_scale, "name": "action_expert"})
        if conditioning_params:
            groups.append(
                {
                    "params": conditioning_params,
                    "lr": base_lr * expert_scale * conditioning_scale,
                    "name": "conditioning",
                }
            )
        elif split_conditioning:
            # 请求了条件稳定化却没有任何参数命中：属于命名/结构变化，直接报错。
            raise RuntimeError("Conditioning stabilization requested but no conditioning parameters matched")
        if head_params:
            groups.append({"params": head_params, "lr": base_lr * head_scale, "name": "lm_head"})
        # Sanity: a non-trivial head scale that matches no params would silently
        # do nothing — surface that fast.
        if head_scale != 1.0 and not head_params:
            raise RuntimeError(
                "lm_head_lr_scale != 1.0 but no parameters matched the LM-head "
                f"name patterns: {head_substrings!r}. Did the underlying PaliGemma "
                "module rename?"
            )
        logging.info(
            "FineARTVLAPolicy LR groups (base=%.3g): backbone=%.3g (×%.3g, n=%d), "
            "action_expert=%.3g (×%.3g, n=%d), lm_head=%.3g (×%.3g, n=%d)",
            base_lr,
            base_lr * backbone_scale,
            backbone_scale,
            len(backbone_params),
            base_lr * expert_scale,
            expert_scale,
            len(expert_params),
            base_lr * head_scale,
            head_scale,
            len(head_params),
        )
        for group in groups:
            group.update(backend)
        return groups

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """推理阶段二入口：根据语言条件（含 Subtask）预测一段动作。

        分支逻辑：
          - 没有 OBS_LANGUAGE_CAUSAL_MARKS：说明语言条件全部是"给定的 prompt"，
            直接走 π0.5 原生路径；
          - 有 causal marks：说明语言序列里包含"模型生成的 Subtask"，
            需要让这些位置在 Attention 中按 causal 处理（与训练布局一致）。
        注意：本方法不会自动调用 select_message 生成 Subtask；
        "先生成、再拼回输入"由上层 Runtime / Processor 负责。
        """
        marks = batch.get(OBS_LANGUAGE_CAUSAL_MARKS)
        if marks is None:
            return super().predict_action_chunk(batch, noise=noise, **kwargs)
        return self._predict_action_chunk_with_marks(batch, marks, noise=noise, **kwargs)

    @torch.no_grad()
    def _predict_action_chunk_with_marks(
        self,
        batch: dict[str, Tensor],
        marks: Tensor,
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Base ``predict_action_chunk`` plus causal marks on the generated-subtask span.

        与基类唯一的区别：把 marks 透传给 model.sample_actions，最终进入 embed_prefix，
        使"生成文本所在位置"按 causal 可见（对应训练期的 _mark_target_span_causal）。
        最后按真实动作维度截断，去掉 π0.5 内部补齐的维度。
        """
        self.eval()
        images, img_masks = self._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = self.model.sample_actions(
            images, img_masks, tokens, masks, lang_causal_marks=marks, noise=noise, **kwargs
        )
        if self.config.output_features is None:
            raise ValueError("output_features must be configured before computing actions")
        original_action_dim = self.config.output_features[ACTION].shape[0]
        return actions[:, :, :original_action_dim]
