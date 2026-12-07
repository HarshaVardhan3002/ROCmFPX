from __future__ import annotations

import json
import os

from typing import Iterable

import torch
from torch import Tensor

from .base import ModelBase, SentencePieceTokenTypes, TextModel, gguf, logger


@ModelBase.register("EkaV1ForCausalLM")
@ModelBase.example("soketlabs/EKA-1")
class EkaV1Model(TextModel):
    """Soket EKA-1 (RASLNet): Mamba-2 (M), latent MoE (E) and MLA attention (*) layers."""
    model_arch = gguf.MODEL_ARCH.EKA

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pattern = self.hparams["hybrid_override_pattern"]
        assert len(pattern) == self.block_count, f"pattern {len(pattern)} != {self.block_count} layers"
        assert set(pattern) <= set("ME*"), f"unsupported layer kinds in {pattern!r}"
        self.pattern = pattern
        self.d_inner = self.hparams["mamba_num_heads"] * self.hparams["mamba_head_dim"]
        self.n_group = self.hparams["mamba_num_groups"]
        self._experts: dict[int, dict[str, Tensor]] = {}

    def set_vocab(self):
        # Unigram SentencePiece with byte fallback and no normalizer (llama.cpp "t5" / UGM tokenizer)
        os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
        from sentencepiece import SentencePieceProcessor
        from sentencepiece import sentencepiece_model_pb2 as model

        path = self.dir_model / "tokenizer.model"
        proto = model.ModelProto()  # ty: ignore[unresolved-attribute]
        proto.ParseFromString(path.read_bytes())
        assert proto.trainer_spec.model_type == 1, "EKA-1 tokenizer is expected to be Unigram"

        sp = SentencePieceProcessor()
        sp.LoadFromFile(str(path))
        vocab_size = self.hparams["vocab_size"]
        assert sp.vocab_size() == vocab_size

        tokens: list[bytes] = []
        scores: list[float] = []
        toktypes: list[int] = []
        for i in range(vocab_size):
            tokens.append(sp.IdToPiece(i).encode("utf-8"))
            scores.append(sp.GetScore(i))
            if sp.IsUnknown(i):
                toktypes.append(SentencePieceTokenTypes.UNKNOWN)
            elif sp.IsControl(i):
                toktypes.append(SentencePieceTokenTypes.CONTROL)
            elif sp.IsUnused(i):
                toktypes.append(SentencePieceTokenTypes.UNUSED)
            elif sp.IsByte(i):
                toktypes.append(SentencePieceTokenTypes.BYTE)
            else:
                toktypes.append(SentencePieceTokenTypes.NORMAL)

        # chat/tool markers are user-defined pieces in the SentencePiece model; HF treats them as special tokens
        tok_json = json.loads((self.dir_model / "tokenizer.json").read_text(encoding="utf-8"))
        for t in tok_json.get("added_tokens", []):
            i = t["id"]
            if i < vocab_size and toktypes[i] != SentencePieceTokenTypes.UNKNOWN:
                toktypes[i] = SentencePieceTokenTypes.CONTROL if t.get("special") else SentencePieceTokenTypes.USER_DEFINED

        norm = proto.normalizer_spec
        self.gguf_writer.add_tokenizer_model("t5")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)
        self.gguf_writer.add_add_space_prefix(norm.add_dummy_prefix)
        self.gguf_writer.add_remove_extra_whitespaces(norm.remove_extra_whitespaces)
        if norm.precompiled_charsmap:
            self.gguf_writer.add_precompiled_charsmap(norm.precompiled_charsmap)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)
        # the chat template starts with {{ bos_token }}, so llama.cpp must not add a second one
        self.gguf_writer.add_add_bos_token(False)
        self.gguf_writer.add_add_eos_token(False)  # the UGM default would append <EOS>; EKA does not

    def set_gguf_parameters(self):
        hp = self.hparams
        # head_count_kv and feed_forward_length are written below as per-layer arrays:
        # MLA (absorbed) has one shared latent "KV head" on '*' layers; only 'E' layers have an FFN
        saved = {k: hp.pop(k) for k in ("num_key_value_heads", "intermediate_size") if k in hp}
        super().set_gguf_parameters()  # also writes rms eps, expert count/used and the sigmoid gating func
        hp.update(saved)

        n = self.block_count
        self.gguf_writer.add_head_count_kv([1 if c == "*" else 0 for c in self.pattern])
        self.gguf_writer.add_feed_forward_length([hp["moe_intermediate_size"] if c == "E" else 0 for c in self.pattern])
        assert n == len(self.pattern)

        # MLA
        kv_lora_rank = hp["kv_lora_rank"]
        self.gguf_writer.add_q_lora_rank(hp["q_lora_rank"])
        self.gguf_writer.add_kv_lora_rank(kv_lora_rank)
        self.gguf_writer.add_key_length(kv_lora_rank + hp["qk_rope_head_dim"])
        self.gguf_writer.add_value_length(kv_lora_rank)
        self.gguf_writer.add_key_length_mla(hp["qk_nope_head_dim"] + hp["qk_rope_head_dim"])
        self.gguf_writer.add_value_length_mla(hp["v_head_dim"])
        self.gguf_writer.add_rope_dimension_count(hp["qk_rope_head_dim"])
        if (mscale_all_dim := self.rope_parameters.get("mscale_all_dim")) is not None:
            # same convention as deepseek2 ([TAG_DEEPSEEK2_YARN_LOG_MUL_FIX])
            self.gguf_writer.add_rope_scaling_yarn_log_mul(0.1 * mscale_all_dim)

        # latent MoE
        assert hp["scoring_func"] == "sigmoid" and hp["topk_method"] == "noaux_tc" and hp["n_group"] == 1
        self.gguf_writer.add_expert_feed_forward_length(hp["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_count(hp["n_shared_experts"])
        self.gguf_writer.add_expert_shared_feed_forward_length(hp["moe_intermediate_size"] * hp["n_shared_experts"])
        self.gguf_writer.add_expert_weights_norm(hp["norm_topk_prob"])
        self.gguf_writer.add_expert_weights_scale(hp["routed_scaling_factor"])
        self.gguf_writer.add_moe_latent_size(hp["moe_latent_size"])

        # Mamba-2
        self.gguf_writer.add_ssm_conv_kernel(hp.get("mamba_d_conv", 4))
        self.gguf_writer.add_ssm_inner_size(self.d_inner)
        self.gguf_writer.add_ssm_state_size(hp["mamba_state_dim"])
        self.gguf_writer.add_ssm_time_step_rank(hp["mamba_num_heads"])
        self.gguf_writer.add_ssm_group_count(self.n_group)

    _MAMBA_PARTS = {
        "in_proj.weight": ("z", "x", "B", "C", "dt"),
        "conv1d.weight": ("x", "B", "C"),
        "conv1d.bias": ("x", "B", "C"),
    }

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR
        fmt = self.format_tensor_name

        if name.startswith("mtp."):
            return  # the multi-token-prediction head is not converted

        if name == "model.embedding.word_embeddings.weight":
            yield fmt(T.TOKEN_EMBD), data_torch
            return
        if name == "model.decoder.final_norm.weight":
            yield fmt(T.OUTPUT_NORM), data_torch
            return
        if name == "output_layer.weight":
            yield fmt(T.OUTPUT), data_torch
            return

        assert bid is not None and name.startswith(f"model.decoder.layers.{bid}."), name
        sub = name[len(f"model.decoder.layers.{bid}."):]
        kind = self.pattern[bid]

        # every layer has exactly one pre-norm; it maps to attn_norm
        if sub in ("input_layernorm.weight", "pre_mlp_layernorm.weight", "mixer.in_proj.layer_norm_weight"):
            yield fmt(T.ATTN_NORM, bid), data_torch
            return

        if kind == "M":
            yield from self._mamba(data_torch, sub, bid)
            return
        if kind == "*":
            yield from self._mla(data_torch, sub, bid)
            return
        yield from self._moe(data_torch, sub, bid)

    def _mamba(self, data_torch: Tensor, sub: str, bid: int) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR
        fmt = self.format_tensor_name
        sub = sub[len("mixer."):]

        # Megatron/TE keeps in_proj and conv1d split by part; llama.cpp expects them packed
        for packed, parts in self._MAMBA_PARTS.items():
            if sub.startswith(packed + "."):
                part = sub[len(packed) + 1:]
                buf = self._experts.setdefault(1000 + bid, {})
                buf[f"{packed}.{part}"] = data_torch
                if not all(f"{packed}.{p}" in buf for p in parts):
                    return
                data = torch.cat([buf.pop(f"{packed}.{p}") for p in parts], dim=0)
                if packed == "in_proj.weight":
                    yield fmt(T.SSM_IN, bid), data
                elif packed == "conv1d.weight":
                    yield fmt(T.SSM_CONV1D, bid), data.squeeze(1)
                else:
                    yield fmt(T.SSM_CONV1D, bid, suffix=".bias"), data
                return

        if sub == "A_log":
            yield fmt(T.SSM_A, bid, suffix=""), (-torch.exp(data_torch.float())).reshape(-1, 1)
        elif sub == "D":
            yield fmt(T.SSM_D, bid, suffix=""), data_torch.reshape(-1, 1)
        elif sub == "dt_bias":
            yield fmt(T.SSM_DT, bid, suffix=".bias"), data_torch
        elif sub == "norm.weight":
            yield fmt(T.SSM_NORM, bid), data_torch.reshape(self.n_group, self.d_inner // self.n_group)
        elif sub == "out_proj.weight":
            yield fmt(T.SSM_OUT, bid), data_torch
        else:
            raise ValueError(f"unexpected Mamba tensor {sub!r} in layer {bid}")

    def _mla(self, data_torch: Tensor, sub: str, bid: int) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR
        fmt = self.format_tensor_name
        hp = self.hparams
        sub = sub[len("self_attention."):]
        simple = {
            "linear_q_down_proj.weight": T.ATTN_Q_A,
            "q_layernorm.weight": T.ATTN_Q_A_NORM,
            "linear_q_up_proj.weight": T.ATTN_Q_B,
            "linear_kv_down_proj.weight": T.ATTN_KV_A_MQA,
            "kv_layernorm.weight": T.ATTN_KV_A_NORM,
            "linear_proj.weight": T.ATTN_OUT,
        }
        if sub in simple:
            yield fmt(simple[sub], bid), data_torch
            return
        if sub == "linear_kv_up_proj.weight":
            # split into k_b (transposed, for the absorbed query) and v_b, as for deepseek2
            n_head = hp["num_attention_heads"]
            nope, v_dim = hp["qk_nope_head_dim"], hp["v_head_dim"]
            kv_b = data_torch.view(n_head, nope + v_dim, data_torch.shape[-1])
            k_b, v_b = torch.split(kv_b, [nope, v_dim], dim=1)
            yield fmt(T.ATTN_K_B, bid), k_b.transpose(1, 2)
            yield fmt(T.ATTN_V_B, bid), v_b
            return
        raise ValueError(f"unexpected attention tensor {sub!r} in layer {bid}")

    def _moe(self, data_torch: Tensor, sub: str, bid: int) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR
        fmt = self.format_tensor_name
        sub = sub[len("mlp."):]
        simple = {
            "router.weight": (T.FFN_GATE_INP, ".weight"),
            "router.e_score_correction_bias": (T.FFN_EXP_PROBS_B, ".bias"),
            "router.e_score_correction.bias": (T.FFN_EXP_PROBS_B, ".bias"),  # name after the base-class rename
            "fc1_latent_proj.weight": (T.MOE_LATENT_DOWN, ".weight"),
            "fc1_latent_norm.weight": (T.MOE_LATENT_DOWN_NORM, ".weight"),
            "fc2_latent_norm.weight": (T.MOE_LATENT_UP_NORM, ".weight"),
            "fc2_latent_proj.weight": (T.MOE_LATENT_UP, ".weight"),
            "shared_experts.linear_fc1.gate_proj.weight": (T.FFN_GATE_SHEXP, ".weight"),
            "shared_experts.linear_fc1.up_proj.weight": (T.FFN_UP_SHEXP, ".weight"),
            "shared_experts.linear_fc2.weight": (T.FFN_DOWN_SHEXP, ".weight"),
        }
        if sub in simple:
            key, suffix = simple[sub]
            if key == T.FFN_EXP_PROBS_B:
                data_torch = data_torch.float()  # routing bias must stay fp32
            yield fmt(key, bid, suffix=suffix), data_torch
            return

        if not sub.startswith("experts."):
            raise ValueError(f"unexpected MoE tensor {sub!r} in layer {bid}")
        n_expert = self.hparams["n_routed_experts"]
        buf = self._experts.setdefault(bid, {})
        buf[sub] = data_torch
        if len(buf) < 3 * n_expert:
            return
        for part, key in (("linear_fc1.gate_proj", T.FFN_GATE_EXP), ("linear_fc1.up_proj", T.FFN_UP_EXP),
                          ("linear_fc2", T.FFN_DOWN_EXP)):
            stacked = torch.stack([buf.pop(f"experts.{e}.{part}.weight") for e in range(n_expert)], dim=0)
            yield fmt(key, bid), stacked
        assert not buf
        del self._experts[bid]
        logger.debug(f"merged {n_expert} experts of layer {bid}")
