"""Unit tests for nvfp4 support in MiniMaxH3TextEncoderCheckpointModel."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import safetensors.torch
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from invokeai.backend.model_manager.load.model_loaders import minimax_h3
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3TextEncoderCheckpointModel
from invokeai.backend.model_manager.load.model_loaders.minimax_h3_state_dict_utils import (
    minimax_h3_text_encoder_key_conversion,
)
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, NVFP4Payload
from tests.fixtures.quantized_payloads import comfy_quant_marker, nvfp4_signed_tensors

HIDDEN = 128
INTERMEDIATE = 256
VOCAB = 32
HEAD_DIM = 32

PROJECTIONS = {
    "model.layers.0.self_attn.q_proj": (HIDDEN, HIDDEN),
    "model.layers.0.self_attn.k_proj": (HIDDEN, HIDDEN),
    "model.layers.0.self_attn.v_proj": (HIDDEN, HIDDEN),
    "model.layers.0.self_attn.o_proj": (HIDDEN, HIDDEN),
    "model.layers.0.mlp.gate_proj": (INTERMEDIATE, HIDDEN),
    "model.layers.0.mlp.up_proj": (INTERMEDIATE, HIDDEN),
    "model.layers.0.mlp.down_proj": (HIDDEN, INTERMEDIATE),
}


def _tiny_config_dict() -> dict:
    return {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "model_type": "qwen3_vl",
        "text_config": {
            "attention_bias": False,
            "head_dim": HEAD_DIM,
            "hidden_act": "silu",
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "model_type": "qwen3_vl_text",
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-6,
            "rope_scaling": {"rope_type": "default", "mrope_section": [8, 4, 4], "mrope_interleaved": True},
            "vocab_size": VOCAB,
        },
        "tie_word_embeddings": True,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "out_hidden_size": HIDDEN,
        },
    }


def _make_loader() -> MiniMaxH3TextEncoderCheckpointModel:
    loader = object.__new__(MiniMaxH3TextEncoderCheckpointModel)
    loader._logger = MagicMock()
    loader._ram_cache = SimpleNamespace(memory_manager=SimpleNamespace(admit_construction=MagicMock()))
    return loader


def test_text_encoder_key_conversion_renames_all_channels() -> None:
    conversion = minimax_h3_text_encoder_key_conversion()
    dummy_payload = NVFP4Payload(
        weight=torch.zeros(128, 64, dtype=torch.uint8),
        weight_scale=torch.zeros(128, 8, dtype=torch.float8_e4m3fn),
        weight_scale_2=torch.tensor([1.0], dtype=torch.float32),
    )

    sd = conversion.state_dict(
        {
            "model.embed_tokens.weight": torch.zeros(1),
            "model.embed_tokens.comfy_quant": torch.zeros(1, dtype=torch.uint8),
            "visual.blocks.0.attn.qkv.weight": torch.zeros(1),
        }
    )
    assert set(sd) == {
        "model.language_model.embed_tokens.weight",
        "model.language_model.embed_tokens.comfy_quant",
        "model.visual.blocks.0.attn.qkv.weight",
    }

    layers = conversion.layers(
        {
            "model.layers.0.mlp.down_proj": {"format": "nvfp4"},
            "visual.blocks.0.attn.proj": {"format": "int8_tensorwise"},
        }
    )
    assert layers == {
        "model.language_model.layers.0.mlp.down_proj": {"format": "nvfp4"},
        "model.visual.blocks.0.attn.proj": {"format": "int8_tensorwise"},
    }

    assert conversion.payloads is not None
    payloads = conversion.payloads({"model.layers.0.mlp.down_proj": dummy_payload})
    assert list(payloads) == ["model.language_model.layers.0.mlp.down_proj"]


def test_loads_mixed_nvfp4_and_int8_embedding_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    cfg_dict = _tiny_config_dict()
    te_cfg = Qwen3VLConfig.from_dict(cfg_dict)
    ref_sd = Qwen3VLForConditionalGeneration(te_cfg).state_dict()

    # Build Comfy-layout flat checkpoint: model.* for language stack, visual.* for vision tower,
    # omitting final norm and lm_head.
    ckpt_sd: dict[str, torch.Tensor] = {}
    for key, value in ref_sd.items():
        if key == "lm_head.weight" or key == "model.language_model.norm.weight":
            continue
        if key.startswith("model.language_model."):
            ckpt_key = "model." + key.removeprefix("model.language_model.")
        elif key.startswith("model.visual."):
            ckpt_key = key.removeprefix("model.")
        else:
            ckpt_key = key
        ckpt_sd[ckpt_key] = value.to(torch.bfloat16)

    # Quantize embed_tokens as int8_tensorwise with a 0-D scalar scale (matches Heretic repacks).
    embed_codes = torch.randint(-100, 100, (VOCAB, HIDDEN), dtype=torch.int8)
    embed_scale = torch.tensor(0.01, dtype=torch.float32)
    ckpt_sd["model.embed_tokens.weight"] = embed_codes
    ckpt_sd["model.embed_tokens.weight_scale"] = embed_scale
    ckpt_sd["model.embed_tokens.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise"})

    # Quantize all 7 language-layer projections as nvfp4.
    expected_weights: dict[str, torch.Tensor] = {}
    for layer_path, shape in PROJECTIONS.items():
        ckpt_sd.pop(f"{layer_path}.weight")
        positive = torch.randint(0, 2, shape, dtype=torch.bool)
        tensors, expected = nvfp4_signed_tensors(layer_path, positive)
        ckpt_sd.update(tensors)
        ckpt_sd[f"{layer_path}.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
        expected_weights[layer_path.replace("model.", "model.language_model.", 1)] = expected

    ckpt_path = tmp_path / "qwen3vl_32b_minimax_h3_nvfp4.safetensors"
    safetensors.torch.save_file(ckpt_sd, str(ckpt_path), metadata={"minimax_h3_te": "unnormalized_hidden_after_layer_1"})

    monkeypatch.setattr("invokeai.backend.minimax_h3.text_conditioning.MINIMAX_H3_TEXT_ENCODER_LAYER", 1)
    monkeypatch.setattr(minimax_h3.TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(minimax_h3.TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.bfloat16)

    orig_read_text = Path.read_text

    def fake_read_text(self: Path, *args, **kwargs) -> str:
        if self.name == "qwen3vl_32b_h3_text_encoder_config.json":
            return json.dumps(cfg_dict)
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    loader = _make_loader()
    model = loader._load_text_encoder_from_singlefile(SimpleNamespace(path=str(ckpt_path)))

    nvfp4_modules = {name: mod for name, mod in model.named_modules() if isinstance(mod, NVFP4Linear)}
    assert len(nvfp4_modules) == len(PROJECTIONS)
    for mod_path, expected in expected_weights.items():
        mod = nvfp4_modules[mod_path]
        decoded = mod._dequantized_weight(torch.device("cpu"), torch.bfloat16)
        assert torch.equal(decoded, expected.to(torch.bfloat16))

    assert not any(p.is_meta for p in model.parameters())
    assert not any(b.is_meta for b in model.buffers())

    embed = model.model.language_model.embed_tokens.weight
    assert embed.dtype == torch.bfloat16
    assert torch.allclose(embed, (embed_codes.float() * embed_scale).to(torch.bfloat16))
    assert isinstance(model.model.language_model.norm, torch.nn.Identity)
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight


def test_refuses_undeclared_fp8_alongside_nvfp4(tmp_path: Path) -> None:
    positive = torch.ones((HIDDEN, HIDDEN), dtype=torch.bool)
    sd, _ = nvfp4_signed_tensors("model.layers.0.self_attn.q_proj", positive)
    sd["model.layers.0.self_attn.q_proj.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
    sd["model.layers.0.mlp.down_proj.weight"] = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)

    ckpt_path = tmp_path / "mixed_nvfp4_undeclared_fp8.safetensors"
    safetensors.torch.save_file(sd, str(ckpt_path))

    loader = _make_loader()
    with pytest.raises(ValueError, match=r"float8 weight"):
        loader._load_text_encoder_from_singlefile(SimpleNamespace(path=str(ckpt_path)))
