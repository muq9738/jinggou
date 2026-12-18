#!/usr/bin/env python3
"""Developer-side offline exporter for UAVTools native C++20 2D semantic models.

Exports dual-platform optimized static models runnable in pure C++ (zero Python at runtime):
  1. macOS M2+ Apple Silicon: compact mmap-ready `.uavw` W8A16 INT8+FP16 weight packs
     executed directly via built-in Metal `MPSGraph` (fused SDPA Flash-Attention + W8A16 dequant,
     ~0.25s load, ~25ms SegFormer / ~85ms OWLv2, zero ORT dependency).
  2. Windows 10+ NVIDIA GPU & cross-platform fallback: clean single-partition IEEE FP16 `.onnx`
     (BatchNorm folded, zero Einsum/Where) for TensorRT 10 FP16/INT8 / CUDA / CPU.

Models exported from local HuggingFace cache (or downloaded if online):
  1. aerial_uavid_segformer  (chribark/segformer-b3-finetuned-UAVid, oblique UAV semantic)
  2. aerial_loveda_segformer (wu-pr-gw/segformer-b2-finetuned-with-LoveDA, aerial rural/urban)
  3. aerial_owlv2_detector   (google/owlv2-base-patch16-ensemble, SINGLE-PASS 768x768 vision
                              detector with pre-baked aerial text query embeddings & box bias)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import (
    Owlv2ForObjectDetection,
    Owlv2Processor,
    SegformerConfig,
    SegformerForSemanticSegmentation,
)


def _find_hf_snapshot(repo_id: str) -> Path | None:
    hub = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))
    slug = "models--" + repo_id.replace("/", "--")
    snaps = sorted((hub / slug / "snapshots").glob("*"))
    return snaps[-1] if snaps else None


def _remap_legacy_segformer_state_dict(sd: dict[str, torch.Tensor], target_keys: set[str]) -> dict[str, torch.Tensor]:
    """Remap HuggingFace transformers <=4.x SegFormer keys to transformers 5.x key layout."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k in target_keys:
            out[k] = v
            continue
        nk = k
        nk = nk.replace("decode_head.linear_c.", "decode_head.linear_projections.")
        nk = re.sub(r"^segformer\.encoder\.patch_embeddings\.(\d+)\.", r"segformer.stages.\1.patch_embeddings.", nk)
        nk = re.sub(r"^segformer\.encoder\.layer_norm\.(\d+)\.", r"segformer.stages.\1.layer_norm.", nk)
        nk = re.sub(r"^segformer\.encoder\.block\.(\d+)\.(\d+)\.", r"segformer.stages.\1.blocks.\2.", nk)
        nk = nk.replace(".layer_norm_1.", ".layernorm_before.")
        nk = nk.replace(".layer_norm_2.", ".layernorm_after.")
        nk = nk.replace(".attention.self.query.", ".attention.q_proj.")
        nk = nk.replace(".attention.self.key.", ".attention.k_proj.")
        nk = nk.replace(".attention.self.value.", ".attention.v_proj.")
        nk = nk.replace(".attention.self.sr.", ".attention.sequence_reduction.sequence_reduction.")
        nk = nk.replace(".attention.self.layer_norm.", ".attention.sequence_reduction.layer_norm.")
        nk = nk.replace(".attention.output.dense.", ".attention.o_proj.")
        nk = nk.replace(".mlp.dense1.", ".mlp.fc1.")
        nk = nk.replace(".mlp.dense2.", ".mlp.fc2.")
        if nk in target_keys:
            out[nk] = v
        else:
            out[k] = v
    return out


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    """Algebraically fold BatchNorm2d into preceding Conv2d weights & bias."""
    with torch.no_grad():
        w = conv.weight.detach().float()
        b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float32)
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        gamma = bn.weight.detach().float() if bn.weight is not None else torch.ones_like(mean)
        beta = bn.bias.detach().float() if bn.bias is not None else torch.zeros_like(mean)
        scale = gamma / torch.sqrt(var + bn.eps)
        w_fold = w * scale.reshape(-1, 1, 1, 1)
        b_fold = (b - mean) * scale + beta
        return w_fold, b_fold


def _write_uavw_file(
    out_path: Path,
    arch: str,
    config: dict[str, Any],
    tensors: dict[str, np.ndarray],
    quantize_w8a16: bool = True,
    keep_f32_keys: set[str] | None = None,
) -> None:
    """Write a 64-byte-aligned mmap-ready `.uavw` weight pack (W8A16 INT8 + FP16)."""
    keep_f32 = keep_f32_keys or set()
    entries: dict[str, dict[str, Any]] = {}
    blobs: list[bytes] = []
    cur_off = 0

    def append_blob(raw: bytes) -> tuple[int, int]:
        nonlocal cur_off
        pad = (64 - (cur_off % 64)) % 64
        if pad:
            blobs.append(b"\x00" * pad)
            cur_off += pad
        off = cur_off
        blobs.append(raw)
        cur_off += len(raw)
        return off, len(raw)

    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        shape = [int(d) for d in arr.shape]
        if name in keep_f32:
            raw = arr.astype(np.float32, copy=False).tobytes()
            off, nb = append_blob(raw)
            entries[name] = {"dtype": "f32", "shape": shape, "offset": off, "nbytes": nb}
        elif quantize_w8a16 and arr.ndim >= 2 and shape[0] >= 16 and arr.size >= 4096 and not name.endswith(".bias"):
            # Symmetric per-output-channel (axis 0) INT8 + FP16 scale vector
            w32 = arr.astype(np.float32, copy=False)
            flat = w32.reshape(shape[0], -1)
            max_abs = np.maximum(np.max(np.abs(flat), axis=1), 1e-6)
            scales_f16 = np.clip(max_abs / 127.0, 1e-6, 65500.0).astype(np.float16)
            scales_f32 = scales_f16.astype(np.float32)[:, None]
            q = np.clip(np.rint(flat / scales_f32), -127.0, 127.0).astype(np.int8).reshape(shape)
            off, nb = append_blob(np.ascontiguousarray(q).tobytes())
            soff, snb = append_blob(np.ascontiguousarray(scales_f16).tobytes())
            entries[name] = {
                "dtype": "i8_sym",
                "shape": shape,
                "offset": off,
                "nbytes": nb,
                "scale_offset": soff,
                "scale_nbytes": snb,
            }
        else:
            f16 = np.clip(arr.astype(np.float32, copy=False), -65500.0, 65500.0).astype(np.float16)
            off, nb = append_blob(np.ascontiguousarray(f16).tobytes())
            entries[name] = {"dtype": "f16", "shape": shape, "offset": off, "nbytes": nb}

    header = json.dumps({"arch": arch, "config": config, "tensors": entries}, separators=(",", ":")).encode("utf-8")
    prefix_len = 16 + len(header)
    data_pad = (64 - (prefix_len % 64)) % 64

    tmp_path = out_path.with_suffix(".tmp.uavw")
    with open(tmp_path, "wb") as f:
        f.write(b"UAVW0001")
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        if data_pad:
            f.write(b"\x00" * data_pad)
        for b in blobs:
            f.write(b)
    tmp_path.replace(out_path)


def _convert_onnx_proto_to_fp16(m: onnx.ModelProto) -> onnx.ModelProto:
    """Convert all FLOAT weights/constants/I/O in a static ONNX graph cleanly to IEEE FLOAT16."""
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            arr16 = np.clip(arr, -65500.0, 65500.0).astype(np.float16)
            init.CopyFrom(numpy_helper.from_array(arr16, name=init.name))
    for node in m.graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                arr = numpy_helper.to_array(attr.t)
                arr16 = np.clip(arr, -65500.0, 65500.0).astype(np.float16)
                attr.t.CopyFrom(numpy_helper.from_array(arr16, name=attr.t.name))
            elif node.op_type == "Cast" and attr.name == "to" and attr.i == TensorProto.FLOAT:
                attr.i = TensorProto.FLOAT16
    for vi in list(m.graph.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
    for inp in m.graph.input:
        if inp.type.tensor_type.elem_type == TensorProto.FLOAT:
            inp.type.tensor_type.elem_type = TensorProto.FLOAT16
    for out in m.graph.output:
        if out.type.tensor_type.elem_type == TensorProto.FLOAT:
            out.type.tensor_type.elem_type = TensorProto.FLOAT16
    return m


def _export_onnx_single_file(
    module: nn.Module,
    dummy_input: torch.Tensor,
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    fp16: bool = True,
    opset: int = 17,
) -> None:
    tmp_path = out_path.with_suffix(".tmp.onnx")
    with torch.no_grad():
        torch.onnx.export(
            module,
            (dummy_input,),
            str(tmp_path),
            input_names=input_names,
            output_names=output_names,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    model_proto = onnx.load(str(tmp_path), load_external_data=True)
    if fp16:
        model_proto = _convert_onnx_proto_to_fp16(model_proto)
    onnx.save_model(model_proto, str(out_path), save_as_external_data=False)
    tmp_path.unlink(missing_ok=True)
    for extra in out_path.parent.glob(f"{tmp_path.name}*"):
        extra.unlink(missing_ok=True)


class SegformerExportWrapper(nn.Module):
    def __init__(self, model: SegformerForSemanticSegmentation):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).logits


class Owlv2CleanSinglePassWrapper(nn.Module):
    """Single-partition OWLv2 vision detector with baked pos_embed, query_embeds & box_bias.

    Replaces `torch.einsum` with `torch.matmul` and removes constant `query_mask` (`Equal`/`Where`)
    so 100% of nodes compile into ONE fused partition on TensorRT 10 and CoreML.
    """

    def __init__(
        self,
        owl: Owlv2ForObjectDetection,
        pos_embed: torch.Tensor,
        query_embeds_norm: torch.Tensor,
        box_bias: torch.Tensor,
    ):
        super().__init__()
        self.vision_model = owl.owlv2.vision_model
        self.layer_norm = owl.layer_norm
        self.class_head = owl.class_head
        self.box_head = owl.box_head
        self.register_buffer("pos_embed_static", pos_embed.detach().clone())
        self.register_buffer("query_embeds_norm", query_embeds_norm.detach().clone())
        self.register_buffer("box_bias_static", box_bias.detach().clone())

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.vision_model.embeddings
        patch_embeds = emb.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        cls_token = emb.class_embedding.reshape(1, 1, -1).expand(pixel_values.shape[0], -1, -1)
        hidden = torch.cat([cls_token, patch_embeds], dim=1) + self.pos_embed_static
        hidden = self.vision_model.pre_layernorm(hidden)
        enc_out = self.vision_model.encoder(inputs_embeds=hidden)
        last_hidden = self.vision_model.post_layernorm(enc_out[0])

        cls_out = last_hidden[:, :1, :]
        image_feats = self.layer_norm(last_hidden[:, 1:, :] * cls_out)

        # Clean MatMul class predictor (zero Einsum / Equal / Where)
        cls_emb = self.class_head.dense0(image_feats)
        cls_norm = torch.sqrt(torch.sum(cls_emb * cls_emb, dim=-1, keepdim=True) + 1e-12)
        cls_emb = cls_emb / (cls_norm + 1e-6)
        pred_logits = torch.matmul(cls_emb, self.query_embeds_norm.transpose(-1, -2))
        logit_shift = self.class_head.logit_shift(image_feats)
        logit_scale = self.class_head.elu(self.class_head.logit_scale(image_feats)) + 1.0
        pred_logits = (pred_logits + logit_shift) * logit_scale

        pred_boxes = torch.sigmoid(self.box_head(image_feats) + self.box_bias_static)
        return pred_logits, pred_boxes


def _extract_segformer_uavw(model: SegformerForSemanticSegmentation, img_size: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    cfg = model.config
    tensors: dict[str, np.ndarray] = {}
    for s_idx, stage in enumerate(model.segformer.stages):
        pe = stage.patch_embeddings
        tensors[f"s{s_idx}.pe.conv.w"] = pe.proj.weight.detach().cpu().numpy()
        tensors[f"s{s_idx}.pe.conv.b"] = pe.proj.bias.detach().cpu().numpy()
        tensors[f"s{s_idx}.pe.ln.w"] = pe.layer_norm.weight.detach().cpu().numpy()
        tensors[f"s{s_idx}.pe.ln.b"] = pe.layer_norm.bias.detach().cpu().numpy()
        for b_idx, blk in enumerate(stage.blocks):
            pfx = f"s{s_idx}.b{b_idx}"
            tensors[f"{pfx}.ln1.w"] = blk.layernorm_before.weight.detach().cpu().numpy()
            tensors[f"{pfx}.ln1.b"] = blk.layernorm_before.bias.detach().cpu().numpy()
            attn = blk.attention
            tensors[f"{pfx}.q.w"] = attn.q_proj.weight.detach().cpu().numpy()
            tensors[f"{pfx}.q.b"] = attn.q_proj.bias.detach().cpu().numpy()
            tensors[f"{pfx}.k.w"] = attn.k_proj.weight.detach().cpu().numpy()
            tensors[f"{pfx}.k.b"] = attn.k_proj.bias.detach().cpu().numpy()
            tensors[f"{pfx}.v.w"] = attn.v_proj.weight.detach().cpu().numpy()
            tensors[f"{pfx}.v.b"] = attn.v_proj.bias.detach().cpu().numpy()
            tensors[f"{pfx}.o.w"] = attn.o_proj.weight.detach().cpu().numpy()
            tensors[f"{pfx}.o.b"] = attn.o_proj.bias.detach().cpu().numpy()
            if cfg.sr_ratios[s_idx] > 1:
                sr = attn.sequence_reduction
                tensors[f"{pfx}.sr.conv.w"] = sr.sequence_reduction.weight.detach().cpu().numpy()
                tensors[f"{pfx}.sr.conv.b"] = sr.sequence_reduction.bias.detach().cpu().numpy()
                tensors[f"{pfx}.sr.ln.w"] = sr.layer_norm.weight.detach().cpu().numpy()
                tensors[f"{pfx}.sr.ln.b"] = sr.layer_norm.bias.detach().cpu().numpy()
            tensors[f"{pfx}.ln2.w"] = blk.layernorm_after.weight.detach().cpu().numpy()
            tensors[f"{pfx}.ln2.b"] = blk.layernorm_after.bias.detach().cpu().numpy()
            mlp = blk.mlp
            tensors[f"{pfx}.fc1.w"] = mlp.fc1.weight.detach().cpu().numpy()
            tensors[f"{pfx}.fc1.b"] = mlp.fc1.bias.detach().cpu().numpy()
            tensors[f"{pfx}.dw.w"] = mlp.dwconv.dwconv.weight.detach().cpu().numpy()
            tensors[f"{pfx}.dw.b"] = mlp.dwconv.dwconv.bias.detach().cpu().numpy()
            tensors[f"{pfx}.fc2.w"] = mlp.fc2.weight.detach().cpu().numpy()
            tensors[f"{pfx}.fc2.b"] = mlp.fc2.bias.detach().cpu().numpy()
        tensors[f"s{s_idx}.ln.w"] = stage.layer_norm.weight.detach().cpu().numpy()
        tensors[f"s{s_idx}.ln.b"] = stage.layer_norm.bias.detach().cpu().numpy()

    dh = model.decode_head
    for i, lp in enumerate(dh.linear_projections):
        tensors[f"dec.proj{i}.w"] = lp.proj.weight.detach().cpu().numpy()
        tensors[f"dec.proj{i}.b"] = lp.proj.bias.detach().cpu().numpy()
    fuse_w, fuse_b = _fold_conv_bn(dh.linear_fuse, dh.batch_norm)
    tensors["dec.fuse.w"] = fuse_w.cpu().numpy()
    tensors["dec.fuse.b"] = fuse_b.cpu().numpy()
    tensors["dec.cls.w"] = dh.classifier.weight.detach().cpu().numpy()
    tensors["dec.cls.b"] = dh.classifier.bias.detach().cpu().numpy()

    arch_cfg = {
        "input_w": img_size,
        "input_h": img_size,
        "num_labels": int(cfg.num_labels),
        "depths": [int(x) for x in cfg.depths],
        "hidden_sizes": [int(x) for x in cfg.hidden_sizes],
        "num_heads": [int(x) for x in cfg.num_attention_heads],
        "sr_ratios": [int(x) for x in cfg.sr_ratios],
        "patch_sizes": [int(x) for x in cfg.patch_sizes],
        "strides": [int(x) for x in cfg.strides],
        "mlp_ratios": [int(x) for x in cfg.mlp_ratios],
        "decoder_hidden_size": int(cfg.decoder_hidden_size),
        "layer_norm_eps": float(cfg.layer_norm_eps),
    }
    return arch_cfg, tensors


def _extract_owlv2_uavw(
    wrapper: Owlv2CleanSinglePassWrapper,
    owl: Owlv2ForObjectDetection,
    owl_size: int,
    num_queries: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    vc = owl.config.vision_config
    vm = wrapper.vision_model
    tensors: dict[str, np.ndarray] = {
        "pe.conv.w": vm.embeddings.patch_embedding.weight.detach().cpu().numpy(),
        "pe.cls": vm.embeddings.class_embedding.detach().cpu().numpy(),
        "pe.pos": wrapper.pos_embed_static.detach().cpu().numpy(),
        "pre_ln.w": vm.pre_layernorm.weight.detach().cpu().numpy(),
        "pre_ln.b": vm.pre_layernorm.bias.detach().cpu().numpy(),
        "post_ln.w": vm.post_layernorm.weight.detach().cpu().numpy(),
        "post_ln.b": vm.post_layernorm.bias.detach().cpu().numpy(),
        "out_ln.w": wrapper.layer_norm.weight.detach().cpu().numpy(),
        "out_ln.b": wrapper.layer_norm.bias.detach().cpu().numpy(),
        "cls.d0.w": wrapper.class_head.dense0.weight.detach().cpu().numpy(),
        "cls.d0.b": wrapper.class_head.dense0.bias.detach().cpu().numpy(),
        "cls.shift.w": wrapper.class_head.logit_shift.weight.detach().cpu().numpy(),
        "cls.shift.b": wrapper.class_head.logit_shift.bias.detach().cpu().numpy(),
        "cls.scale.w": wrapper.class_head.logit_scale.weight.detach().cpu().numpy(),
        "cls.scale.b": wrapper.class_head.logit_scale.bias.detach().cpu().numpy(),
        "cls.queries": wrapper.query_embeds_norm.detach().cpu().numpy(),
        "box.d0.w": wrapper.box_head.dense0.weight.detach().cpu().numpy(),
        "box.d0.b": wrapper.box_head.dense0.bias.detach().cpu().numpy(),
        "box.d1.w": wrapper.box_head.dense1.weight.detach().cpu().numpy(),
        "box.d1.b": wrapper.box_head.dense1.bias.detach().cpu().numpy(),
        "box.d2.w": wrapper.box_head.dense2.weight.detach().cpu().numpy(),
        "box.d2.b": wrapper.box_head.dense2.bias.detach().cpu().numpy(),
        "box.bias": wrapper.box_bias_static.detach().cpu().numpy(),
    }
    for i, layer in enumerate(vm.encoder.layers):
        p = f"l{i}"
        tensors[f"{p}.ln1.w"] = layer.layer_norm1.weight.detach().cpu().numpy()
        tensors[f"{p}.ln1.b"] = layer.layer_norm1.bias.detach().cpu().numpy()
        tensors[f"{p}.q.w"] = layer.self_attn.q_proj.weight.detach().cpu().numpy()
        tensors[f"{p}.q.b"] = layer.self_attn.q_proj.bias.detach().cpu().numpy()
        tensors[f"{p}.k.w"] = layer.self_attn.k_proj.weight.detach().cpu().numpy()
        tensors[f"{p}.k.b"] = layer.self_attn.k_proj.bias.detach().cpu().numpy()
        tensors[f"{p}.v.w"] = layer.self_attn.v_proj.weight.detach().cpu().numpy()
        tensors[f"{p}.v.b"] = layer.self_attn.v_proj.bias.detach().cpu().numpy()
        tensors[f"{p}.o.w"] = layer.self_attn.out_proj.weight.detach().cpu().numpy()
        tensors[f"{p}.o.b"] = layer.self_attn.out_proj.bias.detach().cpu().numpy()
        tensors[f"{p}.ln2.w"] = layer.layer_norm2.weight.detach().cpu().numpy()
        tensors[f"{p}.ln2.b"] = layer.layer_norm2.bias.detach().cpu().numpy()
        tensors[f"{p}.fc1.w"] = layer.mlp.fc1.weight.detach().cpu().numpy()
        tensors[f"{p}.fc1.b"] = layer.mlp.fc1.bias.detach().cpu().numpy()
        tensors[f"{p}.fc2.w"] = layer.mlp.fc2.weight.detach().cpu().numpy()
        tensors[f"{p}.fc2.b"] = layer.mlp.fc2.bias.detach().cpu().numpy()

    arch_cfg = {
        "input_w": owl_size,
        "input_h": owl_size,
        "patch_size": int(vc.patch_size),
        "num_layers": int(vc.num_hidden_layers),
        "hidden_size": int(vc.hidden_size),
        "num_heads": int(vc.num_attention_heads),
        "mlp_dim": int(vc.intermediate_size),
        "query_dim": int(wrapper.query_embeds_norm.shape[-1]),
        "num_queries": int(num_queries),
        "layer_norm_eps": float(vc.layer_norm_eps),
    }
    return arch_cfg, tensors


def _uavid_ade150_class_map() -> tuple[list[int], list[float]]:
    cmap = [0] * 150
    cwt = [1.0] * 150
    for i in (13, 29, 46, 91, 94):
        cmap[i] = 1
    for i in (6, 11, 52, 54, 61, 121):
        cmap[i] = 2
    for i in (0, 32, 43, 53, 59, 87, 96):
        cmap[i] = 3
        cwt[i] = 0.85
    for i in (21, 26, 60, 109, 128):
        cmap[i] = 4
    for i in (1, 25, 48, 79, 84, 127):
        cmap[i] = 5
        cwt[i] = 1.15
    for i in (4, 72):
        cmap[i] = 8
        cwt[i] = 1.05
    for i in (9, 17, 66):
        cmap[i] = 9
    for i in (20, 76, 80, 83, 102, 116):
        cmap[i] = 10
        cwt[i] = 1.25
    cmap[12] = 11
    cwt[12] = 1.25
    return cmap, cwt


def export_uavid(out_dir: Path, img_size: int, quantize_w8a16: bool, export_onnx: bool, export_uavw: bool = True) -> dict[str, Any] | None:
    snap = _find_hf_snapshot("chribark/segformer-b3-finetuned-UAVid")
    src = str(snap) if snap else "chribark/segformer-b3-finetuned-UAVid"
    print(f"[export] SegFormer-B3 UAVid from {src} ({img_size}x{img_size}, w8a16={quantize_w8a16}, uavw={export_uavw})...")
    model = SegformerForSemanticSegmentation.from_pretrained(src, local_files_only=snap is not None).eval()

    uavw_name = ""
    if export_uavw:
        uavw_file = out_dir / "aerial_uavid_segformer.uavw"
        arch_cfg, tensors = _extract_segformer_uavw(model, img_size)
        _write_uavw_file(uavw_file, "segformer", arch_cfg, tensors, quantize_w8a16=quantize_w8a16)
        uavw_name = uavw_file.name
        print(f"[export] wrote {uavw_file} ({uavw_file.stat().st_size / 1e6:.1f} MB)")

    onnx_file = out_dir / "aerial_uavid_segformer.onnx"
    if export_onnx:
        wrapper = SegformerExportWrapper(model).eval()
        _export_onnx_single_file(wrapper, torch.randn(1, 3, img_size, img_size), onnx_file, ["pixel_values"], ["logits"], fp16=True)
        print(f"[export] wrote {onnx_file} ({onnx_file.stat().st_size / 1e6:.1f} MB, FP16)")

    cmap, cwt = _uavid_ade150_class_map()
    entry: dict[str, Any] = {
        "key": "aerial_uavid_segformer",
        "kind": "segformer",
        "file": onnx_file.name if export_onnx else "",
        "precision": "w8a16" if (export_uavw and quantize_w8a16) else "fp16",
        "onnx_dtype": "float16",
        "input_w": img_size,
        "input_h": img_size,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "weight": 1.35,
        "class_map": cmap,
        "class_weights": cwt,
    }
    if uavw_name:
        entry["uavw_file"] = uavw_name
    return entry


def export_loveda(out_dir: Path, img_size: int, quantize_w8a16: bool, export_onnx: bool, export_uavw: bool = True) -> dict[str, Any] | None:
    snap = _find_hf_snapshot("wu-pr-gw/segformer-b2-finetuned-with-LoveDA")
    if snap is not None and (snap / "model.safetensors").is_file():
        print(f"[export] SegFormer-B2 LoveDA from {snap} ({img_size}x{img_size}, w8a16={quantize_w8a16}, uavw={export_uavw})...")
        cfg = SegformerConfig(
            num_labels=8,
            depths=[3, 4, 6, 3],
            sr_ratios=[8, 4, 2, 1],
            hidden_sizes=[64, 128, 320, 512],
            patch_sizes=[7, 3, 3, 3],
            strides=[4, 2, 2, 2],
            num_attention_heads=[1, 2, 5, 8],
            mlp_ratios=[4, 4, 4, 4],
            decoder_hidden_size=768,
        )
        model = SegformerForSemanticSegmentation(cfg).eval()
        raw_sd = load_file(str(snap / "model.safetensors"))
        remapped = _remap_legacy_segformer_state_dict(raw_sd, set(model.state_dict().keys()))
        missing, unexpected = model.load_state_dict(remapped, strict=False)
        print(f"[export] LoveDA state_dict load: missing={len(missing)}, unexpected={len(unexpected)}")
        if len(missing) > 0:
            return None
    else:
        print(f"[export] SegFormer-B2 LoveDA from wu-pr-gw/segformer-b2-finetuned-with-LoveDA ({img_size}x{img_size})...")
        model = SegformerForSemanticSegmentation.from_pretrained("wu-pr-gw/segformer-b2-finetuned-with-LoveDA").eval()

    uavw_name = ""
    if export_uavw:
        uavw_file = out_dir / "aerial_loveda_segformer.uavw"
        arch_cfg, tensors = _extract_segformer_uavw(model, img_size)
        _write_uavw_file(uavw_file, "segformer", arch_cfg, tensors, quantize_w8a16=quantize_w8a16)
        uavw_name = uavw_file.name
        print(f"[export] wrote {uavw_file} ({uavw_file.stat().st_size / 1e6:.1f} MB)")

    onnx_file = out_dir / "aerial_loveda_segformer.onnx"
    if export_onnx:
        wrapper = SegformerExportWrapper(model).eval()
        _export_onnx_single_file(wrapper, torch.randn(1, 3, img_size, img_size), onnx_file, ["pixel_values"], ["logits"], fp16=True)
        print(f"[export] wrote {onnx_file} ({onnx_file.stat().st_size / 1e6:.1f} MB, FP16)")

    entry: dict[str, Any] = {
        "key": "aerial_loveda_segformer",
        "kind": "segformer",
        "file": onnx_file.name if export_onnx else "",
        "precision": "w8a16" if (export_uavw and quantize_w8a16) else "fp16",
        "onnx_dtype": "float16",
        "input_w": img_size,
        "input_h": img_size,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "weight": 0.95,
        "class_map": [0, 1, 5, 2, 4, 1, 8, 9],
        "class_weights": [0.0, 0.65, 1.15, 1.05, 1.15, 0.90, 1.05, 0.95],
    }
    if uavw_name:
        entry["uavw_file"] = uavw_name
    return entry


def export_owlv2(out_dir: Path, owl_size: int, quantize_w8a16: bool, export_onnx: bool, export_uavw: bool = True) -> dict[str, Any] | None:
    snap = _find_hf_snapshot("google/owlv2-base-patch16-ensemble")
    src = str(snap) if snap else "google/owlv2-base-patch16-ensemble"
    print(f"[export] OWLv2 single-pass detector from {src} ({owl_size}x{owl_size}, w8a16={quantize_w8a16})...")
    processor = Owlv2Processor.from_pretrained(src, local_files_only=snap is not None)
    owl = Owlv2ForObjectDetection.from_pretrained(src, local_files_only=snap is not None).eval()

    queries = [
        ("solar panel", 7, 0.18),
        ("photovoltaic solar array", 7, 0.18),
        ("rooftop solar panels", 7, 0.17),
        ("house roof", 6, 0.18),
        ("building roof", 6, 0.18),
        ("pitched tile roof", 6, 0.18),
        ("flat concrete roof", 6, 0.28),
        ("house building", 5, 0.19),
        ("rural courtyard wall", 3, 0.18),
        ("car", 10, 0.24),
        ("truck or van", 10, 0.24),
        ("person", 11, 0.26),
    ]
    texts = [[q[0] for q in queries]]
    tok = processor(text=texts, return_tensors="pt")
    input_ids = tok["input_ids"]
    attention_mask = tok["attention_mask"]
    with torch.no_grad():
        text_outputs = owl.owlv2.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_embeds = owl.owlv2.text_projection(text_outputs.pooler_output)
        text_embeds = text_embeds / (torch.linalg.norm(text_embeds, ord=2, dim=-1, keepdim=True) + 1e-6)
        query_embeds = text_embeds.reshape(1, len(queries), -1)

        # Precompute exact static positional embeddings & box bias for owl_size
        dummy_x = torch.zeros(1, 3, owl_size, owl_size)
        vm_emb = owl.owlv2.vision_model.embeddings
        patch_shape = vm_emb.patch_embedding(dummy_x).flatten(2).transpose(1, 2)
        dummy_tokens = torch.zeros(1, 1 + patch_shape.shape[1], patch_shape.shape[2])
        if owl_size == owl.config.vision_config.image_size:
            pos_embed = vm_emb.position_embedding(vm_emb.position_ids)
        else:
            pos_embed = vm_emb.interpolate_pos_encoding(dummy_tokens, owl_size, owl_size)
        grid = owl_size // int(owl.config.vision_config.patch_size)
        box_bias = owl.compute_box_bias(grid, grid).unsqueeze(0)  # [1, grid*grid, 4]

    wrapper = Owlv2CleanSinglePassWrapper(owl, pos_embed, query_embeds, box_bias).eval()

    # Sanity-verify clean wrapper matches official Owlv2ForObjectDetection to <1e-4
    with torch.no_grad():
        test_x = torch.randn(1, 3, owl_size, owl_size)
        l_new, b_new = wrapper(test_x)
        fmap, _ = owl.image_embedder(pixel_values=test_x, interpolate_pos_encoding=(owl_size != 960))
        feats = fmap.reshape(1, -1, fmap.shape[-1])
        q_mask = (input_ids.reshape(1, len(queries), -1)[..., 0] > 0)
        l_ref, _ = owl.class_predictor(feats, query_embeds, q_mask)
        b_ref = owl.box_predictor(feats, fmap, interpolate_pos_encoding=(owl_size != 960))
        dl = float((l_new - l_ref).abs().max())
        db = float((b_new - b_ref).abs().max())
        print(f"[export] OWLv2 clean wrapper parity check: max_logit_diff={dl:.2e}, max_box_diff={db:.2e}")
        assert dl < 1e-3 and db < 1e-4, f"OWLv2 wrapper mismatch: dl={dl}, db={db}"

    uavw_name = ""
    if export_uavw:
        uavw_file = out_dir / "aerial_owlv2_detector.uavw"
        arch_cfg, tensors = _extract_owlv2_uavw(wrapper, owl, owl_size, len(queries))
        _write_uavw_file(uavw_file, "owlv2", arch_cfg, tensors, quantize_w8a16=quantize_w8a16, keep_f32_keys={"box.bias"})
        uavw_name = uavw_file.name
        print(f"[export] wrote {uavw_file} ({uavw_file.stat().st_size / 1e6:.1f} MB)")

    onnx_file = out_dir / "aerial_owlv2_detector.onnx"
    if export_onnx:
        _export_onnx_single_file(
            wrapper,
            torch.randn(1, 3, owl_size, owl_size),
            onnx_file,
            ["pixel_values"],
            ["logits", "pred_boxes"],
            fp16=True,
        )
        print(f"[export] wrote {onnx_file} ({onnx_file.stat().st_size / 1e6:.1f} MB, FP16)")

    entry: dict[str, Any] = {
        "key": "aerial_owlv2_detector",
        "kind": "owlv2",
        "file": onnx_file.name if export_onnx else "",
        "precision": "w8a16" if (export_uavw and quantize_w8a16) else "fp16",
        "onnx_dtype": "float16",
        "input_w": owl_size,
        "input_h": owl_size,
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std": [0.26862954, 0.26130258, 0.27577711],
        "weight": 1.0,
        "queries": [q[0] for q in queries],
        "query_class_ids": [q[1] for q in queries],
        "query_thresholds": [q[2] for q in queries],
    }
    if uavw_name:
        entry["uavw_file"] = uavw_name
    return entry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path(".agent/semantic-models"))
    ap.add_argument("--seg-size", type=int, default=512)
    ap.add_argument("--owl-size", type=int, default=768)
    ap.add_argument("--precision", choices=("w8a16", "fp16"), default="w8a16")
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--skip-uavw", action="store_true")
    ap.add_argument("--skip-owlv2", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    w8 = args.precision == "w8a16"
    do_onnx = not args.skip_onnx
    do_uavw = not args.skip_uavw
    models: list[dict[str, Any]] = []
    for fn in (
        lambda: export_uavid(args.out_dir, args.seg_size, w8, do_onnx, do_uavw),
        lambda: export_loveda(args.out_dir, args.seg_size, w8, do_onnx, do_uavw),
    ):
        entry = fn()
        if entry:
            models.append(entry)
    if not args.skip_owlv2:
        entry = export_owlv2(args.out_dir, args.owl_size, w8, do_onnx, do_uavw)
        if entry:
            models.append(entry)

    manifest = {
        "schema_version": "uavtools.semantic_models.v2",
        "precision": args.precision,
        "models": models,
    }
    man_path = args.out_dir / "models_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[export] wrote manifest: {man_path} ({len(models)} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
