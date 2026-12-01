# SPDX-License-Identifier: Apache-2.0
# Based on the virtual-group design from christopherowen/spark-ds41f.
"""Load the official 1017 attention weights into a six-way TP layout."""

import torch

REAL_GROUPS = 8
VIRTUAL_GROUPS = 4
HEADS_PER_GROUP = 8
TP_SIZE = 6


def pad_checkpoint_tensor(weight, axis, width, fill):
    """Append virtual groups in checkpoint layout, before quantized TP loading."""
    real_width = REAL_GROUPS * width
    if weight.shape[axis] != real_width:
        raise ValueError(
            f"Expected {real_width} real attention entries on axis {axis}, "
            f"got {tuple(weight.shape)}"
        )
    shape = list(weight.shape)
    shape[axis] += VIRTUAL_GROUPS * width
    padded = weight.new_empty(shape)
    padded.narrow(axis, 0, real_width).copy_(weight)
    tail = padded.narrow(axis, real_width, VIRTUAL_GROUPS * width)
    if fill is None:
        tail.copy_(weight.narrow(axis, weight.shape[axis] - tail.shape[axis], tail.shape[axis]))
    elif weight.dtype == torch.float8_e8m0fnu:
        # UE8M0 code 127 is a scale of 1. Zero weights use a finite scale.
        tail.view(torch.uint8).fill_(127)
    elif weight.dtype == torch.float8_e4m3fn:
        tail.view(torch.uint8).zero_()
    else:
        tail.fill_(fill)
    return padded


def wrap_loader(parameter, axis, width, fill, has_virtual_groups):
    original = parameter.weight_loader

    def load(param, checkpoint, *args, **kwargs):
        if checkpoint.shape[axis] != REAL_GROUPS * width:
            raise ValueError(f"Unexpected 1017 virtual-head source shape: {checkpoint.shape}")
        if has_virtual_groups:
            checkpoint = pad_checkpoint_tensor(checkpoint, axis, width, fill)
        return original(param, checkpoint, *args, **kwargs)

    if hasattr(parameter, "_weight_loader"):
        parameter._weight_loader = load
    else:
        parameter.weight_loader = load


def pad_engram_projection(projection, logical_width, padded_width):
    # Preserve 32-row quantization blocks in the checkpoint and per TP shard.
    # The gather is sliced back to the real width before the Engram gate.
    for parameter, block in ((projection.weight, 1), (projection.weight_scale, 32)):
        original = parameter.weight_loader

        def load(param, checkpoint, *args, original=original, block=block, **kwargs):
            if checkpoint.shape[0] != logical_width // block:
                raise ValueError(f"Unexpected Engram checkpoint shape: {checkpoint.shape}")
            padded = checkpoint.new_empty((padded_width // block, *checkpoint.shape[1:]))
            padded[:checkpoint.shape[0]].copy_(checkpoint)
            padded[checkpoint.shape[0]:].view(torch.uint8).fill_(0 if block == 1 else 127)
            return original(param, padded, *args, **kwargs)

        parameter._weight_loader = load


def install_virtual_heads(attention, config, tp_size):
    if not getattr(config, "site_tp6_virtual_heads", False):
        return
    if (
        tp_size != TP_SIZE
        or attention.n_groups != REAL_GROUPS + VIRTUAL_GROUPS
        or attention.n_heads != attention.n_groups * HEADS_PER_GROUP
        or attention.head_dim != 512
        or attention.o_lora_rank != 1024
    ):
        raise ValueError("TP6 virtual heads require the official 1017 geometry")

    # Ranks 0–3 use exactly the same original two-group checkpoint slices.
    # Duplicate finite input projections on ranks 4–5, then zero their output.
    virtual_rank = attention.wq_b.tp_rank >= REAL_GROUPS // attention.n_local_groups
    wrap_loader(attention.attn_sink, 0, HEADS_PER_GROUP, None, True)
    for linear, axis, width, fill in (
        (attention.wq_b, 0, HEADS_PER_GROUP * attention.head_dim, None),
        (attention.wo_a, 0, attention.o_lora_rank, None),
        (attention.wo_b, 1, attention.o_lora_rank, 0),
    ):
        wrap_loader(linear.weight, axis, width, fill, virtual_rank)
        wrap_loader(linear.weight_scale, axis, width // 32, fill, virtual_rank)
