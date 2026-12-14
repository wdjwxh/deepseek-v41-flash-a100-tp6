"""Check native TP8 slices and the TP6 virtual layout against the pinned loader."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.model_executor.model_loader import weight_utils
from vllm.models.deepseek_v41.site_virtual_heads import (
    install_virtual_heads,
    pad_checkpoint_tensor,
    pad_engram_projection,
)


def main():
    sink = torch.arange(64, dtype=torch.float32)
    # The official TP8 configuration must bypass all virtual loader hooks.
    install_virtual_heads(SimpleNamespace(), SimpleNamespace(), 8)
    for rank in range(8):
        local = torch.empty(64)
        with (
            patch.object(weight_utils, "get_tensor_model_parallel_world_size", return_value=8),
            patch.object(weight_utils, "get_tensor_model_parallel_rank", return_value=rank),
        ):
            weight_utils.load_attention_sink(local, sink)
        torch.testing.assert_close(local[:8], sink.chunk(8)[rank], rtol=0, atol=0)
        assert torch.isneginf(local[8:]).all()

    padded_sink = pad_checkpoint_tensor(sink, 0, 8, None)
    for rank in range(6):
        local = torch.full((64,), float("nan"))
        with (
            patch.object(weight_utils, "get_tensor_model_parallel_world_size", return_value=6),
            patch.object(weight_utils, "get_tensor_model_parallel_rank", return_value=rank),
        ):
            weight_utils.load_attention_sink(local, padded_sink)
        first = rank * 16 if rank < 4 else (rank - 2) * 16
        torch.testing.assert_close(local[:16], sink[first:first + 16], rtol=0, atol=0)
        assert torch.isneginf(local[16:]).all()

    raw = torch.arange(32, dtype=torch.uint8).repeat(8, 1)
    weight = raw.view(torch.float8_e4m3fn)
    scale = raw.view(torch.float8_e8m0fnu)
    for tensor, code in ((weight, 0), (scale, 127)):
        padded = pad_checkpoint_tensor(tensor, 1, 4, 0).view(torch.uint8)
        assert torch.equal(padded[:, :32], raw)
        assert padded[:, 32:].eq(code).all()

    # At each TP size, a different reduction order may change rounding.
    # In exact arithmetic every virtual output partial must be zero.
    features = torch.arange(32, dtype=torch.float32)
    projection = raw.to(torch.float32)
    output_weights = pad_checkpoint_tensor(projection, 1, 4, 0)
    padded_features = pad_checkpoint_tensor(features, 0, 4, None)
    partials = [(w @ x) for w, x in zip(
        output_weights.chunk(6, dim=1), padded_features.chunk(6), strict=True
    )]
    assert partials[4].count_nonzero() == partials[5].count_nonzero() == 0
    torch.testing.assert_close(sum(partials), projection @ features, rtol=0, atol=0)

    weight_loader = SimpleNamespace(weight_loader=lambda self, weight: weight)
    scale_loader = SimpleNamespace(weight_loader=lambda self, scale: scale)
    wkv = SimpleNamespace(weight=weight_loader, weight_scale=scale_loader)
    pad_engram_projection(wkv, 25600, 25728)
    for loader, dtype, block, code in (
        (weight_loader, torch.float8_e4m3fn, 1, 0),
        (scale_loader, torch.float8_e8m0fnu, 32, 127),
    ):
        original = torch.full((25600 // block, 16), 103, dtype=torch.uint8)
        padded = loader._weight_loader(loader, original.view(dtype)).view(torch.uint8)
        assert padded.shape[0] == 25728 // block
        assert torch.equal(padded[:original.shape[0]], original)
        assert padded[original.shape[0]:].eq(code).all()
    print("TP8 and TP6 sink slices, FP8/UE8M0, virtual groups and Engram projection passed")


if __name__ == "__main__":
    main()
