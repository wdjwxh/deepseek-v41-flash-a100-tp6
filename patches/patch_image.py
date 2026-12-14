"""Install shared Engram registration and the conditional TP6 layout."""

from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile


def edit(path: Path, changes: list[tuple[str, str]]) -> None:
    source = path.read_text()
    for before, after in changes:
        if source.count(before) != 1:
            raise RuntimeError(f"Unexpected base source in {path}: {before!r}")
        source = source.replace(before, after, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


def main() -> None:
    root = Path(find_spec("vllm").origin).parent
    attention = root / "models/deepseek_v41/attention.py"
    grouped = "from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA\n"
    rope = "        # Initialize rotary embedding before the indexer/compressor consume it.\n"
    edit(attention, [
        (grouped, grouped + "from vllm.models.deepseek_v41.site_virtual_heads import install_virtual_heads\n"),
        (rope, "        install_virtual_heads(self, config, tp_size)\n\n" + rope),
    ])
    vocab = root / "model_executor/layers/vocab_parallel_embedding.py"
    edit(vocab, [
        ("from collections.abc import Sequence\n", "import math\nfrom collections.abc import Sequence\n"),
        ("        self.padding_size = padding_size\n",
         "        self.padding_size = math.lcm(padding_size, self.tp_size)\n"),
    ])
    copyfile(Path(__file__).with_name("virtual_heads.py"),
             attention.with_name("site_virtual_heads.py"))
    engram = root / "models/deepseek_v41/common/engram.py"
    allocator = "def _allocate_huge_page_storage(num_bytes: int) -> torch.Tensor | None:\n"
    doc = '    """Register prefaulted huge pages, or return None for pinned-memory fallback."""\n'
    edit(engram, [
        (allocator + doc, allocator + doc
         + '    if os.environ.get("SITE_ENGRAM_CHUNKED_PIN") == "1":\n'
         + "        from vllm.models.deepseek_v41.site_host_engram import allocate_registered\n"
         + "\n        return allocate_registered(num_bytes)\n"),
        ("        return ColumnParallelLinear(\n"
         "            input_size,\n"
         "            self.dim * (self.hc_mult + 1),\n",
         "        logical_width = self.dim * (self.hc_mult + 1)\n"
         "        tp = 1 if self.use_sequence_parallel else get_tensor_model_parallel_world_size()\n"
         "        align = tp * 32\n"
         "        width = logical_width if tp != 6 else -(-logical_width // align) * align\n"
         "        projection = ColumnParallelLinear(\n"
         "            input_size,\n"
         "            width,\n"),
        ("            disable_tp=self.use_sequence_parallel,\n        )\n",
         "            disable_tp=self.use_sequence_parallel,\n        )\n"
         "        if width != logical_width:\n"
         "            from vllm.models.deepseek_v41.site_virtual_heads import pad_engram_projection\n"
         "\n            pad_engram_projection(projection, logical_width, width)\n"
         "        return projection\n"),
        ("        num_kv_tokens = hash_ids.shape[0]\n",
         "        kv = self.trim_wkv_padding(kv)\n"
         "        num_kv_tokens = hash_ids.shape[0]\n"),
        ('    def _post_wkv(\n',
         '    def trim_wkv_padding(self, kv: torch.Tensor) -> torch.Tensor:\n'
         '        width = self.dim * (self.hc_mult + 1)\n'
         '        return kv if kv.shape[-1] == width else kv[..., :width].contiguous()\n'
         '\n    def _post_wkv(\n'),
    ])
    prefetch = root / "models/deepseek_v41/nvidia/specialized_decode/engram/prefetch.py"
    edit(prefetch, [
        ("                out[:num_tokens].copy_(kv)\n",
         "                out[:num_tokens].copy_(engram.trim_wkv_padding(kv))\n"),
    ])
    speculative = root / "config/speculative.py"
    edit(speculative, [
        ("        if not draft_overrides:\n",
         '        if target_hf_overrides.get("site_tp6_virtual_heads") is True:\n'
         '            # DSpark is loaded from the same 1017 checkpoint and shares the TP geometry.\n'
         '            for key in ("site_tp6_virtual_heads", "num_attention_heads", "o_groups"):\n'
         '                draft_overrides[key] = target_hf_overrides[key]\n'
         '\n        if not draft_overrides:\n'),
    ])
    copyfile(Path(__file__).with_name("host_engram.py"),
             attention.with_name("site_host_engram.py"))


if __name__ == "__main__":
    main()
