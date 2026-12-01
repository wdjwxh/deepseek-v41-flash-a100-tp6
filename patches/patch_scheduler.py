"""Keep the scheduler patch tied to the candidate's exact control points."""

from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile


def main():
    path = Path(find_spec("vllm").origin).parent / "v1/core/sched/scheduler.py"
    source = path.read_text()
    replacements = {
        "    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:\n":
            "    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:\n"
            "        if not hasattr(self, '_site_controls'):\n"
            "            from vllm.v1.core.sched.site_tp6_controls import ControlFile\n"
            "            self._site_controls = ControlFile(self.max_num_scheduled_tokens, self.max_num_active_reqs)\n"
            "        site = self._site_controls.get()\n"
            "        active_limit = site.active or self.max_num_active_reqs\n",
        "        token_budget = self.max_num_scheduled_tokens\n":
            "        token_budget = site.batch or self.max_num_scheduled_tokens\n",
        "            self.scheduler_config.long_prefill_token_threshold\n":
            "            (site.long_chunk or self.scheduler_config.long_prefill_token_threshold)\n",
        "        # First, schedule the RUNNING requests.\n":
            "        # Admit a short head-of-queue request ahead of an in-progress long chunk.\n"
            "        # Alternate eligible steps so a steady stream of short prompts cannot starve it.\n"
            "        short_waiting = (site.short_yield and self.current_step % 2 and self.waiting\n"
            "            and len(self.running) + self.num_waiting_for_streaming_input < active_limit\n"
            "            and 0 < self.waiting.peek_request().num_prompt_tokens <= site.short_yield)\n"
            "        decode_due = (site.decode_stride > 1 and self.current_step % site.decode_stride\n"
            "            and any(not req.is_prefill_chunk for req in self.running))\n"
            "\n        # First, schedule the RUNNING requests.\n",
        "            if defer_prefills and request.is_prefill_chunk:\n":
            "            site_yield = ((short_waiting or decode_due) and request.is_prefill_chunk\n"
            "                and request.num_prompt_tokens - request.num_computed_tokens\n"
            "                    > (long_prefill_token_threshold or 2048))\n"
            "            if (defer_prefills or site_yield) and request.is_prefill_chunk:\n",
        "                    num_running >= self.max_num_active_reqs or token_budget <= 0\n":
            "                    num_running >= active_limit or token_budget <= 0\n",
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise RuntimeError(f"Unexpected scheduler anchor: {before!r}")
        source = source.replace(before, after, 1)
    compile(source, str(path), "exec")
    path.write_text(source)
    copyfile(Path(__file__).with_name("scheduler_controls.py"),
             path.with_name("site_tp6_controls.py"))


if __name__ == "__main__":
    main()
