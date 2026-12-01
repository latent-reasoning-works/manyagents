"""Optional generation bridge and per-sample answer judge for lm-eval."""

import asyncio
from collections import Counter
from functools import cached_property
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import logging
import math
from numbers import Real
from pathlib import Path
import shutil
import tempfile

try:
    from lm_eval.api.model import LM
    from lm_eval.api.registry import register_model
except ImportError as exc:
    raise ImportError(
        "lm-eval requires the optional extra: manyagents[lm-eval]"
    ) from exc

from manyagents.adapters import ADAPTER_REGISTRY
from manyagents.experiment import _extract_raw_response, _load_validated_trace
from manyagents.schemas.reasoning import TraceStore
from manyagents.types import validate_adapter_result
from manyagents.stopping import truncate_stops

log = logging.getLogger(__name__)


def _drive(coroutine):
    """Run adapter work on a fresh loop, including from a running caller loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


@register_model("manyagents")
class ManyAgentsLM(LM):
    """Expose one manyagents text adapter through lm-eval's generation API."""

    def __init__(self, adapter="mock", adapter_config=None, output_dir=None, **kwargs):
        super().__init__()
        if adapter not in ADAPTER_REGISTRY:
            raise ValueError(f"Unknown adapter: {adapter}")
        self.adapter = ADAPTER_REGISTRY[adapter]()
        if not self.adapter.PRODUCES_TEXT_RESPONSE:
            raise ValueError(f"Adapter {adapter} does not produce text responses")
        self.adapter_name = adapter
        # These are harness construction options, not adapter task options.
        for key in ("batch_size", "max_batch_size", "device"):
            kwargs.pop(key, None)
        self.adapter_config = {**(adapter_config or {}), **kwargs}
        if self.adapter_config.get("system_prompt"):
            raise ValueError(
                "The lm-eval bridge rejects system_prompt; use lm-eval's system_instruction"
            )
        self.prompt_format = (
            "chat_single_user" if adapter in {"claude", "openai", "ollama"} else "raw"
        )
        self._temporary = (
            tempfile.TemporaryDirectory(prefix="manyagents-lm-eval-")
            if output_dir is None
            else None
        )
        self.output_dir = Path(output_dir or self._temporary.name)
        self.records = {}
        self._repeats = Counter()

    @cached_property
    def tokenizer(self):
        from manyagents import inference

        if self.adapter_name not in {"hf", "local_llm", "vllm"}:
            raise ValueError("Chat templates require an adapter with a local tokenizer")
        path = inference.resolve_model_path(
            self.adapter_config.get("model", self.adapter.DEFAULT_MODEL),
            self.adapter_config.get("available_models"),
        )
        if self.adapter_name == "vllm":
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(path)
        return inference.get_model(path, dtype=self.adapter_config.get("dtype"))[1]

    @property
    def tokenizer_name(self):
        return self.tokenizer.name_or_path.replace("/", "__")

    def chat_template(self, chat_template=False):
        from lm_eval.models.huggingface import HFLM

        template = HFLM.chat_template(self, chat_template)
        if chat_template and not template:
            raise ValueError(
                "Tokenizer has no chat template; supply one before using apply_chat_template=True"
            )
        self._chat_template = template
        return template

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        from lm_eval.models.huggingface import HFLM

        self.chat_template_args = dict(
            self.adapter_config.get("chat_template_args", {})
        )
        self.chat_template_args["chat_template"] = getattr(
            self, "_chat_template", None
        ) or self.chat_template(True)
        return HFLM.apply_chat_template(self, chat_history, add_generation_prompt)

    def loglikelihood(self, requests):
        raise NotImplementedError(
            "This bridge supports generation tasks only: API backends expose no log-likelihoods"
        )

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError(
            "This bridge supports generation tasks only: API backends expose no log-likelihoods"
        )

    def generate_until(self, requests):
        return _drive(self._generate(requests))

    async def _generate(self, requests):
        responses = []
        for request in requests:
            task, doc_id = request.task_name, request.doc_id
            pair = (task, doc_id)
            repeat = self._repeats[pair]
            config = deepcopy(self.adapter_config)
            context, generation = request.args
            from lm_eval.models.utils import normalize_gen_kwargs

            generation = normalize_gen_kwargs(
                generation, config.get("max_new_tokens", 256)
            )
            until = generation.pop("until") or []
            config.update(
                prompt=context,
                dataset=task,
                task_id=str(doc_id),
                stop=until,
                prompt_format=self.prompt_format,
                max_new_tokens=generation.pop("max_gen_toks"),
                temperature=generation.get("temperature", 0.0),
                generation_kwargs=generation,
            )
            directory = self.output_dir / "responses" / str(len(self.records))
            directory.mkdir(parents=True, exist_ok=False)
            self.adapter._output_dir = directory
            try:
                result = validate_adapter_result(
                    await self.adapter.run(config, {}), self.adapter_name
                )
                if not result["success"]:
                    raise ValueError(
                        f"{result['summary']}: {result.get('metadata', {})}"
                    )
                raw = _extract_raw_response(result["output_files"])
                files = {}
                for kind in ("trace", "hidden_states"):
                    if kind in result["output_files"]:
                        source = Path(result["output_files"][kind])
                        target = directory / f"collected_{kind}{source.suffix}"
                        shutil.copyfile(source, target)
                        files[kind] = target
            except Exception as exc:
                raise RuntimeError(
                    f"{self.adapter_name} task={task} doc_id={doc_id}: {exc}"
                ) from exc
            scored, truncated = truncate_stops(raw, until)
            self.records[(task, doc_id, repeat)] = dict(
                prompt_format=self.prompt_format,
                scored_text=scored,
                bridge_truncated=truncated,
                adapter_stopped=not truncated
                and result.get("metadata", {}).get("finish_reason") == "stop",
                raw_text=raw,
                metadata=deepcopy(result.get("metadata", {})),
                output_files=files,
            )
            self._repeats[pair] += 1
            responses.append(scored)
        return responses


def _available(value):
    """Normalize unavailable harness statistics for strict JSON output."""
    if value is None or value == "N/A":
        return None
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    return value


def _judge_results(lm, results, output_dir, judge_metric):
    """Validate all sample scores and counts before persisting judged traces."""
    summary = {
        "tasks": {},
        "prompt_format": lm.prompt_format,
        "completion_comparable": lm.prompt_format == "raw",
        "comparability_note": (
            "Chat-only backend: numbers are not comparable with completion-format lm-eval numbers."
            if lm.prompt_format == "chat_single_user"
            else "Raw lm-eval prompts; decoding and dtype must also match for comparison."
        ),
        "dtype": lm.adapter_config.get("dtype"),
    }
    judgments = {}
    expected_counts = Counter()
    if not any(results.get("samples", {}).values()):
        raise SystemExit(1)
    for task, samples in results.get("samples", {}).items():
        reported = results["results"][task]
        metrics = {
            key: {
                "value": _available(value),
                "stderr": _available(reported.get(key.replace(",", "_stderr,", 1))),
            }
            for key, value in reported.items()
            if "," in key and "_stderr," not in key
        }
        selected = (
            judge_metric.get(task) if isinstance(judge_metric, dict) else judge_metric
        )
        if selected is None:
            # Samples retain process_results metric order and filter execution order.
            selected = (
                f"{samples[0]['metrics'][0]},{samples[0]['filter']}"
                if samples
                else None
            )
        if not selected or "," not in selected:
            raise ValueError(f"{task}: judge_metric must be metric,filter")
        metric, filter_name = selected.split(",", 1)
        chosen = [s for s in samples if s["filter"] == filter_name]
        if not chosen:
            raise ValueError(f"{task}: missing per-sample judge metric {selected}")
        seen = set()
        for sample in chosen:
            value = sample.get(metric)
            if not isinstance(value, Real) or value not in (0, 1):
                raise ValueError(
                    f"{task}: {selected} must be a per-sample 0/1 metric; got {value!r}"
                )
            doc_id = sample["doc_id"]
            if doc_id in seen:
                raise ValueError(f"{task}: duplicate sample {doc_id}")
            seen.add(doc_id)
            repeats = sum(len(responses) for responses in sample["resps"])
            expected_counts[task] += repeats
            for repeat in range(repeats):
                judgments[(task, doc_id, repeat)] = (
                    bool(value),
                    f"lm-eval:{task}:{selected}",
                )
        summary["tasks"][task] = {
            "metrics": metrics,
            "samples": len(chosen),
            "success": 0,
            "failure": 0,
            "unjudged": 0,
            "traces_failed": 0,
            "unjudged_reasons": {},
        }
    actual_counts = Counter(key[0] for key in lm.records)
    if expected_counts != actual_counts:
        raise ValueError(
            f"lm-eval sample/record count mismatch: {dict(expected_counts)} != {dict(actual_counts)}"
        )
    if not sum(expected_counts.values()):
        raise SystemExit(1)
    with TraceStore(Path(output_dir) / "traces") as store:
        for key, record in lm.records.items():
            counts = summary["tasks"].get(key[0])
            if counts is None:
                raise ValueError(f"Unknown record task: {key[0]}")
            if "trace" not in record["output_files"]:
                if lm.adapter_config.get("build_trace") or lm.adapter_config.get(
                    "capture_hidden_states"
                ):
                    counts["traces_failed"] += 1
                continue
            try:
                trace, states = _load_validated_trace(
                    record["output_files"], lm.adapter_config
                )
                trace.success, trace.judge = judgments.get(key, (None, "none"))
                if record.get("bridge_truncated"):
                    trace.success, trace.judge = None, "none"
                    reason = "bridge_truncated_response"
                    reasons = counts["unjudged_reasons"]
                    reasons[reason] = reasons.get(reason, 0) + 1
                    trace.task.metadata["unjudged_reason"] = reason
                store.append(trace, hidden_states=states)
                counts[
                    "unjudged"
                    if trace.success is None
                    else "success"
                    if trace.success
                    else "failure"
                ] += 1
            except Exception:
                counts["traces_failed"] += 1
                log.exception("Could not persist trace %s", key)
    return summary


def run_lm_eval(
    adapter_name,
    adapter_config,
    tasks,
    output_dir,
    limit=None,
    num_fewshot=None,
    seed=0,
    include_path=None,
    judge_metric=None,
    apply_chat_template=False,
    system_instruction=None,
):
    """Evaluate generation tasks, save native outputs, and persist judged traces.

    judge_metric is ``metric,filter`` or a task-to-``metric,filter`` mapping.
    By default each task uses its first per-sample metric and first filter.
    """
    from lm_eval import simple_evaluate
    from lm_eval.loggers import EvaluationTracker
    from lm_eval.tasks import TaskManager

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lm = ManyAgentsLM(adapter_name, adapter_config, output_dir=output_dir)
    tracker = EvaluationTracker(output_path=str(output_dir / "lm_eval"))
    with tempfile.TemporaryDirectory(prefix="manyagents-task-") as task_dir:
        bundled = Path(__file__).parent / "configs/lm_eval_tasks"
        if include_path is None or Path(include_path).resolve() == bundled.resolve():
            task_yaml = (
                (bundled / "wiring.yaml")
                .read_text()
                .replace("__DATA__", str(bundled / "wiring.jsonl"))
                .replace("__CACHE__", str(Path(task_dir) / "cache"))
            )
            Path(task_dir, "wiring.yaml").write_text(task_yaml)
            include_path = task_dir
        results = simple_evaluate(
            model=lm,
            apply_chat_template=apply_chat_template,
            system_instruction=system_instruction,
            model_args={"model": adapter_config.get("model", adapter_name)},
            tasks=tasks,
            limit=limit,
            num_fewshot=num_fewshot,
            random_seed=seed,
            numpy_random_seed=seed,
            torch_random_seed=seed,
            fewshot_random_seed=seed,
            task_manager=TaskManager(include_path=include_path),
            log_samples=True,
            evaluation_tracker=tracker,
        )
    if not results or not results.get("samples"):
        raise SystemExit(1)
    summary = _judge_results(lm, results, output_dir, judge_metric)
    samples = results.pop("samples")
    for task, task_samples in samples.items():
        for sample in task_samples:
            sample["prompt_format"] = lm.prompt_format
            records = [
                r
                for (t, d, _), r in lm.records.items()
                if t == task and d == sample["doc_id"]
            ]
            sample["adapter_metadata"] = [r["metadata"] for r in records]
    summary["dtype"] = (
        sorted(
            {
                str(r["metadata"]["dtype"])
                for r in lm.records.values()
                if r["metadata"].get("dtype") is not None
            }
        )
        or summary["dtype"]
    )
    tracker.save_results_aggregated(results=results, samples=samples)
    native_dir = (
        output_dir
        / "lm_eval"
        / str(tracker.general_config_tracker.model_name_sanitized)
    )
    date_id = getattr(tracker, "date_id", None)
    if date_id is None or not (native_dir / f"results_{date_id}.json").is_file():
        raise RuntimeError("lm-eval failed to write native results")
    for task, task_samples in samples.items():
        tracker.save_results_samples(task_name=task, samples=task_samples)
        sample_path = native_dir / f"samples_{task}_{date_id}.jsonl"
        if not sample_path.is_file() or len(
            sample_path.read_text().splitlines()
        ) != len(task_samples):
            raise RuntimeError(f"lm-eval failed to write native samples for {task}")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    return summary


if __name__ == "__main__":
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()
