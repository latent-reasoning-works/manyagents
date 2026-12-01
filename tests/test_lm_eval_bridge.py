import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("lm_eval")
from lm_eval.api.instance import Instance
from manyagents.lm_eval_bridge import ManyAgentsLM, run_lm_eval


def request(**kwargs):
    return Instance(
        "generate_until", {}, ("question", kwargs), 0, ("tiny_bridge", 0, 1)
    )


def test_generation(tmp_path):
    lm = ManyAgentsLM.create_from_arg_string(
        "adapter=mock,response=yesSTOPno,delay=0", {"output_dir": str(tmp_path)}
    )
    assert lm.generate_until(
        [request(until=["STOP"], max_gen_toks=7, temperature=0.3)]
    ) == ["yes"]
    assert lm.records[("tiny_bridge", 0, 0)]["raw_text"] == "yes"

    async def inside():
        return lm.generate_until([request(until="STOP")])

    assert asyncio.run(inside()) == ["yes"]


def test_refusal_and_failure(tmp_path):
    with pytest.raises(ValueError, match="text"):
        ManyAgentsLM("placeholder")
    lm = ManyAgentsLM("mock", {"fail_rate": 1, "delay": 0}, output_dir=tmp_path)
    with pytest.raises(RuntimeError, match="tiny_bridge.*0.*Simulated failure"):
        lm.generate_until([request()])
    for method in (lm.loglikelihood, lm.loglikelihood_rolling):
        with pytest.raises(NotImplementedError, match="generation tasks only"):
            method([])


@pytest.fixture
def local_task(tmp_path):
    data = tmp_path / "data.jsonl"
    fixtures = Path(__file__).parent / "fixtures/lm_eval"
    data.write_text((fixtures / "data.jsonl").read_text())
    task = tmp_path / "tiny.yaml"
    task.write_text(
        (fixtures / "tiny.yaml")
        .read_text()
        .replace("__DATA__", str(data))
        .replace("__CACHE__", str(tmp_path / "cache"))
    )
    return tmp_path


def test_run(local_task, tmp_path):
    out = tmp_path / "out"
    summary = run_lm_eval(
        "mock",
        {"response": "yes", "delay": 0},
        ["tiny_bridge"],
        out,
        include_path=str(local_task),
    )
    assert (
        summary["tasks"]["tiny_bridge"]["metrics"]["exact_match,none"]["value"] == 0.5
    )
    assert summary["tasks"]["tiny_bridge"]["samples"] == 2
    assert list(out.glob("lm_eval/*/results_*.json"))
    assert list(out.glob("lm_eval/*/samples_tiny_bridge_*.jsonl"))
    assert json.loads((out / "summary.json").read_text()) == summary


def test_registration_and_mapping(monkeypatch, tmp_path):
    from lm_eval.api.registry import get_model
    from manyagents.adapters import ADAPTER_REGISTRY, MockAdapter

    calls = []

    class Recording(MockAdapter):
        async def run(self, task_config, input_files):
            calls.append(task_config)
            return await super().run(task_config, input_files)

    monkeypatch.setitem(ADAPTER_REGISTRY, "recording", Recording)
    assert get_model("manyagents") is ManyAgentsLM
    lm = ManyAgentsLM(
        "recording",
        {"response": "yes", "delay": 0, "max_new_tokens": 99},
        output_dir=tmp_path,
    )
    lm.generate_until([request(max_gen_toks=7, temperature=0.3)])
    assert calls[0]["max_new_tokens"] == 7
    assert calls[0]["temperature"] == 0.3
    assert calls[0]["prompt"] == "question"


@pytest.fixture
def trace_adapter(monkeypatch):
    import numpy as np
    from manyagents.adapters import ADAPTER_REGISTRY, MockAdapter
    from manyagents.schemas.reasoning import ReasoningTrace, ReasoningStep

    class Tracing(MockAdapter):
        async def run(self, task_config, input_files):
            result = await super().run(task_config, input_files)
            trace = ReasoningTrace(
                steps=[ReasoningStep(0, "first"), ReasoningStep(1, "second")]
            )
            result["output_files"]["trace"] = self.save_text_output(
                trace.to_json(), "trace.json"
            )
            states = self.output_dir / "states.npz"
            np.savez(states, steps=np.ones((2, 3)))
            result["output_files"]["hidden_states"] = states
            return result

    monkeypatch.setitem(ADAPTER_REGISTRY, "tracing", Tracing)
    return "tracing"


def test_judged_traces(trace_adapter, local_task, tmp_path):
    from manyagents.schemas.reasoning import TraceStore

    out = tmp_path / "out"
    summary = run_lm_eval(
        trace_adapter,
        {"response": "yes", "delay": 0},
        ["tiny_bridge"],
        out,
        include_path=str(local_task),
    )
    traces = list(TraceStore(out / "traces", mode="r"))
    assert [trace.success for trace in traces] == [True, False]
    assert all(
        trace.judge == "lm-eval:tiny_bridge:exact_match,none" for trace in traces
    )
    assert all(trace.has_tensors for trace in traces)
    assert summary["tasks"]["tiny_bridge"]["success"] == 1
    assert summary["tasks"]["tiny_bridge"]["failure"] == 1


@pytest.mark.parametrize(
    "problem",
    ["fraction", "missing", "count", "unmatched", "repeats", "invalid_states"],
)
def test_judge_contract(problem, trace_adapter, tmp_path):
    from manyagents.lm_eval_bridge import _judge_results
    from manyagents.schemas.reasoning import TraceStore

    lm = ManyAgentsLM(
        trace_adapter, {"response": "yes", "delay": 0}, output_dir=tmp_path
    )
    lm.generate_until([request()])
    sample = {
        "doc_id": 0,
        "filter": "none",
        "metrics": ["exact_match"],
        "exact_match": 1,
        "resps": [["yes"]],
    }
    results = {
        "samples": {"tiny_bridge": [sample]},
        "results": {
            "tiny_bridge": {"exact_match,none": 1, "exact_match_stderr,none": "N/A"}
        },
    }
    if problem == "fraction":
        sample["exact_match"] = 0.5
    elif problem == "missing":
        del sample["exact_match"]
    elif problem == "count":
        sample["resps"][0].append("yes")
    elif problem == "unmatched":
        sample["doc_id"] = 7
    elif problem == "repeats":
        lm.generate_until([request()])
        sample["resps"][0].append("yes")
    else:
        import numpy as np

        np.savez(
            lm.records[("tiny_bridge", 0, 0)]["output_files"]["hidden_states"],
            steps=np.full((2, 3), np.nan),
        )
    if problem in ("fraction", "missing", "count"):
        with pytest.raises(ValueError):
            _judge_results(lm, results, tmp_path, None)
        assert not (tmp_path / "traces/traces.jsonl").exists()
    else:
        summary = _judge_results(lm, results, tmp_path, None)
        counts = summary["tasks"]["tiny_bridge"]
        if problem == "unmatched":
            assert counts["unjudged"] == 1
            assert list(TraceStore(tmp_path / "traces", mode="r"))[0].success is None
        elif problem == "repeats":
            assert counts["success"] == 2
        else:
            assert counts["traces_failed"] == 1


def test_missing_extra(tmp_path):
    import subprocess
    import sys

    code = """
import builtins
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == 'lm_eval' or name.startswith('lm_eval.'):
        raise ImportError('blocked optional dependency')
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
from manyagents.lm_eval_bridge import ManyAgentsLM
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "manyagents[lm-eval]" in result.stderr


def test_empty_run(monkeypatch, tmp_path):
    import lm_eval

    monkeypatch.setattr(lm_eval, "simple_evaluate", lambda **kwargs: None)
    with pytest.raises(SystemExit) as exc:
        run_lm_eval("mock", {}, [], tmp_path)
    assert exc.value.code == 1


def test_native_write_failure(monkeypatch, local_task, tmp_path):
    from lm_eval.loggers import EvaluationTracker

    monkeypatch.setattr(
        EvaluationTracker, "save_results_aggregated", lambda *args, **kwargs: None
    )
    with pytest.raises(RuntimeError, match="native results"):
        run_lm_eval(
            "mock",
            {"response": "yes", "delay": 0},
            ["tiny_bridge"],
            tmp_path / "out",
            include_path=str(local_task),
        )


def test_count_mismatch_per_task(tmp_path):
    from manyagents.lm_eval_bridge import _judge_results

    lm = ManyAgentsLM("mock", {"response": "yes", "delay": 0}, output_dir=tmp_path)
    lm.generate_until([request(), request()])
    sample = {
        "doc_id": 0,
        "filter": "none",
        "metrics": ["exact_match"],
        "exact_match": 1,
        "resps": [["yes"]],
    }
    results = {
        "samples": {"tiny_bridge": [sample], "other": [sample]},
        "results": {
            "tiny_bridge": {"exact_match,none": 1},
            "other": {"exact_match,none": 1},
        },
    }
    with pytest.raises(ValueError, match="count mismatch"):
        _judge_results(lm, results, tmp_path, None)


def test_bridge_cut_is_unjudged(trace_adapter, tmp_path, monkeypatch):
    from manyagents.lm_eval_bridge import _judge_results
    from manyagents.schemas.reasoning import TraceStore

    lm = ManyAgentsLM(
        trace_adapter, {"response": "yesSTOPtail", "delay": 0}, output_dir=tmp_path
    )
    original = lm.adapter.run

    async def ignores_stop(config, files):
        assert config["stop"] == ["STOP"]
        return await original({k: v for k, v in config.items() if k != "stop"}, files)

    monkeypatch.setattr(lm.adapter, "run", ignores_stop)
    assert lm.generate_until([request(until=["STOP"])]) == ["yes"]
    record = lm.records[("tiny_bridge", 0, 0)]
    assert record["bridge_truncated"] is True
    assert record["adapter_stopped"] is False
    results = {
        "samples": {
            "tiny_bridge": [
                {
                    "doc_id": 0,
                    "filter": "none",
                    "metrics": ["exact_match"],
                    "exact_match": 1,
                    "resps": [["yes"]],
                }
            ]
        },
        "results": {"tiny_bridge": {"exact_match,none": 1}},
    }
    counts = _judge_results(lm, results, tmp_path, None)["tasks"]["tiny_bridge"]
    assert counts["unjudged"] == 1
    assert counts["success"] == 0
    assert counts["unjudged_reasons"] == {"bridge_truncated_response": 1}
    trace = list(TraceStore(tmp_path / "traces", mode="r"))[0]
    assert trace.success is None
    assert trace.judge == "none"


def test_adapter_stop_record(tmp_path):
    lm = ManyAgentsLM(
        "mock", {"response": "yesSTOPtail", "delay": 0}, output_dir=tmp_path
    )
    assert lm.generate_until([request(until=["STOP"])]) == ["yes"]
    record = lm.records[("tiny_bridge", 0, 0)]
    assert record["adapter_stopped"] is True
    assert record["bridge_truncated"] is False


@pytest.mark.parametrize(
    "adapter,expected",
    [
        ("mock", "raw"),
        ("openai", "chat_single_user"),
        ("claude", "chat_single_user"),
        ("ollama", "chat_single_user"),
    ],
)
def test_prompt_contract(adapter, expected, monkeypatch, tmp_path):
    from manyagents.adapters import ADAPTER_REGISTRY, MockAdapter

    calls = []

    class Recording(MockAdapter):
        async def run(self, config, files):
            calls.append(config)
            return await super().run({**config, "response": "yes", "delay": 0}, files)

    monkeypatch.setitem(ADAPTER_REGISTRY, adapter, Recording)
    lm = ManyAgentsLM(adapter, output_dir=tmp_path)
    lm.generate_until([request(do_sample=False, temperature=0.9)])
    assert calls[0]["prompt_format"] == expected
    assert calls[0]["max_new_tokens"] == 256
    assert calls[0]["temperature"] == 0
    assert lm.records[("tiny_bridge", 0, 0)]["prompt_format"] == expected
    with pytest.raises(ValueError, match="system_instruction"):
        ManyAgentsLM(adapter, {"system_prompt": "Do math"})


def test_raw_prompt():
    from manyagents.inference import build_prompt

    assert (
        build_prompt(object(), "already formatted", prompt_format="raw")
        == "already formatted"
    )


@pytest.mark.parametrize("chat", [False, True])
def test_cached_native_parity(chat, monkeypatch, tmp_path):
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lm_eval.models.huggingface import HFLM
    from lm_eval import simple_evaluate
    from manyagents import inference

    cached = try_to_load_from_cache("sshleifer/tiny-gpt2", "config.json")
    if not isinstance(cached, str):
        pytest.skip("tiny-gpt2 is not cached")
    snapshot = str(Path(cached).parent)
    try:
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True
        ).eval()
    except OSError:
        pytest.skip("tiny-gpt2 cache is incomplete")
    monkeypatch.setattr(
        inference, "get_model", lambda *a, **k: (model, tokenizer, None)
    )
    native = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
    bridge = ManyAgentsLM("hf", {"model": snapshot}, output_dir=tmp_path / "out")
    if chat and not tokenizer.chat_template:
        with pytest.raises(ValueError, match="chat template"):
            bridge.chat_template(True)
        # Also exercise templating with an explicit local template.
        tokenizer.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    data = tmp_path / "three.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"q": q, "a": "yes"})
            for q in ["Hello", "One plus one is", "The sky is"]
        )
    )
    task = dict(
        task="local_parity",
        dataset_path="json",
        dataset_kwargs={
            "cache_dir": str(tmp_path / "cache"),
            "data_files": {"test": str(data)},
        },
        test_split="test",
        output_type="generate_until",
        doc_to_text="{{q}}",
        doc_to_target="{{a}}",
        generation_kwargs={"max_gen_toks": 4, "do_sample": False, "until": []},
        metric_list=[
            {"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}
        ],
    )
    results = [
        simple_evaluate(
            model=lm,
            tasks=[task],
            apply_chat_template=chat,
            log_samples=True,
            bootstrap_iters=0,
        )
        for lm in (native, bridge)
    ]
    assert [s["resps"] for s in results[0]["samples"]["local_parity"]] == [
        s["resps"] for s in results[1]["samples"]["local_parity"]
    ]


@pytest.mark.parametrize(
    "adapter,expected", [("mock", "raw"), ("openai", "chat_single_user")]
)
def test_saved_prompt_format(adapter, expected, monkeypatch, local_task, tmp_path):
    from manyagents.adapters import ADAPTER_REGISTRY, MockAdapter

    monkeypatch.setitem(ADAPTER_REGISTRY, adapter, MockAdapter)
    out = tmp_path / "saved"
    summary = run_lm_eval(
        adapter,
        {"response": "yes", "delay": 0},
        ["tiny_bridge"],
        out,
        include_path=str(local_task),
    )
    assert summary["prompt_format"] == expected
    assert summary["completion_comparable"] == (expected == "raw")
    if expected != "raw":
        assert "not comparable" in summary["comparability_note"]
    rows = [
        json.loads(line)
        for path in out.glob("lm_eval/*/samples_*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert rows and all(row["prompt_format"] == expected for row in rows)
