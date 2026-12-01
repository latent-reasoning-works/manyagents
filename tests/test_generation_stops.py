"""Offline tests for generation stops and token-aligned traces."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manyagents import inference
from manyagents.adapters.mock_adapter import MockAdapter
from manyagents.adapters.openai_adapter import OpenAIAdapter, OllamaAdapter
from manyagents.adapters.claude_adapter import ClaudeAdapter


class Tokenizer:
    eos_token_id = 9
    pieces = {
        0: "promptSTOP",
        1: "yes",
        2: "\n",
        3: "answer",
        4: "STOP",
        5: "tail",
        6: "xSTOP",
        9: "</s>",
    }

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[0]])}

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        return "".join(
            self.pieces[int(i)]
            for i in ids
            if not (skip_special_tokens and int(i) == 9)
        )

    def encode(self, text, **kwargs):
        # Deliberately different segmentation from the generated token sequence.
        return list(range(len(text)))


class Model:
    device = "cpu"
    config = SimpleNamespace(num_hidden_layers=1)
    generation_config = SimpleNamespace(eos_token_id=9)

    def __init__(self, ids):
        self.ids = ids
        self.emitted = []

    def generate(self, input_ids, **kwargs):
        states = []
        seq = input_ids
        for token in self.ids[: kwargs["max_new_tokens"]]:
            self.emitted.append(token)
            seq = torch.cat([seq, torch.tensor([[token]])], dim=1)
            states.append((torch.ones(1, 1, 2), torch.ones(1, 1, 2)))
            criteria = kwargs.get("stopping_criteria")
            if token == 9 or (criteria and criteria(seq, None).all()):
                break
        if kwargs.get("return_dict_in_generate"):
            return SimpleNamespace(sequences=seq, hidden_states=tuple(states))
        return seq


@pytest.mark.parametrize(
    "ids,stop,text,count,reason",
    [
        ([1, 4, 5], ["STOP"], "yes", 1, "stop"),
        ([1, 6, 5], ["STOP"], "yes", 1, "stop"),
        ([1, 9], ["</s>"], "yes", 1, "stop"),
        ([1, 4, 5], None, "yesSTOPtail", 3, "length"),
        ([1, 9], None, "yes", 2, "eos"),
    ],
)
def test_hf_generation(ids, stop, text, count, reason):
    model = Model(ids)
    gen = inference.generate_with_hidden_states(
        model, Tokenizer(), "prompt", max_new_tokens=len(ids), stop=stop
    )
    assert gen["text"] == text
    assert gen["n_new_tokens"] == count
    assert gen["token_hidden_states"].shape == (count, 2, 2)
    assert gen["finish_reason"] == reason
    if reason == "stop":
        assert len(model.emitted) == 2
    metadata = {}
    assert (
        inference.generate(
            Model(ids),
            Tokenizer(),
            "prompt",
            max_new_tokens=len(ids),
            stop=stop,
            metadata=metadata,
        )
        == text
    )
    assert metadata["finish_reason"] == reason


def test_trace_alignment():
    from manyagents.schemas.reasoning import TaskInfo

    trace, states = inference.extract_trace(
        Model([1, 2, 3, 6, 5]),
        Tokenizer(),
        "prompt",
        TaskInfo(dataset="test", task_id="0", prompt="prompt"),
        "fake",
        "fake",
        stop=["STOP"],
        max_new_tokens=5,
    )
    assert trace.response_text == "yes\nanswer"
    assert trace.output_tokens == 3
    assert sum(step.token_count for step in trace.steps) == 3
    assert states["token_level"].shape[0] == 3
    assert states["pooled_steps"].shape[0] == len(trace.steps)
    assert np.isfinite(states["pooled_steps"]).all()


@pytest.mark.parametrize(
    "adapter,key,limit",
    [
        (OpenAIAdapter, "stop", 4),
        (OllamaAdapter, "stop", 4),
        (ClaudeAdapter, "stop_sequences", 8191),
    ],
)
def test_provider_stop_prefix(adapter, key, limit):
    stops = [str(i) for i in range(limit + 1)]
    params = adapter()._build_api_params(
        {"prompt": "q", "stop": stops, "max_new_tokens": 7}
    )
    assert params[key] == stops[:limit]
    assert params["max_tokens"] == 7


def test_mock_stop(tmp_path):
    adapter = MockAdapter()
    adapter._output_dir = tmp_path
    result = asyncio.run(
        adapter.run({"response": "yesSTOPtail", "stop": ["STOP"], "delay": 0}, {})
    )
    assert result["output_files"]["raw_response"].read_text() == "yes"
    assert result["metadata"]["finish_reason"] == "stop"


def test_cached_tiny_gpt2():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(
        try_to_load_from_cache("sshleifer/tiny-gpt2", "config.json"), str
    ):
        pytest.skip("tiny-gpt2 is not cached")
    snapshot = str(
        __import__("pathlib")
        .Path(try_to_load_from_cache("sshleifer/tiny-gpt2", "config.json"))
        .parent
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True)
    text = inference.generate(
        model, tokenizer, "Hello", max_new_tokens=4, temperature=0
    )
    stop = text.strip().split()[0]
    metadata = {}
    result = inference.generate(
        model,
        tokenizer,
        "Hello",
        max_new_tokens=4,
        temperature=0,
        stop=[stop],
        metadata=metadata,
    )
    assert stop not in result
    assert metadata["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "adapter_cls,reason,expected,limit",
    [
        (OpenAIAdapter, "length", "length", 4),
        (OllamaAdapter, "stop", "stop", 4),
        (ClaudeAdapter, "stop_sequence", "stop", 8191),
        (ClaudeAdapter, "end_turn", "eos", 8191),
        (ClaudeAdapter, "tool_use", None, 8191),
    ],
)
def test_provider_metadata(adapter_cls, reason, expected, limit, tmp_path):
    from unittest.mock import AsyncMock

    adapter = adapter_cls()
    adapter._output_dir = tmp_path
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="yes"), finish_reason=reason
            )
        ],
        content=[SimpleNamespace(type="text", text="yes")],
        usage=SimpleNamespace(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            input_tokens=1,
            output_tokens=1,
        ),
        stop_reason=reason,
    )
    create = AsyncMock(return_value=response)
    adapter.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        messages=SimpleNamespace(create=create),
    )
    stops = [str(i) for i in range(limit + 1)]
    result = asyncio.run(adapter.run({"prompt": "q", "stop": stops}, {}))
    assert result["success"], result
    assert result["metadata"]["finish_reason"] == expected
    assert result["metadata"]["stop_limit_exceeded"] is True
    assert result["metadata"]["stop_sequences_sent"] == stops[:limit]
    assert result["metadata"]["stop_sequences_omitted"] == stops[limit:]


def test_vllm_trace_stop(monkeypatch):
    from manyagents.schemas.reasoning import TaskInfo

    calls = []

    def generate(*args, **kwargs):
        calls.append(kwargs)
        return [
            {
                "text": "yes",
                "prompt_token_ids": [0],
                "completion_token_ids": [1],
                "input_length": 1,
                "generation_time_ms": 1,
                "finish_reason": "stop",
            }
        ]

    monkeypatch.setattr(inference, "vllm_generate", generate)
    monkeypatch.setattr(
        inference,
        "forward_hidden_states",
        lambda *a, **k: {
            "token_hidden_states": np.ones((1, 2, 2)),
            "n_new_tokens": 1,
            "generation_time_ms": 1,
        },
    )
    monkeypatch.setattr(inference, "_assemble_trace", lambda *a, **k: (None, {}))
    metadata = {}
    inference.extract_trace(
        Model([]),
        Tokenizer(),
        "q",
        TaskInfo("test", "0", "q"),
        "fake",
        "fake",
        backend="vllm",
        vllm_engine=object(),
        stop=["STOP"],
        metadata=metadata,
    )
    assert calls[0]["stop"] == ["STOP"]
    assert metadata["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "native,stop_reason,expected",
    [
        ("length", None, "length"),
        ("stop", None, "eos"),
        ("stop", "STOP", "stop"),
        ("abort", None, None),
    ],
)
def test_vllm_finish_reason(native, stop_reason, expected):
    output = SimpleNamespace(
        text="yes", token_ids=[1], finish_reason=native, stop_reason=stop_reason
    )
    engine = SimpleNamespace(
        generate=lambda *a: [SimpleNamespace(prompt_token_ids=[0], outputs=[output])]
    )
    result = inference.vllm_generate("q", engine=engine, sampling_params=object())[0]
    assert result["finish_reason"] == expected


def test_raw_trace_alignment():
    from manyagents.schemas.reasoning import TaskInfo

    tokenizer = Tokenizer()
    tokenizer.model_max_length = 20
    tokenizer.bos_token = None
    tokenizer.pad_token_id = 9
    trace, states = inference.extract_trace(
        Model([1, 2, 3, 4, 5]),
        tokenizer,
        "prompt",
        TaskInfo(dataset="test", task_id="0", prompt="prompt"),
        "fake",
        "fake",
        prompt_format="raw",
        stop=["STOP"],
        max_new_tokens=5,
    )
    assert trace.response_text == "yes\nanswer"
    assert trace.output_tokens == 3
    assert sum(step.token_count for step in trace.steps) == 3
    assert states["token_level"].shape[0] == 3


def test_raw_encode_and_greedy_options():
    class RecordingTokenizer(Tokenizer):
        bos_token = "<bos>"
        model_max_length = 6
        pad_token_id = 8

        def __call__(self, text, **kwargs):
            self.kwargs = kwargs
            return {
                "input_ids": torch.tensor([[0, 1, 2, 3, 4]]),
                "attention_mask": torch.ones(1, 5),
            }

    tokenizer = RecordingTokenizer()
    inputs = inference._generation_inputs(
        Model([]), tokenizer, "<bos>question", 3, "raw"
    )
    assert inputs["input_ids"].tolist() == [[2, 3, 4]]
    assert inputs["attention_mask"].shape[1] == 3
    assert tokenizer.kwargs["add_special_tokens"] is False
    options = inference._generation_options(tokenizer, 0.8, "raw", {"do_sample": False})
    assert options["do_sample"] is False
    assert "temperature" not in options
    assert options["pad_token_id"] == 8
    with pytest.raises(ValueError, match="max_gen_toks"):
        inference._generation_inputs(Model([]), tokenizer, "q", 6, "raw")


def test_raw_stop_inside_token():
    assert (
        inference.generate(
            Model([1, 6, 5]),
            Tokenizer(),
            "q",
            max_new_tokens=3,
            stop=["STOP"],
            prompt_format="raw",
        )
        == "yesx"
    )
