"""Offline CPU coverage for diffusion decoding and lm-eval wiring."""

import asyncio
import json
import math
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    BertConfig,
    BertForMaskedLM,
    PreTrainedTokenizerFast,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from manyagents.adapters import ADAPTER_REGISTRY
from manyagents.adapters.dllm_adapter import DiffusionLMAdapter, confidence_decode


@pytest.fixture(autouse=True)
def cpu_offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def tiny():
    vocab = {
        "[UNK]": 0,
        "[MASK]": 1,
        "[PAD]": 2,
        "question": 3,
        "yes": 4,
        "no": 5,
        "STOP": 6,
        "tail": 7,
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        mask_token="[MASK]",
        pad_token="[PAD]",
    )
    torch.manual_seed(10)
    model = GPT2LMHeadModel(
        GPT2Config(
            n_layer=2, n_head=2, n_embd=32, vocab_size=len(vocab), n_positions=512
        )
    ).eval()
    return model, tokenizer


def decode(model, **kwargs):
    ids = torch.tensor([[3, 1, 4, 1, 1, 1, 1], [4, 3, 5, 1, 1, 1, 1]])
    args = dict(
        prompt_length=3,
        mask_id=1,
        steps=4,
        block_length=None,
        shift=True,
        temperature=0.0,
        generator=torch.Generator().manual_seed(0),
        forward_kwargs={},
    )
    args.update(kwargs)
    return confidence_decode(model, ids, torch.ones_like(ids), **args)


def test_reference_parity(tiny):
    model, _ = tiny
    ids = torch.tensor([[3, 1, 4, 1, 1, 1, 1], [4, 3, 5, 1, 1, 1, 1]])
    current = ids.clone()
    remaining = torch.zeros_like(ids, dtype=torch.bool)
    remaining[:, 3:] = True
    with torch.no_grad():
        for iteration in range(4):
            logits = model(
                input_ids=current, attention_mask=torch.ones_like(ids)
            ).logits.float()
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            logits[..., 1] = -torch.inf
            probabilities = logits.softmax(-1)
            confidence, predictions = probabilities.max(-1)
            for row in range(len(ids)):
                candidates = remaining[row].nonzero().flatten()
                number = math.ceil(len(candidates) / (4 - iteration))
                chosen = candidates[
                    confidence[row, candidates].argsort(descending=True)[:number]
                ]
                current[row, chosen] = predictions[row, chosen]
                remaining[row, chosen] = False
    actual, info = decode(model)
    assert torch.equal(actual, current)
    assert torch.equal(actual[:, :3], ids[:, :3])
    assert not (actual[:, 3:] == 1).any()
    assert info["forwards"] == info["steps"] == 4
    assert info["blocks"] == 1
    assert math.isfinite(info["mean_predictive_entropy"])


def test_blocks(tiny):
    snapshots = []
    model, _ = tiny

    def record(module, args, kwargs):
        snapshots.append(kwargs["input_ids"].clone())

    hook = model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        ids, info = decode(model, block_length=2, steps=5)
    finally:
        hook.remove()
    assert info["forwards"] == 4
    assert info["blocks"] == 2
    assert all((s[:, 5:] == 1).all() for s in snapshots[:3])
    assert not (snapshots[2][:, 3:5] == 1).any()
    assert not (ids[:, 3:] == 1).any()


def test_shift():
    class PositionModel:
        def __call__(self, input_ids, **kwargs):
            logits = torch.full((*input_ids.shape, 10), -20.0)
            for pos in range(input_ids.shape[1]):
                logits[:, pos, pos + 2] = 20
            return SimpleNamespace(logits=logits)

    shifted, _ = decode(PositionModel(), shift=True)
    unshifted, _ = decode(PositionModel(), shift=False)
    assert shifted[0, 3:].tolist() == [4, 5, 6, 7]
    assert unshifted[0, 3:].tolist() == [5, 6, 7, 8]


def test_seeded_sampling(tiny):
    first, _ = decode(tiny[0], temperature=0.8)
    second, _ = decode(tiny[0], temperature=0.8)
    assert torch.equal(first, second)


@pytest.fixture
def adapter(tiny, tmp_path, monkeypatch):
    instance = DiffusionLMAdapter(device_map="cpu")
    instance._output_dir = tmp_path / "responses"
    monkeypatch.setattr(instance, "_get_model", lambda *args: tiny)
    return instance


def run(adapter, **config):
    return asyncio.run(
        adapter.run(
            dict(
                prompt="question",
                model="local/tiny",
                max_new_tokens=4,
                steps=4,
                **config,
            ),
            {},
        )
    )


def custom_module(tmp_path, monkeypatch, body):
    (tmp_path / "local_sampler.py").write_text(body)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, "local_sampler", raising=False)
    # Ensure the adapter must add the working directory itself.
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(tmp_path)])
    return "local_sampler:sample"


def test_custom_sampler(adapter, tiny, tmp_path, monkeypatch):
    sampler = custom_module(
        tmp_path,
        monkeypatch,
        """
received = None
def sample(model, tokenizer, input_ids, attention_mask, **kwargs):
    global received
    received = (model, tokenizer, input_ids.clone(), attention_mask, kwargs)
    input_ids[:, kwargs["prompt_length"]:] = 4
    return input_ids, {"forwards": 0}
""",
    )
    result = run(
        adapter,
        sampler=sampler,
        sampler_kwargs={"extra": 17},
        forward_kwargs={"use_cache": False},
    )
    assert result["success"], result
    received = sys.modules["local_sampler"].received
    assert received[0] is tiny[0] and received[1] is tiny[1]
    args = received[-1]
    assert set(args) == {
        "prompt_length",
        "mask_id",
        "max_new_tokens",
        "steps",
        "block_length",
        "temperature",
        "generator",
        "forward_kwargs",
        "extra",
    }
    assert args["max_new_tokens"] == args["steps"] == 4
    assert args["prompt_length"] == args["mask_id"] == 1
    assert args["extra"] == 17
    assert args["forward_kwargs"] == {"use_cache": False}
    assert args["generator"].initial_seed() == 0


@pytest.mark.parametrize(
    "body,message",
    [
        ("return input_ids[:, :-1]", "shape"),
        ("input_ids[:, 0] = 4; return input_ids", "prompt"),
    ],
)
def test_custom_invalid(adapter, tmp_path, monkeypatch, body, message):
    sampler = custom_module(
        tmp_path,
        monkeypatch,
        "def sample(model, tokenizer, input_ids, attention_mask, **kwargs):\n    "
        + body
        + "\n",
    )
    result = run(adapter, sampler=sampler)
    assert not result["success"]
    assert message in result["summary"]


def test_missing_mask(adapter, tiny):
    tiny[1].mask_token = None
    result = run(adapter)
    assert not result["success"] and "mask_token" in result["summary"]
    assert run(adapter, mask_token="[MASK]")["success"]


def test_stop(adapter, tmp_path, monkeypatch):
    sampler = custom_module(
        tmp_path,
        monkeypatch,
        """
import torch
def sample(model, tokenizer, input_ids, attention_mask, **kwargs):
    input_ids[:, kwargs["prompt_length"]:] = torch.tensor([4, 6, 7, 7])
    return input_ids
""",
    )
    result = run(adapter, sampler=sampler, stop=["STOP"])
    assert result["success"], result
    assert result["output_files"]["raw_response"].read_text() == "yes "
    assert result["metadata"]["finish_reason"] == "stop"


@pytest.fixture
def masked_path(tmp_path, tiny):
    model = BertForMaskedLM(
        BertConfig(
            num_hidden_layers=2,
            num_attention_heads=2,
            hidden_size=32,
            intermediate_size=40,
            vocab_size=8,
            max_position_embeddings=512,
        )
    ).eval()
    with torch.no_grad():
        model.cls.predictions.bias[4] = 100
    path = tmp_path / "tiny_masked"
    model.save_pretrained(path)
    tiny[1].save_pretrained(path)
    return path


@pytest.mark.parametrize("shift", [True, False])
def test_capture(masked_path, tmp_path, shift):
    from manyagents.experiment import _load_validated_trace

    instance = DiffusionLMAdapter(device_map="cpu")
    instance._output_dir = tmp_path / "captured"
    config = dict(
        prompt="question",
        model=str(masked_path),
        model_class="masked",
        dtype="float32",
        max_new_tokens=4,
        steps=2,
        shift=shift,
        capture_hidden_states=True,
        layers=[-1],
        step_delimiter=" ",
        forward_kwargs={"output_attentions": False},
    )
    result = asyncio.run(instance.run(config, {}))
    assert result["success"], result
    trace, states = _load_validated_trace(result["output_files"], config)
    assert states["token_level"].shape == (4, 1, 32)
    assert len(trace.steps) == 4
    for key in ("steps", "blocks", "forwards", "shift", "sampler"):
        assert trace.model.generation_config[key] == result["metadata"][key]
    model, tokenizer = instance._get_model(str(masked_path), config)
    ids = torch.tensor([[3, 4, 4, 4, 4]])
    with torch.no_grad():
        hidden = model(ids, output_hidden_states=True).hidden_states[-1]
    offset = 1 - int(shift)
    np.testing.assert_allclose(
        states["token_level"][:, 0], hidden[0, offset : offset + 4].numpy(), atol=0.002
    )


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"block_length": 2, "steps": 1}, "steps.*n_blocks"),
        ({"block_length": 3}, "multiple.*block_length"),
        ({"steps": 0}, "steps.*positive"),
    ],
)
def test_invalid_schedule(tiny, kwargs, message):
    with pytest.raises(ValueError, match=message):
        decode(tiny[0], **kwargs)


def test_bridge_types(tmp_path, monkeypatch):
    from manyagents.lm_eval_bridge import ManyAgentsLM
    from lm_eval.api.instance import Instance

    calls = []
    from manyagents.adapters import MockAdapter

    class Recording(MockAdapter):
        async def run(self, config, files):
            calls.append(config)
            return await super().run({**config, "response": "yes", "delay": 0}, files)

    monkeypatch.setitem(ADAPTER_REGISTRY, "recording", Recording)
    lm = ManyAgentsLM.create_from_arg_string(
        "adapter=recording,steps=8,max_new_tokens=16,shift=false,trust_remote_code=true,sampler=local_sampler:sample",
        {"output_dir": str(tmp_path)},
    )
    lm.generate_until(
        [Instance("generate_until", {}, ("question", {}), 0, ("tiny", 0, 1))]
    )
    assert type(calls[0]["steps"]) is int and calls[0]["steps"] == 8
    assert calls[0]["shift"] is False
    assert calls[0]["trust_remote_code"] is True
    assert calls[0]["sampler"] == "local_sampler:sample"
    assert type(calls[0]["max_new_tokens"]) is int
    assert calls[0]["max_new_tokens"] == 16


def test_lm_eval(masked_path, tmp_path):
    from manyagents.lm_eval_bridge import run_lm_eval
    from manyagents.schemas.reasoning import TraceStore

    out = tmp_path / "eval"
    summary = run_lm_eval(
        "dllm",
        dict(
            model=str(masked_path),
            model_class="masked",
            dtype="float32",
            steps=2,
            capture_hidden_states=True,
            step_delimiter=" ",
        ),
        tasks=["manyagents_wiring"],
        output_dir=out,
        include_path=str(
            Path(__file__).parents[1] / "manyagents/configs/lm_eval_tasks"
        ),
    )
    assert list(out.glob("lm_eval/*/results_*.json"))
    assert list(out.glob("lm_eval/*/samples_*.jsonl"))
    assert json.loads((out / "summary.json").read_text()) == summary
    traces = list(TraceStore(out / "traces", mode="r"))
    assert traces and all(t.success is not None and t.has_tensors for t in traces)
    assert summary["tasks"]["manyagents_wiring"]["traces_failed"] == 0


def test_causal_loader(tiny, tmp_path):
    model, tokenizer = tiny
    path = tmp_path / "tiny_causal"
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    instance = DiffusionLMAdapter(device_map="cpu")
    instance._output_dir = tmp_path / "causal_output"
    result = asyncio.run(
        instance.run(
            dict(
                prompt="question",
                model=str(path),
                dtype="float32",
                max_new_tokens=4,
                steps=2,
            ),
            {},
        )
    )
    assert ADAPTER_REGISTRY["dllm"] is DiffusionLMAdapter
    assert result["success"], result
    assert result["metadata"]["forwards"] == 2


@pytest.mark.parametrize(
    "config,message",
    [
        ({"steps": 1, "block_length": 2}, "n_blocks"),
        ({"block_length": 3}, "multiple"),
    ],
)
def test_adapter_invalid_schedule(adapter, config, message):
    result = asyncio.run(
        adapter.run(
            dict(prompt="question", model="local/tiny", max_new_tokens=4, **config), {}
        )
    )
    assert not result["success"]
    assert message in result["summary"]
