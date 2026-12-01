"""Masked diffusion decoding for local Transformers models."""

import asyncio
import importlib
import math
from pathlib import Path
import sys
import time
import uuid

import numpy as np

from manyagents import inference
from manyagents.stopping import truncate_stops, trim_token_ids
from .base import AgentAdapter


def _blocks(length, steps, block_length):
    for name, value in (("max_new_tokens", length), ("steps", steps)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    block_length = length if block_length is None else block_length
    if type(block_length) is not int or block_length < 1:
        raise ValueError("block_length must be a positive integer")
    if length % block_length:
        raise ValueError("max_new_tokens must be a multiple of block_length")
    blocks = length // block_length
    if steps < blocks:
        raise ValueError("steps must be at least n_blocks")
    return block_length, blocks, steps // blocks


def confidence_decode(
    model,
    input_ids,
    attention_mask,
    *,
    prompt_length,
    mask_id,
    steps,
    block_length,
    shift,
    temperature,
    generator,
    forward_kwargs,
):
    """Fill masks in confidence order, without changing the input tensors.

    ``mean_predictive_entropy`` is the mean entropy of the untempered
    predictive distribution at each chosen position. ``forwards`` counts
    decoding calls only; floor division can leave unused steps across blocks.
    """
    import torch

    length = input_ids.shape[1] - prompt_length
    block_length, blocks, per_block = _blocks(length, steps, block_length)
    if not 1 <= prompt_length <= input_ids.shape[1]:
        raise ValueError("prompt_length must include at least one prompt token")
    if temperature < 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and nonnegative")
    current = input_ids.clone()
    entropy_sum, chosen_count, forwards = 0.0, 0, 0
    with torch.no_grad():
        for block in range(blocks):
            start = prompt_length + block * block_length
            end = start + block_length
            remaining = torch.zeros_like(current, dtype=torch.bool)
            remaining[:, start:end] = current[:, start:end] == mask_id
            for iteration in range(per_block):
                logits = model(
                    input_ids=current, attention_mask=attention_mask, **forward_kwargs
                ).logits.float()
                forwards += 1
                if shift:
                    logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
                logits[..., mask_id] = -torch.inf
                probabilities = logits.softmax(-1)
                if temperature == 0:
                    confidence, predictions = probabilities.max(-1)
                else:
                    sampling = (logits / temperature).softmax(-1)
                    predictions = torch.multinomial(
                        sampling.reshape(-1, sampling.shape[-1]),
                        1,
                        generator=generator,
                    ).reshape(current.shape)
                    confidence = probabilities.gather(
                        -1, predictions.unsqueeze(-1)
                    ).squeeze(-1)
                entropy = -(
                    probabilities
                    * probabilities.clamp_min(
                        torch.finfo(probabilities.dtype).tiny
                    ).log()
                ).sum(-1)
                for row in range(len(current)):
                    candidates = remaining[row].nonzero().flatten()
                    number = math.ceil(len(candidates) / (per_block - iteration))
                    chosen = candidates[
                        confidence[row, candidates].argsort(descending=True)[:number]
                    ]
                    current[row, chosen] = predictions[row, chosen]
                    remaining[row, chosen] = False
                    entropy_sum += entropy[row, chosen].sum().item()
                    chosen_count += len(chosen)
    return current, dict(
        forwards=forwards,
        steps=steps,
        blocks=blocks,
        mean_predictive_entropy=entropy_sum / max(chosen_count, 1),
    )


class DiffusionLMAdapter(AgentAdapter):
    """Decode a masked diffusion LM with a fixed generation length.

    Task configuration:
        prompt: Required full prompt, used verbatim without chat formatting.
        model: Required HF id or local path; resolved by resolve_model_path.
        model_class: causal (default), masked, or auto Transformers loader.
        trust_remote_code: False by default; passed to both loaders.
        dtype: None defaults to bfloat16, as in hf; accepts a Torch dtype/name.
        mask_token: Token string; None uses tokenizer.mask_token, or fails.
        max_new_tokens: Number of appended masks, default 256.
        steps: Denoising budget, default 8.
        block_length: None means one block; must divide max_new_tokens.
            Each block gets steps // n_blocks passes; steps >= n_blocks.
        shift: True uses position i-1 to predict token i.
        temperature: 0.0 means argmax; positive values sample softmax(logits/T).
        seed: Torch sampling generator seed, default 0.
        sampler: confidence (default), or an importable module:function.
        sampler_kwargs: Extra custom sampler arguments, default {}.
        forward_kwargs: Extra arguments for every model forward, default {}.
        stop: Stop strings, default None; truncate after decoding.
        capture_hidden_states: False; save final-sequence states and a trace.
        build_trace: False; also enables final hidden-state capture.
        layers: None captures all layers; otherwise selected layer indices.
        segmentation: delimiter by default; also tags, velocity, or hybrid.
        step_delimiter: Newline by default for delimiter segmentation.

    Custom samplers receive (model, tokenizer, input_ids, attention_mask),
    plus keyword arguments prompt_length, mask_id, max_new_tokens, steps,
    block_length, temperature, generator, forward_kwargs and sampler_kwargs.
    They return full-sequence ids or (ids, info_dict). Forward counts exclude
    the additional capture pass. Trace metadata is in model.generation_config.
    """

    PRODUCES_TEXT_RESPONSE = True

    def __init__(self, device_map="auto"):
        super().__init__("dllm")
        self.device_map = device_map
        self._models = {}

    def _get_model(self, path, config):
        import torch
        from transformers import (
            AutoModel,
            AutoModelForCausalLM,
            AutoModelForMaskedLM,
            AutoTokenizer,
        )

        kind = config.get("model_class", "causal")
        loaders = {
            "causal": AutoModelForCausalLM,
            "masked": AutoModelForMaskedLM,
            "auto": AutoModel,
        }
        if kind not in loaders:
            raise ValueError("model_class must be causal, masked, or auto")
        dtype = config.get("dtype") or torch.bfloat16
        if isinstance(dtype, str) and dtype != "auto":
            dtype = getattr(torch, dtype.removeprefix("torch."))
        trust = config.get("trust_remote_code", False)
        key = (path, kind, str(dtype), trust, str(self.device_map))
        if key not in self._models:
            tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
            model = (
                loaders[kind]
                .from_pretrained(
                    path,
                    trust_remote_code=trust,
                    torch_dtype=dtype,
                    device_map=self.device_map,
                )
                .eval()
            )
            self._models[key] = model, tokenizer
        return self._models[key]

    def _infer(self, config, path):
        import torch

        length, steps = config.get("max_new_tokens", 256), config.get("steps", 8)
        block_length = config.get("block_length")
        _, blocks, _ = _blocks(length, steps, block_length)
        temperature, shift = config.get("temperature", 0.0), config.get("shift", True)
        if temperature < 0 or not math.isfinite(temperature):
            raise ValueError("temperature must be finite and nonnegative")
        model, tokenizer = self._get_model(path, config)
        mask_token = config.get("mask_token") or tokenizer.mask_token
        if mask_token is None or mask_token not in tokenizer.get_vocab():
            raise ValueError("mask_token must name an existing tokenizer token")
        mask_id = tokenizer.convert_tokens_to_ids(mask_token)
        encoded = tokenizer(
            config["prompt"], return_tensors="pt", add_special_tokens=False
        )
        prompt = encoded["input_ids"].to(model.device)
        prompt_length = prompt.shape[1]
        if prompt_length == 0:
            raise ValueError("prompt must encode to at least one token")
        ids = torch.cat([prompt, prompt.new_full((1, length), mask_id)], dim=1)
        attention_mask = torch.cat(
            [
                encoded["attention_mask"].to(model.device),
                torch.ones_like(ids[:, prompt_length:]),
            ],
            dim=1,
        )
        generator = torch.Generator(device=model.device).manual_seed(
            config.get("seed", 0)
        )
        forward_kwargs = dict(config.get("forward_kwargs") or {})
        sampler = config.get("sampler", "confidence")
        arguments = dict(
            prompt_length=prompt_length,
            mask_id=mask_id,
            steps=steps,
            block_length=block_length,
            temperature=temperature,
            generator=generator,
            forward_kwargs=forward_kwargs,
        )
        start = time.monotonic()
        with torch.no_grad():
            if sampler == "confidence":
                decoded, info = confidence_decode(
                    model, ids, attention_mask, shift=shift, **arguments
                )
            else:
                module, separator, function = sampler.partition(":")
                if not separator or not module or not function:
                    raise ValueError("sampler must be confidence or module:function")
                cwd = str(Path.cwd())
                if cwd not in sys.path:
                    sys.path.insert(0, cwd)
                fn = getattr(importlib.import_module(module), function)
                result = fn(
                    model,
                    tokenizer,
                    ids.clone(),
                    attention_mask,
                    max_new_tokens=length,
                    **arguments,
                    **(config.get("sampler_kwargs") or {}),
                )
                decoded, info = result if isinstance(result, tuple) else (result, {})
                if not isinstance(info, dict):
                    raise ValueError("custom sampler info must be a dict")
            if not isinstance(decoded, torch.Tensor) or decoded.shape != ids.shape:
                raise ValueError(
                    f"sampler returned wrong shape; expected {tuple(ids.shape)}"
                )
            if decoded.dtype != ids.dtype:
                raise ValueError(
                    "sampler must return integer token ids with input dtype"
                )
            if not torch.equal(decoded[:, :prompt_length].to(prompt.device), prompt):
                raise ValueError("sampler changed the prompt tokens")
            decoded = decoded.to(model.device)
            completion = decoded[0, prompt_length:].tolist()
            stop = config.get("stop") or []
            stop = [stop] if isinstance(stop, str) else list(stop)
            text, stopped = truncate_stops(
                tokenizer.decode(completion, skip_special_tokens=True), stop
            )
            kept, _ = trim_token_ids(tokenizer, completion, stop)
            metadata = dict(
                info,
                steps=steps,
                blocks=blocks,
                forwards=info.get("forwards"),
                shift=shift,
                sampler=sampler,
                dtype=str(model.dtype),
                finish_reason="stop" if stopped else "length",
                output_tokens=len(kept),
            )
            trace, states = None, None
            if config.get("capture_hidden_states") or config.get("build_trace"):
                from manyagents.schemas.reasoning import TaskInfo, ModelBackend

                outputs = model(
                    input_ids=decoded,
                    attention_mask=attention_mask,
                    **{**forward_kwargs, "output_hidden_states": True},
                )
                hidden = outputs.hidden_states
                layers = config.get("layers")
                indices = (
                    [i % len(hidden) for i in layers]
                    if layers is not None
                    else list(range(len(hidden)))
                )
                offset = prompt_length - int(shift)
                token_states = (
                    torch.stack(
                        [hidden[i][0, offset : offset + len(kept)] for i in indices],
                        dim=1,
                    )
                    .cpu()
                    .float()
                    .numpy()
                )
                gen = dict(
                    text=text,
                    token_hidden_states=token_states,
                    input_length=prompt_length,
                    n_new_tokens=len(kept),
                    completion_token_ids=kept,
                    stop_requested=True,
                    generation_time_ms=int((time.monotonic() - start) * 1000),
                    layers_captured=indices,
                )
                task = TaskInfo(
                    dataset=config.get("dataset", "unknown"),
                    task_id=config.get("task_id", uuid.uuid4().hex[:8]),
                    prompt=config["prompt"],
                    expected_answer=config.get("expected_answer"),
                    domain=config.get("domain"),
                    logic_type=config.get("logic_type"),
                )
                trace, states = inference._assemble_trace(
                    gen,
                    tokenizer,
                    task,
                    model_name=config["model"],
                    model_path=path,
                    gen_config={
                        **metadata,
                        "max_new_tokens": length,
                        "temperature": temperature,
                        "seed": config.get("seed", 0),
                        "block_length": block_length,
                        "stop": stop,
                    },
                    trace_backend=ModelBackend.LOCAL,
                    segmentation=config.get("segmentation", "delimiter"),
                    step_delimiter=config.get("step_delimiter", "\n"),
                )
        return text, trace, states, metadata

    async def run(self, task_config, input_files, input_data=None):
        """Decode in a worker thread and save standard adapter artifacts."""
        for required in ("prompt", "model"):
            if required not in task_config:
                return self.error_response(
                    f"DiffusionLMAdapter requires '{required}'",
                    error_type=f"missing_{required}",
                )
        try:
            path = inference.resolve_model_path(
                task_config["model"], task_config.get("available_models")
            )
            start = time.monotonic()
            text, trace, states, metadata = await asyncio.to_thread(
                self._infer, task_config, path
            )
            suffix = uuid.uuid4().hex[:8]
            files = self.save_response(text, f"response_{suffix}.txt")
            if states is not None:
                files["hidden_states"] = self.output_dir / f"hidden_states_{suffix}.npz"
                np.savez_compressed(files["hidden_states"], **states)
            if trace is not None:
                files["trace"] = self.save_text_output(
                    trace.to_json(), f"trace_{suffix}.json"
                )
            return self.success_response(
                summary=f"Diffusion inference completed. Response: {text[:100]}",
                output_files=files,
                metadata={
                    **metadata,
                    "model": task_config["model"],
                    "model_path": path,
                    "response_time": time.monotonic() - start,
                    "max_new_tokens": task_config.get("max_new_tokens", 256),
                    "temperature": task_config.get("temperature", 0.0),
                    "captured_hidden_states": states is not None,
                    "built_trace": trace is not None,
                },
            )
        except Exception as exc:
            return self.error_response(
                f"Diffusion inference failed: {exc}",
                error_type="import_error"
                if isinstance(exc, ImportError)
                else "inference_error",
                details=str(exc),
            )

    def unload_model(self):
        """Release this adapter's cached models."""
        self._models.clear()
