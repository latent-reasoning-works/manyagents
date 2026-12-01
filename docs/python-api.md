# Python API

Using manyagents from Python rather than the CLI. See the [README](../README.md) for
installation and the command-line quickstart.

## Where manyagents sits

Where it sits: manylatents (public) is the compute layer beside it, owning dimensionality reduction and geometric metrics; manyruns, the run harness above both, imports `manyagents.adapters` and `manyagents.agent_loop`, and like the Shop cluster launchers is private for now. Reach for manyagents to talk to models and manylatents to measure arrays.

## How it fits together

```
  CLI                                        API
  manyagents experiment=…                    run(["experiment=…"])
        │                                          │
        └───────────────────┬──────────────────────┘
                            ▼
                   experiment.py  run_experiment()
                            │
           ┌────────────────┴────────────────┐
           ▼                                 ▼
   prompt evaluation                  trace extraction
   ADAPTER_REGISTRY[k]().run()        ADAPTER_REGISTRY[k]().run(build_trace=True)
   metrics/extractor.py               inference.py   generate → segment → pool
   metrics/llm.py                     schemas/reasoning.py   ReasoningTrace, TraceStore
           │                                 │
           ▼                                 ▼
   results.json, summary.md           traces.jsonl + tensors/<id>.npz ──▶ manylatents
```

**Evaluation and trace extraction are separate workflows.** The 3×3 suite scores text descriptions of biological scenarios; `trace_extraction` runs GSM8K math. Nothing shipped measures hidden states while a model makes a biological recommendation.

## Adapters

11 classes behind 12 registry keys. Registration does not mean the dependency is
installed — a missing one surfaces as a failed `AdapterResult`, not an import error.

| key | class | runs |
|---|---|---|
| `claude` | `ClaudeAdapter` | Anthropic API (`claude-opus-5` default); text traces |
| `openai` | `OpenAIAdapter` | OpenAI-compatible Chat Completions (`gpt-4o` default) |
| `ollama` | `OllamaAdapter` | `OpenAIAdapter` pointed at a local Ollama server; no hidden states |
| `hf`, `local_llm` | `HFAdapter` | local transformers generation; hidden states |
| `vllm` | `VLLMAdapter` | vLLM generation; HF replay for hidden states (`vllm` + `traces`) |
| `manylatents` | `ManyLatentsAdapter` | in-process DR and geometric metrics (`traces`) |
| `biomni` | `BiomniAdapter` | in-process biomedical agent (`full`, Anthropic key) |
| `cellforge`, `kosmos` | `CellForgeAdapter`, `KosmosAdapter` | external local CLI installations |
| `mock` | `MockAdapter` | deterministic responses; no external service |
| `placeholder` | `PlaceholderAdapter` | development stub |

Built-in text adapters return a `pathlib.Path` at `raw_response`; the evaluator also accepts an inline string there. Compute adapters set `PRODUCES_TEXT_RESPONSE = False` and are rejected by the text-evaluation runner before dispatch. Response files can be overwritten by later calls; `results.json` is the durable record.

## Tool-calling loop

`manyagents.agent_loop.run_agent_loop(prompt, agent=..., tools=[...])` drives any adapter exposing `chat()` (OpenAI, Ollama, Claude) until it stops calling tools or hits `max_steps`. A `manyagents.tools.Tool` pairs a JSON Schema with a trusted sync or async callable; the returned `AgentResult` carries `answer`, the full `messages` transcript (pass it back as `history` to continue), `steps`, `stopped`, and the executed `tool_calls`. Tool bodies run with the caller's permissions.

## DR workflows

`manyagents.workflows.sequence.execute_sequence(workflow, dataset)` chains manylatents algorithms and records a `GVector` (β₀, β₁, participation ratio, local intrinsic dimension) after every step as a `TransformationTrajectory`. Needs `traces`; unavailable measurements have named outcomes, while fixed GVector numeric fields contain zero padding. Read through `gvector.metric_value(name)` to check validity; it raises for failed, unrequested, or unknown measurements.

## lm-eval generation bridge

`ManyAgentsLM` adapts a manyagents text adapter to lm-evaluation-harness 0.4.13.
Import it explicitly from `manyagents.lm_eval_bridge`. The core package does not
import lm-eval. A missing dependency raises an error naming `manyagents[lm-eval]`.

```python
from manyagents.lm_eval_bridge import run_lm_eval

summary = run_lm_eval(
    "hf",
    {"model": "Qwen/Qwen2.5-0.5B", "capture_hidden_states": True},
    tasks=["gsm8k"],
    output_dir="outputs/gsm8k",
    limit=5,
    seed=0,
)
```

`run_lm_eval` accepts `num_fewshot`, `include_path` for local task YAML files, and
`judge_metric`. The latter is `"metric,filter"` or a mapping from task names to
that string. Its default is each task's first per-sample metric and first filter
in lm-eval order. Every selected per-sample value must be exactly 0 or 1.
Missing values and fractional values raise errors; they are never rounded.
A filtered sample score applies to each repeat that contributed to that sample.

Native `EvaluationTracker` writes `lm_eval/<model>/results_<timestamp>.json` and
`samples_<task>_<timestamp>.jsonl`. `summary.json` contains a `tasks` mapping with
metric values, their reported standard errors, sample counts, and trace counts
`success`, `failure`, `unjudged`, and `traces_failed`. Unavailable values are null.
Sample counts count documents for the selected filter; trace counts include repeats.
The trace judge is `lm-eval:<task>:<metric>,<filter>`. Records without a matching
sample remain unjudged. A count mismatch raises before any traces are stored.
Invalid trace artifacts count as `traces_failed`; shared validation rejects
nonfinite tensors and tensors with fewer than two reasoning steps.
Use a fresh output directory for each evaluation.

The adapter receives the complete lm-eval context as its prompt.
If a task omits its token limit, the bridge uses configured `max_new_tokens`,
or 256 when that is absent. Explicit task `max_gen_toks` maps to `max_new_tokens`, and `temperature` overrides the adapter
setting. Stop strings truncate the scored response at the earliest occurrence.
Collected records preserve the raw response, adapter metadata, and artifact paths.
The trace retains the adapter's complete response and captured states; its judge
scores the stopped response after lm-eval filtering. Adapter errors raise with
the task and document identifier. Compute adapters are refused. Both likelihood
methods raise because API backends expose no log-likelihoods.
Calls work both from synchronous code and from an active event loop.

This installed lm-eval version does not discover third-party entry points and
has no `--plugins` option. Importing the bridge registers the `manyagents` model.
The module wrapper registers it before delegating to the native command-line
interface. Direct `lm-eval run --model manyagents` cannot discover it in this version.

On a laptop or compute node with the selected model available:

```bash
uv run --no-sync python -m manyagents.lm_eval_bridge run --model manyagents --model_args adapter=hf,model=Qwen/Qwen2.5-0.5B --tasks gsm8k --limit 5 --output_path outputs/native --log_samples
```

The module wrapper writes native outputs only. Use `run_lm_eval` or Hydra
`experiment=lm_eval` to also persist judged traces and the manyagents summary.
The bare Hydra experiment uses mock responses and a bundled local task. It checks
wiring only and is not a benchmark. Cluster launch and dashboards belong to Shop.


Text adapters accept task-config `stop`, a list of stop strings. The lm-eval
bridge forwards each request's `until` as `stop` and `max_gen_toks` as
`max_new_tokens`. HF checks only generated text and removes the stop string
before building a trace. A stop that starts inside a token removes that whole
token and its hidden state. Trace token counts use the kept generated tokens.
Without `stop`, generation retains its previous behavior.

OpenAI and Ollama's OpenAI-compatible interface receive the first four stop
strings. Anthropic receives the first 8191. Adapter metadata records
`stop_sequences_sent`, `stop_sequences_omitted`, and `stop_limit_exceeded`.
vLLM receives the stop list on both generation and trace paths.
`finish_reason` is `stop`, `length`, or `eos` when known, and `null` otherwise.
OpenAI's `stop` response does not distinguish a stop sequence from a natural end.

Bridge response records contain `raw_text`, `scored_text`, `adapter_stopped`,
and `bridge_truncated`. If the bridge must truncate a response, its trace is
stored with `success=None` and `judge="none"`. The task summary counts it as
`unjudged` with reason `bridge_truncated_response` in `unjudged_reasons`.

### lm-eval prompt and decoding parity

The bridge passes lm-eval's complete context with `prompt_format: raw` to HF and
vLLM. Neither adapter adds a system prompt or chat wrapper in this mode. Adapter
behavior outside the bridge is unchanged. A bridge `system_prompt` raises an
error: use lm-eval's `system_instruction` instead. `ManyAgentsLM` supports
`simple_evaluate(apply_chat_template=True)` with a local tokenizer. A tokenizer
without a chat template raises `ValueError` describing the missing chat template;
install an appropriate template on the tokenizer before requesting chat formatting.
The resulting formatted string still reaches the adapter as raw text.

Anthropic, OpenAI chat, and Ollama chat receive the context as one user message.
Their response records and summary use `prompt_format: chat_single_user`.
Their summary explicitly states that these numbers are not comparable with
completion-format lm-eval numbers. Saved native sample records include
`prompt_format` and `adapter_metadata` for each repeat.

HF raw mode follows HFLM's causal generation policy: 256 generated tokens by
default, normalized sampling options, tokenizer-default special tokens unless
the prompt already starts with its beginning-of-sequence token, and left
truncation to the model context limit minus the requested generation length.
Decoding skips special tokens, preserves whitespace, and cuts decoded stop
strings. Hidden states include only retained generated tokens. A stop inside a
token can leave a partial token in the scored text; that token's state is excluded.

Remaining differences: the bridge's loader defaults to bfloat16, while native
HFLM uses automatic dtype selection. Set dtype explicitly for comparison; actual
HF dtype is recorded in response metadata and the summary. The bridge processes
one request at a time; batching can change numerical results. The bridge supports
causal HF generation, not HFLM's seq2seq, mixed-precision autocast, or thinking-token
postprocessing options. It does not expose HFLM's explicit context-length or
beginning-of-sequence overrides. vLLM and remote providers have their own decoding
implementations; raw formatting alone does not certify identical decoding.

For a comparison on a laptop with a cached model and task, run:

```bash
uv run --no-sync python scripts/lm_eval_parity.py --model sshleifer/tiny-gpt2 --task gsm8k --limit 5
```

This offline script uses the same loaded weights, dtype, tokenizer, and device
for both paths. It prints each document's text equality and scores and exits
nonzero if either differs. `--apply-chat-template` tests chat formatting.

### Diffusion LMs

The `dllm` adapter decodes a masked diffusion language model through Transformers.
It uses the complete prompt verbatim and appends `max_new_tokens` mask tokens.
The default `confidence` sampler fills the most confident remaining positions
on each pass. It forbids the mask token as a prediction and preserves the prompt.
A converted autoregressive model uses `model_class=causal,shift=true` by default.
Use `model_class=masked,shift=false` for a masked model that predicts at the same
position. `model_class=auto` supports remote implementations that return logits.
Set `trust_remote_code=true` only when the checkpoint needs its custom code.

On a laptop or compute node with the model and GSM8K data available, replace
`<path>` and `<dir>` with the model path and a fresh output directory:

```bash
uv run --no-sync python -m manyagents.lm_eval_bridge run --model manyagents --model_args adapter=dllm,model=<path>,steps=8,max_new_tokens=256 --tasks gsm8k --log_samples --output_path <dir>
```

The command writes native lm-eval outputs. Use `run_lm_eval("dllm", config, ...)`
to also write `summary.json` and judged traces. Add `capture_hidden_states=True`
and select segmentation that yields at least two steps for shared trace validation.
A single final forward captures states after all masks are filled. With `shift=True`,
position i uses the state at i-1; otherwise it uses the state at i. The existing
segmentation, pooling, and trace assembly helpers process these states. Stops
truncate the response and exclude states at and after the stop token.

`steps` defaults to 8. `block_length=None` means one block. Otherwise,
`max_new_tokens` must be a multiple of `block_length`, and `steps` must be at least
the number of blocks. Each block gets `steps // blocks` passes. Unused remainder
steps are discarded. Trace `model.generation_config` records `steps`, `blocks`,
`forwards`, `shift`, and `sampler`; `forwards` excludes the final capture pass.
Adapter metadata also reports `mean_predictive_entropy`, the mean entropy of the
untempered distribution at each chosen position.

`temperature=0` uses argmax. Positive temperatures sample from softmax(logits / T),
using a Torch generator initialized by `seed=0`. `mask_token` defaults to the
tokenizer's mask token; supply an existing token string if it has none. `dtype`
defaults to bfloat16, as in `hf`. `forward_kwargs` goes to every forward call.
See `DiffusionLMAdapter` for all configuration defaults.

A custom `sampler="module:function"` is imported with the current directory on
Python's import path. Its signature is:

```python
def sample(model, tokenizer, input_ids, attention_mask, *, prompt_length,
           mask_id, max_new_tokens, steps, block_length, temperature, generator,
           forward_kwargs, **sampler_kwargs):
    # Return full-sequence token ids, optionally paired with an info dict.
    ...
```

The returned ids must have the input shape and preserve the prompt. Custom
samplers control their own shift behavior through `sampler_kwargs`. They can
report `forwards` in their info dict; an unavailable count is recorded as null.
Integer and Boolean command-line arguments retain their types, and a
`module:function` value remains a string. Use the Python API for dictionary
arguments such as `sampler_kwargs` and `forward_kwargs`.
