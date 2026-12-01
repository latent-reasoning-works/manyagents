"""Execute documented commands through Hydra, with real mock responses and scoring."""

import json
from pathlib import Path
import shlex
import sys

import pytest

from manyagents import experiment
from manyagents.adapters import ADAPTER_REGISTRY, MockAdapter
from manyagents.main import main
from manyagents.utils.logger import NullLogger


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """Keep Hydra, dispatch, scoring and persistence real; isolate all outputs."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    completed = []
    calls = []
    run_experiment = experiment.run_experiment

    class RecordingMock(MockAdapter):
        async def run(self, task_config, input_files):
            calls.append(dict(task_config))
            return await super().run({**task_config, "delay": 0}, input_files)

    class RecordingHF(RecordingMock):
        async def run(self, task_config, input_files):
            from manyagents.inference import resolve_model_path

            # Keep the shipped HF configuration contract, without loading weights.
            assert task_config["max_new_tokens"] > 0
            resolve_model_path(task_config["model"], task_config["available_models"])
            return await super().run(task_config, input_files)

    for name in ("hf", "local_llm"):
        monkeypatch.setitem(ADAPTER_REGISTRY, name, RecordingHF)
    for name in ("mock", "claude", "openai"):
        monkeypatch.setitem(ADAPTER_REGISTRY, name, RecordingMock)

    async def record(cfg):
        result = await run_experiment(cfg)
        saved = json.loads((Path(cfg.output_dir) / "results.json").read_text())
        assert saved == json.loads(json.dumps(result, default=str))
        assert (Path(cfg.output_dir) / "summary.md").is_file()
        completed.append(saved)
        return result

    monkeypatch.setattr(experiment, "run_experiment", record)
    # Never contact W&B, even while testing currently broken opt-in defaults.
    monkeypatch.setattr(experiment, "ExperimentLogger", lambda **kwargs: NullLogger())

    def invoke(command):
        args = shlex.split(command)

        if "--multirun" in args:
            args += ["hydra.sweep.dir=sweep"]
        monkeypatch.setattr(sys, "argv", args)
        main()
        return completed, calls

    return invoke


def assert_evaluations(result, agent, prompt_count):
    assert set(result["results"]) == {agent}
    responses = result["results"][agent]
    assert len(responses) == prompt_count
    assert set(responses) == set(result["prompts"])
    for response in responses.values():
        assert response["success"] is True
        assert response["raw_response"].strip()
        assert set(response["extracted_methods"]) == {"leiden", "umap", "pca"}
        assert response["metadata"]["mock"] is True
    metrics = result["metrics"][agent]
    assert metrics["prompts_evaluated"] == prompt_count
    assert metrics["prompts_failed"] == 0
    assert metrics["jaccard_similarity_across_prompts"] == 1.0
    assert metrics["clustering_for_all_rate"] == 1.0


def test_bare_cli_lists_available_experiments(cli, tmp_path):
    available = sorted(
        path.stem for path in (ROOT / "manyagents/configs/experiment").glob("*.yaml")
    )
    with pytest.raises(SystemExit) as exc:
        cli("manyagents")
    assert exc.value.code == (
        "No experiment selected. Run: manyagents experiment=<name>. Available: "
        + ", ".join(available)
    )
    assert not list(tmp_path.rglob("results.json"))


@pytest.mark.parametrize("document", ["README.md", "CLAUDE.md"])
def test_documented_sweep_executes_all_jobs(
    document, cli, tmp_path, documented_example
):
    if (
        document == "CLAUDE.md"
        and not (ROOT / ".git").exists()
        and not (ROOT / document).exists()
    ):
        pytest.skip("Repository-only agent instructions are not part of the sdist")
    command = documented_example(
        (ROOT / document).read_text(), "evaluation-sweep", "bash"
    )
    completed, calls = cli(command)
    assert len(completed) == 3
    assert len(calls) == 12
    for result, agent in zip(completed, ["claude", "openai", "local_llm"], strict=True):
        assert_evaluations(result, agent, 4)
        assert result["metrics"][agent]["ground_truth_match_rate"] == 0.25
    assert len(list((tmp_path / "sweep").glob("*/results.json"))) == 3


@pytest.mark.parametrize(
    "selection,prompt_count,match_rate",
    [
        ("experiment=test_wandb", 2, 0.5),
        ("experiment=geometric_reasoning 'active_agents=[mock]'", 9, 1 / 3),
    ],
)
def test_mock_quickstarts_execute_and_score(selection, prompt_count, match_rate, cli):
    completed, calls = cli(f"manyagents {selection}")
    assert len(completed) == 1
    assert len(calls) == prompt_count
    assert_evaluations(completed[0], "mock", prompt_count)
    assert completed[0]["metrics"]["mock"]["ground_truth_match_rate"] == pytest.approx(
        match_rate
    )


@pytest.mark.parametrize(
    "name,jobs",
    [
        ("geometric_reasoning", 1),
        ("invariance_full", 1),
        ("invariance_golden", 1),
        ("invariance_compare_models", 1),
        ("reasoning_baseline", 1),
        ("baseline_sweep", 36),
        ("llm_reasoning_sweep", 4),
    ],
)
def test_shipped_default_invocation_completes(name, jobs, cli):
    # No replacement agent group, active_agents, model or W&B overrides.
    # Hydra's configured MULTIRUN mode is exercised for both shipped sweeps.
    completed, calls = cli(f"manyagents experiment={name}")
    assert len(completed) == jobs
    expected_calls = 0
    for result in completed:
        assert set(result["results"]) == set(result["config"]["active_agents"])
        for responses in result["results"].values():
            assert set(responses) == set(result["prompts"])
            assert all(response["success"] for response in responses.values()), (
                responses
            )
            expected_calls += len(responses)
        assert all(m["prompts_failed"] == 0 for m in result["metrics"].values())
    assert len(calls) == expected_calls


def test_lm_eval_default_invocation(monkeypatch, tmp_path):
    pytest.importorskip("lm_eval", reason="requires manyagents[lm-eval]")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["manyagents", "experiment=lm_eval", "output_dir=run"]
    )
    main()
    summary = json.loads((tmp_path / "run/summary.json").read_text())
    assert summary["tasks"]["manyagents_wiring"]["samples"] == 2
    assert (
        summary["tasks"]["manyagents_wiring"]["metrics"]["exact_match,none"]["value"]
        == 0
    )
    assert list((tmp_path / "run/lm_eval").glob("*/results_*.json"))


def test_lm_eval_hf_capture_override(monkeypatch, tmp_path):
    pytest.importorskip("lm_eval", reason="requires manyagents[lm-eval]")
    monkeypatch.chdir(tmp_path)
    calls = []

    class LocalHF(MockAdapter):
        async def run(self, task_config, input_files):
            calls.append(task_config)
            return await super().run({**task_config, "delay": 0}, input_files)

    monkeypatch.setitem(ADAPTER_REGISTRY, "hf", LocalHF)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manyagents",
            "experiment=lm_eval",
            "agent=hf",
            "agent.config.model=Qwen/Qwen2.5-0.5B",
            "agent.config.capture_hidden_states=true",
            "lm_eval.limit=1",
            "output_dir=run",
        ],
    )
    main()
    assert len(calls) == 1
    assert calls[0]["capture_hidden_states"] is True
    assert calls[0]["model"] == "Qwen/Qwen2.5-0.5B"
