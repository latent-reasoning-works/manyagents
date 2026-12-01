"""Compare native HFLM with the bridge using cached models and datasets only."""

import argparse
import json
import os
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--num-fewshot", type=int)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from manyagents import inference
    from manyagents.lm_eval_bridge import ManyAgentsLM

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            dtype=args.dtype,
        )
        .to(args.device)
        .eval()
    )
    # Both paths use exactly the same weights, dtype, device, and tokenizer.
    # This also prevents the bridge's loader from accessing the network.
    original_get_model = inference.get_model
    inference.get_model = lambda *a, **k: (model, tokenizer, None)
    try:
        with tempfile.TemporaryDirectory(prefix="lm-eval-parity-") as directory:
            models = [
                HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1),
                ManyAgentsLM(
                    "hf",
                    {"model": args.model, "dtype": args.dtype},
                    output_dir=directory,
                ),
            ]
            results = [
                simple_evaluate(
                    model=lm,
                    tasks=[args.task],
                    limit=args.limit,
                    num_fewshot=args.num_fewshot,
                    apply_chat_template=args.apply_chat_template,
                    random_seed=0,
                    numpy_random_seed=0,
                    torch_random_seed=0,
                    fewshot_random_seed=0,
                    log_samples=True,
                    bootstrap_iters=0,
                )
                for lm in models
            ]
    finally:
        inference.get_model = original_get_model

    def samples(result):
        return {
            (task, s["doc_id"], s["filter"]): s
            for task, rows in result["samples"].items()
            for s in rows
        }

    native, bridge = map(samples, results)
    different = False
    print("| Task / document / filter | Same text | Native score | Bridge score |")
    print("| --- | --- | --- | --- |")
    for key in sorted(native.keys() | bridge.keys()):
        left, right = native.get(key), bridge.get(key)
        same = (
            left is not None and right is not None and left["resps"] == right["resps"]
        )
        scores = [
            {m: row.get(m) for m in row["metrics"]} if row else None
            for row in (left, right)
        ]
        different |= not same or scores[0] != scores[1]
        print(
            f"| {key} | {'yes' if same else 'no'} | {json.dumps(scores[0])} | {json.dumps(scores[1])} |"
        )
    return int(different)


if __name__ == "__main__":
    raise SystemExit(main())
