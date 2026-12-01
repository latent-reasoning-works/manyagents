"""Shared stop handling without importing model or provider dependencies."""


def truncate_stops(text, stop):
    """Return the text before the earliest nonempty stop and whether it was cut."""
    ends = [text.index(s) for s in (stop or []) if s and s in text]
    return (text[: min(ends)], True) if ends else (text, False)


def stop_metadata(stop, limit=None):
    """Describe the native prefix and any stops left to the bridge safety net."""
    stops = list(stop or [])
    sent = stops if limit is None else stops[:limit]
    return {
        "stop_sequences_sent": sent,
        "stop_sequences_omitted": stops[len(sent) :],
        "stop_limit_exceeded": len(sent) < len(stops),
    }


def normalize_finish_reason(reason):
    """Map backend termination labels to the common contract, or unavailable."""
    return (
        {
            "stop": "stop",
            "stop_sequence": "stop",
            "length": "length",
            "max_tokens": "length",
            "eos": "eos",
            "end_turn": "eos",
        }.get(reason)
        if isinstance(reason, str)
        else None
    )


def trim_token_ids(tokenizer, token_ids, stop):
    """Drop the token containing the first stop character and every later token.

    Decode with special tokens visible so EOS spellings can be task stops.
    Prefix decoding avoids assuming that encoding the answer recovers emitted ids.
    """
    ids = list(map(int, token_ids))
    text = tokenizer.decode(ids, skip_special_tokens=False)
    before, stopped = truncate_stops(text, stop)
    if not stopped:
        return ids, False
    keep = 0
    for end in range(1, len(ids) + 1):
        prefix = tokenizer.decode(ids[:end], skip_special_tokens=False)
        if len(prefix) > len(before) or not before.startswith(prefix):
            break
        keep = end
    return ids[:keep], True


def stopping_criteria(tokenizer, input_length, stop):
    """Build Transformers criteria scoped to generated tokens, excluding prompts."""
    from transformers import StoppingCriteria, StoppingCriteriaList
    import torch

    class GeneratedTextStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.tensor(
                [
                    truncate_stops(
                        tokenizer.decode(row[input_length:], skip_special_tokens=False),
                        stop,
                    )[1]
                    for row in input_ids
                ],
                device=input_ids.device,
                dtype=torch.bool,
            )

    return StoppingCriteriaList([GeneratedTextStop()])


def finish_generation(model, tokenizer, ids, stop, max_new_tokens):
    """Trim generated ids and identify the observed termination condition."""
    original = list(map(int, ids))
    kept, stopped = trim_token_ids(tokenizer, original, stop)
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    reason = (
        "stop"
        if stopped
        else "eos"
        if original and original[-1] in eos
        else "length"
        if len(original) >= max_new_tokens
        else None
    )
    return kept, reason
