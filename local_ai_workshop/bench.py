"""Synthetic fixed-evidence evaluation. Never store prompts or responses in reports."""

from .workflows import build_tasks, score_task


def evaluate(server, cache=True):
    results = []
    offset = len(server.timings)
    for task in build_tasks():
        messages = [{"role": "user", "content": task["prompt"]}]
        first = server.chat(messages, task["max_tokens"], structured=True, cache=cache)
        second = None
        if "followup_prompt" in task:
            messages += [
                {"role": "assistant", "content": first},
                {"role": "user", "content": task["followup_prompt"]},
            ]
            second = server.chat(messages, task["max_tokens"], structured=True, cache=cache)
        score = score_task(task, first, second)
        results.append({"case": task["id"], **score})
    timings = server.timings[offset:]
    return dict(
        score=sum(t["score"] for t in results),
        maximum=sum(t["max_score"] for t in results),
        seconds=round(sum(t["seconds"] for t in timings), 3),
        calls=timings,
        cases=results,
    )


def benchmark(server, config):
    # Prime the loaded model separately. A cache-off pass requests fresh evaluation.
    server.chat(
        [dict(role="user", content='Return {"ready":true}')], 64, structured=True, cache=False
    )
    runs = [evaluate(server, cache=not config.no_cache) for _ in range(config.repeat)]
    return dict(
        suite="workflow-38-v1",
        load_seconds=server.load,
        warmup_seconds=server.timings[0]["seconds"],
        device=config.device,
        context=config.context,
        threads=config.threads,
        cache_requested=not config.no_cache,
        speculative=config.spec,
        draft_depth=config.depth if config.draft else None,
        runs=runs,
    )
