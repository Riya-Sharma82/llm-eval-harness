from .database import SessionLocal
from .models import Run


def percentile(values, pct):
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * pct / 100
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarize_run(run_id, session=None) -> dict:
    own = session is None
    session = session or SessionLocal()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise ValueError(f"run {run_id} not found")
        results = run.results
        n = len(results)
        latencies = [r.latency_ms for r in results if not r.error]
        return {
            "run_id": run.id,
            "dataset": run.dataset_name,
            "model": run.model,
            "scorers": run.scorers.split(",") if run.scorers else [],
            "items": n,
            "errors": sum(1 for r in results if r.error),
            "accuracy": round(sum(r.passed for r in results) / n, 4) if n else 0.0,
            "avg_score": round(sum(r.aggregate_score for r in results) / n, 4) if n else 0.0,
            "latency_ms": {"p50": round(percentile(latencies, 50), 1),
                           "p95": round(percentile(latencies, 95), 1)},
            "tokens": {"prompt": sum(r.prompt_tokens for r in results),
                       "completion": sum(r.completion_tokens for r in results)},
            "cost_usd": round(sum(r.cost_usd for r in results), 6),
            "cached": sum(r.cached for r in results),
            "per_scorer_accuracy": _per_scorer(results),
        }
    finally:
        if own:
            session.close()


def _per_scorer(results):
    names = {name for r in results for name in (r.scores or {})}
    out = {}
    for name in sorted(names):
        vals = [r.scores[name] for r in results if r.scores and name in r.scores]
        out[name] = round(sum(1 for v in vals if v["passed"]) / len(vals), 4) if vals else 0.0
    return out


def compare_runs(baseline_id, candidate_id, score_drop_threshold=0.05, session=None) -> dict:
    """Line up results by dataset item and flag anything that got worse.

    This is the part that answers "did my prompt change break something?"
    """
    own = session is None
    session = session or SessionLocal()
    try:
        base = session.get(Run, baseline_id)
        cand = session.get(Run, candidate_id)
        if base is None or cand is None:
            raise ValueError("run not found")

        base_by_item = {r.item_id: r for r in base.results}
        regressions, improvements = [], []
        for cr in cand.results:
            br = base_by_item.get(cr.item_id)
            if br is None:
                continue
            delta = cr.aggregate_score - br.aggregate_score
            entry = {
                "item_id": cr.item_id,
                "prompt": cr.prompt[:120],
                "baseline_score": br.aggregate_score,
                "candidate_score": cr.aggregate_score,
                "delta": round(delta, 4),
            }
            if delta <= -score_drop_threshold:
                regressions.append(entry)
            elif delta >= score_drop_threshold:
                improvements.append(entry)

        base_summary = summarize_run(baseline_id, session)
        cand_summary = summarize_run(candidate_id, session)
        return {
            "baseline": {"run_id": baseline_id, "accuracy": base_summary["accuracy"]},
            "candidate": {"run_id": candidate_id, "accuracy": cand_summary["accuracy"]},
            "accuracy_delta": round(cand_summary["accuracy"] - base_summary["accuracy"], 4),
            "regressions": regressions,
            "improvements": improvements,
            "verdict": "REGRESSION" if regressions else "OK",
        }
    finally:
        if own:
            session.close()
