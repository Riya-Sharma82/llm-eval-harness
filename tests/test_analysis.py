from evalharness.analysis import summarize_run, compare_runs, percentile
from evalharness.models import Run, Result


def _make_run(session, dataset, model, score_map):
    run = Run(dataset_name="toy", model=model, scorers="exact_match", status="completed")
    session.add(run)
    session.flush()
    for item in dataset.items:
        score = score_map[item.id]
        session.add(Result(
            run_id=run.id, item_id=item.id, prompt=item.prompt, expected=item.expected,
            output="x", scores={"exact_match": {"score": score, "passed": score == 1.0, "reason": ""}},
            aggregate_score=score, passed=int(score == 1.0), latency_ms=10.0,
        ))
    session.commit()
    return run.id


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([], 95) == 0.0


def test_compare_detects_regression(session, dataset):
    items = dataset.items
    a = _make_run(session, dataset, "model-a", {items[0].id: 1.0, items[1].id: 1.0})
    b = _make_run(session, dataset, "model-b", {items[0].id: 1.0, items[1].id: 0.0})
    out = compare_runs(a, b, session=session)
    assert out["verdict"] == "REGRESSION"
    assert len(out["regressions"]) == 1
    assert out["regressions"][0]["delta"] == -1.0
    assert out["accuracy_delta"] == -0.5


def test_compare_ok_when_nothing_drops(session, dataset):
    items = dataset.items
    a = _make_run(session, dataset, "model-a", {items[0].id: 0.0, items[1].id: 1.0})
    b = _make_run(session, dataset, "model-b", {items[0].id: 1.0, items[1].id: 1.0})
    out = compare_runs(a, b, session=session)
    assert out["verdict"] == "OK"
    assert len(out["improvements"]) == 1
