import asyncio
import csv
import json
from pathlib import Path
from typing import Optional

import typer

from .database import init_db, SessionLocal
from .models import Dataset, DatasetItem
from .analysis import summarize_run, compare_runs

app = typer.Typer(help="LLM eval harness - run prompt experiments and catch regressions",
                  no_args_is_help=True)


@app.command("init-db")
def cmd_init_db():
    init_db()
    typer.echo("database ready")


@app.command("load-dataset")
def cmd_load_dataset(path: Path = typer.Argument(..., help="JSONL or CSV with prompt/expected"),
                     name: str = typer.Option(..., "--name", "-n"),
                     version: str = typer.Option("1", "--version", "-v"),
                     tags: str = typer.Option("", "--tags")):
    init_db()
    items = _load_items(path)
    if not items:
        typer.echo("no items found in that file", err=True)
        raise typer.Exit(1)
    session = SessionLocal()
    try:
        dataset = session.query(Dataset).filter_by(name=name).first()
        if dataset is None:
            dataset = Dataset(name=name, version=version, tags=tags)
            session.add(dataset)
            session.flush()
        for it in items:
            session.add(DatasetItem(dataset_id=dataset.id, prompt=it["prompt"],
                                    expected=it.get("expected", ""), tags=it.get("tags", "")))
        session.commit()
        typer.echo(f"loaded {len(items)} items into '{name}'")
    finally:
        session.close()


def _load_items(path: Path):
    text = path.read_text().strip()
    if path.suffix == ".csv":
        return list(csv.DictReader(text.splitlines()))
    # assume jsonl otherwise
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@app.command("run")
def cmd_run(dataset: str = typer.Option(..., "--dataset", "-d"),
            model: str = typer.Option(..., "--model", "-m"),
            scorers: str = typer.Option("exact_match", "--scorers", "-s",
                                        help="comma separated, e.g. exact_match,semantic,llm_judge"),
            sample: Optional[int] = typer.Option(None, "--sample", help="only run the first N items")):
    from .runner import run_evaluation
    init_db()
    run_id = asyncio.run(run_evaluation(dataset, model, scorers.split(","), sample_size=sample))
    typer.echo(json.dumps(summarize_run(run_id), indent=2))


@app.command("report")
def cmd_report(run_id: int = typer.Argument(...)):
    init_db()
    try:
        typer.echo(json.dumps(summarize_run(run_id), indent=2))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)


@app.command("compare")
def cmd_compare(baseline: int = typer.Argument(...), candidate: int = typer.Argument(...)):
    init_db()
    try:
        typer.echo(json.dumps(compare_runs(baseline, candidate), indent=2))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)


@app.command("serve")
def cmd_serve(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    init_db()
    uvicorn.run("evalharness.api.main:app", host=host, port=port)


def main():
    app()


if __name__ == "__main__":
    main()
