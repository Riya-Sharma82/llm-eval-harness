from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from ..database import init_db, SessionLocal
from ..models import Run
from ..analysis import summarize_run, compare_runs

app = FastAPI(title="LLM Eval Harness")


@app.on_event("startup")
def _startup():
    init_db()


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/runs")
def list_runs():
    session = SessionLocal()
    try:
        runs = session.query(Run).order_by(Run.id.desc()).limit(50).all()
        out = []
        for r in runs:
            out.append({
                "id": r.id,
                "dataset": r.dataset_name,
                "model": r.model,
                "status": r.status,
                "scorers": r.scorers,
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "summary": summarize_run(r.id, session) if r.status == "completed" else None,
            })
        return out
    finally:
        session.close()


@app.get("/api/runs/{run_id}")
def run_detail(run_id: int):
    session = SessionLocal()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(404, "run not found")
        failures = [
            {"prompt": r.prompt[:200], "expected": r.expected[:200],
             "output": r.output[:300], "scores": r.scores, "error": r.error}
            for r in run.results if not r.passed
        ][:25]  # cap it, nobody scrolls through 500 failures
        return {"summary": summarize_run(run_id, session), "failures": failures}
    finally:
        session.close()


@app.get("/api/runs/{run_id}/items")
def run_items(run_id: int):
    """All result rows for a run — used by the detail view to show every item."""
    session = SessionLocal()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(404, "run not found")
        items = []
        for r in run.results:
            items.append({
                "id": r.id,
                "item_id": r.item_id,
                "prompt": r.prompt,
                "expected": r.expected,
                "output": r.output,
                "scores": r.scores or {},
                "aggregate_score": r.aggregate_score,
                "passed": bool(r.passed),
                "latency_ms": r.latency_ms,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "cost_usd": r.cost_usd,
                "cached": bool(r.cached),
                "error": r.error,
            })
        return {"summary": summarize_run(run_id, session), "items": items}
    finally:
        session.close()


@app.get("/api/compare")
def compare(a: int, b: int):
    session = SessionLocal()
    try:
        return compare_runs(a, b, session=session)
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    finally:
        session.close()


@app.get("/api/charts")
def charts_data():
    """Aggregated data for the charts section: accuracy over time, latency, cost per model."""
    session = SessionLocal()
    try:
        runs = session.query(Run).filter_by(status="completed").order_by(Run.id.asc()).all()

        # accuracy over time — one point per completed run
        accuracy_series = []
        for r in runs:
            s = summarize_run(r.id, session)
            accuracy_series.append({
                "run_id": r.id,
                "label": f"#{r.id} {r.model.split('/')[-1]}",
                "dataset": r.dataset_name,
                "model": r.model,
                "accuracy": s["accuracy"],
                "avg_score": s["avg_score"],
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "per_scorer": s["per_scorer_accuracy"],
            })

        # latency distribution — all non-error latencies across all runs
        from ..models import Result
        latencies = [
            r.latency_ms for r in session.query(Result).filter(Result.error == "").all()
            if r.latency_ms > 0
        ]

        # cost per model — sum costs grouped by model
        cost_by_model: dict = {}
        for r in runs:
            s = summarize_run(r.id, session)
            cost_by_model[r.model] = round(cost_by_model.get(r.model, 0.0) + s["cost_usd"], 6)

        return {
            "accuracy_series": accuracy_series,
            "latencies": sorted(latencies),
            "cost_by_model": cost_by_model,
        }
    finally:
        session.close()


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eval Harness</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  *,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
  :root{
    --bg:#080c10;--surface:#0d1117;--surface2:#161b22;--surface3:#1c2128;
    --border:#21262d;--border2:#30363d;
    --text:#e6edf3;--text2:#c9d1d9;--muted:#6e7681;
    --accent:#58a6ff;--accent2:#1f6feb;--green:#3fb950;--yellow:#d29922;--red:#f85149;--purple:#bc8cff;
    --radius:10px;--radius-sm:6px;--mono:'JetBrains Mono','Fira Code',monospace;
    --shadow:0 1px 3px rgba(0,0,0,.4),0 4px 12px rgba(0,0,0,.3);
    --shadow-lg:0 4px 16px rgba(0,0,0,.5),0 12px 32px rgba(0,0,0,.4);
  }
  html{font-size:14px;-webkit-font-smoothing:antialiased}
  body{background:var(--bg);color:var(--text);font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif;line-height:1.6;min-height:100vh;letter-spacing:-.01em}

  /* layout */
  .shell{display:flex;min-height:100vh}
  .sidebar{width:228px;flex-shrink:0;background:linear-gradient(180deg,var(--surface) 0%,var(--bg) 100%);border-right:1px solid var(--border);padding:20px 0 32px;position:sticky;top:0;height:100vh;overflow-y:auto;display:flex;flex-direction:column}
  .sidebar-logo{display:flex;align-items:center;gap:10px;padding:4px 20px 20px;border-bottom:1px solid var(--border);margin-bottom:8px}
  .sidebar-logo-icon{width:32px;height:32px;flex-shrink:0;background:linear-gradient(135deg,var(--accent2),var(--purple));border-radius:var(--radius-sm);display:flex;align-items:center;justify-content:center;box-shadow:0 0 12px rgba(88,166,255,.25)}
  .sidebar-logo-name{font-weight:700;font-size:14px;letter-spacing:-.02em}
  .sidebar-logo-ver{font-size:10px;color:var(--muted);margin-top:1px}
  .nav-section{padding:8px 12px 4px;font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
  .nav-item{display:flex;align-items:center;gap:10px;margin:2px 8px;padding:8px 12px;cursor:pointer;color:var(--muted);font-size:13px;font-weight:500;transition:color .15s,background .15s;border-radius:var(--radius-sm);user-select:none}
  .nav-item:hover{background:var(--surface2);color:var(--text2)}
  .nav-item.active{color:var(--accent);background:rgba(88,166,255,.1);box-shadow:inset 0 0 0 1px rgba(88,166,255,.15)}
  .nav-item svg{flex-shrink:0;opacity:.7}
  .nav-item.active svg{opacity:1}
  .sidebar-footer{margin-top:auto;padding:16px 20px 0;border-top:1px solid var(--border);font-size:11px;color:var(--muted);display:flex;align-items:center;gap:6px}
  .sidebar-footer .dot{width:6px;height:6px;border-radius:50%;background:var(--green);flex-shrink:0}

  .main{flex:1;min-width:0;display:flex;flex-direction:column}
  .topbar{padding:0 32px;height:56px;border-bottom:1px solid var(--border);background:rgba(8,12,16,.85);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:20}
  .topbar-left{display:flex;align-items:center;gap:16px}
  .topbar-divider{width:1px;height:20px;background:var(--border2)}
  .topbar-title{font-size:15px;font-weight:600;letter-spacing:-.02em}
  .topbar-sub{font-size:12px;color:var(--muted)}
  .btn{display:inline-flex;align-items:center;gap:6px;border-radius:var(--radius-sm);padding:6px 12px;cursor:pointer;font-size:12px;font-weight:500;font-family:inherit;transition:all .15s;white-space:nowrap}
  .btn:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
  .btn-ghost{background:transparent;border:1px solid var(--border2);color:var(--text2)}
  .btn-ghost:hover{background:var(--surface2);color:var(--text)}
  .btn-primary{background:var(--accent2);border:1px solid rgba(88,166,255,.3);color:#fff}
  .btn-primary:hover{background:#388bfd}
  .btn-primary:disabled{opacity:.4;cursor:not-allowed}
  .content{padding:28px 32px;flex:1}

  /* views */
  .view{display:none;animation:fadeUp .2s ease}
  .view.active{display:block}
  @keyframes fadeUp{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}

  /* cards */
  .card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:20px 24px;margin-bottom:20px;box-shadow:var(--shadow)}
  .card-title{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;margin-bottom:16px}

  /* stat strip */
  .stat-row{display:flex;gap:12px;margin-bottom:24px;flex-wrap:wrap}
  .stat-card{flex:1;min-width:130px;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:16px 18px;box-shadow:var(--shadow);position:relative;overflow:hidden;transition:transform .15s,box-shadow .15s}
  .stat-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--accent2),var(--purple));opacity:0;transition:opacity .2s}
  .stat-card:hover{transform:translateY(-1px);box-shadow:var(--shadow-lg)}
  .stat-card:hover::before{opacity:1}
  .stat-label{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;font-weight:600}
  .stat-value{font-size:24px;font-weight:700;margin-top:6px;letter-spacing:-.03em;line-height:1}
  .stat-sub{font-size:11px;color:var(--muted);margin-top:4px}

  /* tables */
  .table-wrap{overflow-x:auto;border-radius:var(--radius);border:1px solid var(--border);box-shadow:var(--shadow)}
  table{width:100%;border-collapse:collapse;font-size:13px}
  thead th{background:var(--surface2);padding:9px 14px;text-align:left;font-weight:600;font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);white-space:nowrap;border-bottom:1px solid var(--border);cursor:pointer;user-select:none;transition:color .15s}
  thead th:hover{color:var(--text2)}
  thead th .sort-icon{margin-left:4px;opacity:.3;font-size:10px}
  thead th.sorted{color:var(--accent)}
  thead th.sorted .sort-icon{opacity:1}
  tbody tr{border-bottom:1px solid var(--border);transition:background .1s}
  tbody tr:last-child{border-bottom:none}
  tbody tr:hover{background:rgba(88,166,255,.04)}
  td{padding:10px 14px;vertical-align:middle}
  td.mono{font-family:var(--mono);font-size:12px}
  td.wrap{white-space:pre-wrap;word-break:break-word;max-width:300px;font-size:12px;line-height:1.5;vertical-align:top}

  /* badges */
  .badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600;white-space:nowrap;letter-spacing:.01em}
  .badge-blue{background:rgba(88,166,255,.12);color:#79c0ff;border:1px solid rgba(88,166,255,.25)}
  .badge-purple{background:rgba(188,140,255,.12);color:#d2a8ff;border:1px solid rgba(188,140,255,.25)}
  .badge-teal{background:rgba(56,189,248,.12);color:#67e8f9;border:1px solid rgba(56,189,248,.25)}
  .badge-pink{background:rgba(240,117,187,.12);color:#f9a8d4;border:1px solid rgba(240,117,187,.25)}
  .badge-orange{background:rgba(251,146,60,.12);color:#fba94c;border:1px solid rgba(251,146,60,.25)}
  .badge-green{background:rgba(63,185,80,.12);color:#56d364;border:1px solid rgba(63,185,80,.25)}
  .badge-yellow{background:rgba(210,153,34,.12);color:#e3b341;border:1px solid rgba(210,153,34,.25)}
  .badge-red{background:rgba(248,81,73,.12);color:#ff7b72;border:1px solid rgba(248,81,73,.25)}

  .chip-row{display:flex;flex-wrap:wrap;gap:4px}
  .chip{display:inline-block;padding:2px 8px;border-radius:var(--radius-sm);font-size:11px;font-weight:500;background:var(--surface3);border:1px solid var(--border2);color:var(--muted);cursor:pointer;transition:border-color .15s,color .15s}
  .chip:hover{border-color:var(--accent);color:var(--text2)}
  .chip.active-filter{border-color:var(--accent);color:var(--accent);background:rgba(88,166,255,.1)}

  .acc-pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:700;letter-spacing:-.01em}
  .acc-green{background:rgba(63,185,80,.12);color:#56d364;border:1px solid rgba(63,185,80,.25)}
  .acc-yellow{background:rgba(210,153,34,.12);color:#e3b341;border:1px solid rgba(210,153,34,.25)}
  .acc-red{background:rgba(248,81,73,.12);color:#ff7b72;border:1px solid rgba(248,81,73,.25)}

  /* pass/fail */
  .pass-dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:7px;flex-shrink:0}
  .pass-dot.pass{background:var(--green);box-shadow:0 0 6px rgba(63,185,80,.5)}
  .pass-dot.fail{background:var(--red);box-shadow:0 0 6px rgba(248,81,73,.4)}
  .score-pass{color:var(--green);font-weight:600}
  .score-fail{color:var(--red)}
  .score-na{color:var(--muted)}
  .delta-pos{color:var(--green);font-weight:600}
  .delta-neg{color:var(--red);font-weight:600}
  .delta-neu{color:var(--muted)}

  /* buttons */
  .run-link{background:none;border:1px solid var(--border2);cursor:pointer;color:var(--muted);font-size:12px;font-weight:500;border-radius:var(--radius-sm);padding:4px 10px;font-family:inherit;transition:all .15s;display:inline-flex;align-items:center;gap:4px}
  .run-link:hover{border-color:var(--accent);color:var(--accent);background:rgba(88,166,255,.08)}

  /* detail */
  .detail-header{display:flex;align-items:center;gap:14px;margin-bottom:24px;flex-wrap:wrap;padding-bottom:20px;border-bottom:1px solid var(--border)}
  .detail-title{font-size:16px;font-weight:600;letter-spacing:-.02em}

  /* compare */
  .compare-controls{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:20px 24px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:24px;box-shadow:var(--shadow)}
  .cmp-select{background:var(--surface2);border:1px solid var(--border2);color:var(--text);border-radius:var(--radius-sm);padding:8px 12px;font-size:13px;min-width:220px;font-family:inherit;transition:border-color .15s}
  .cmp-select:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(88,166,255,.15)}
  .vs-label{color:var(--muted);font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.08em}
  .delta-banner{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:24px}
  .delta-card{flex:1;min-width:140px;background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:16px 18px;box-shadow:var(--shadow);transition:transform .15s}
  .delta-card:hover{transform:translateY(-1px)}
  .delta-card .label{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;font-weight:600}
  .delta-card .val{font-size:20px;font-weight:700;margin-top:6px;letter-spacing:-.03em}
  .verdict-ok{color:var(--green)}
  .verdict-bad{color:var(--red)}

  /* charts */
  .charts-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  @media(max-width:900px){.charts-grid{grid-template-columns:1fr}}
  .chart-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:20px 24px;box-shadow:var(--shadow)}
  .chart-card canvas{max-height:240px}
  .chart-full{grid-column:1/-1}

  /* empty / loading */
  .empty{text-align:center;padding:64px 24px;color:var(--muted);font-size:13px}
  .empty svg{opacity:.2;margin-bottom:16px}
  .empty-title{font-size:15px;font-weight:600;color:var(--text2);margin-bottom:6px}
  .empty-sub{font-size:13px;color:var(--muted)}
  .spinner{display:inline-block;width:16px;height:16px;border:2px solid var(--border2);border-top-color:var(--accent);border-radius:50%;animation:spin .6s linear infinite;vertical-align:middle;margin-right:8px}
  @keyframes spin{to{transform:rotate(360deg)}}

  /* toast */
  #toast{position:fixed;bottom:20px;right:20px;background:var(--surface3);border:1px solid var(--border2);color:var(--text2);border-radius:var(--radius);padding:10px 16px;font-size:12px;font-weight:500;opacity:0;transform:translateY(6px);transition:opacity .2s,transform .2s;pointer-events:none;z-index:100;box-shadow:var(--shadow-lg);display:flex;align-items:center;gap:8px}
  #toast::before{content:'';width:6px;height:6px;border-radius:50%;background:var(--accent);flex-shrink:0}
  #toast.show{opacity:1;transform:none}

  /* scrollbar */
  ::-webkit-scrollbar{width:5px;height:5px}
  ::-webkit-scrollbar-track{background:transparent}
  ::-webkit-scrollbar-thumb{background:var(--border2);border-radius:99px}
  ::-webkit-scrollbar-thumb:hover{background:var(--muted)}
</style>
</head>
<body>
<div class="shell">
  <nav class="sidebar">
    <div class="sidebar-logo">
      <div class="sidebar-logo-icon">
        <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="white" stroke-width="2.5">
          <path stroke-linecap="round" stroke-linejoin="round" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"/>
        </svg>
      </div>
      <div>
        <div class="sidebar-logo-name">Eval Harness</div>
        <div class="sidebar-logo-ver">v1.0 · LLM eval suite</div>
      </div>
    </div>
    <div class="nav-section">Navigation</div>
    <div class="nav-item active" data-view="runs" onclick="nav('runs')">
      <svg width="15" height="15" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M4 6h16M4 10h16M4 14h16M4 18h16"/></svg>Runs
    </div>
    <div class="nav-item" data-view="compare" onclick="nav('compare')">
      <svg width="15" height="15" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M8 7h12m0 0l-4-4m4 4l-4 4m0 6H4m0 0l4 4m-4-4l4-4"/></svg>Compare
    </div>
    <div class="nav-item" data-view="charts" onclick="nav('charts')">
      <svg width="15" height="15" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M7 12l3-3 3 3 4-4M8 21l4-4 4 4M3 4h18M4 4v16"/></svg>Charts
    </div>
    <div class="sidebar-footer"><span class="dot"></span>API live · localhost</div>
  </nav>

  <div class="main">
    <div class="topbar">
      <div class="topbar-left">
        <div class="topbar-title" id="topbar-title">Runs</div>
        <div class="topbar-divider"></div>
        <div class="topbar-sub" id="topbar-sub">All evaluation runs</div>
      </div>
      <button class="btn btn-ghost" onclick="refreshCurrent()">
        <svg width="12" height="12" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2.5"><path stroke-linecap="round" stroke-linejoin="round" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"/></svg>Refresh
      </button>
    </div>

    <div class="content">

      <!-- RUNS -->
      <div class="view active" id="view-runs">
        <div id="runs-stats" class="stat-row"></div>
        <div class="table-wrap">
          <table id="runs-table">
            <thead><tr>
              <th onclick="sortRuns('id')"># <span class="sort-icon">↕</span></th>
              <th onclick="sortRuns('dataset')">Dataset <span class="sort-icon">↕</span></th>
              <th onclick="sortRuns('model')">Model <span class="sort-icon">↕</span></th>
              <th>Scorers</th>
              <th onclick="sortRuns('accuracy')">Accuracy <span class="sort-icon">↕</span></th>
              <th onclick="sortRuns('avg_score')">Avg Score <span class="sort-icon">↕</span></th>
              <th onclick="sortRuns('latency')">p50 Latency <span class="sort-icon">↕</span></th>
              <th onclick="sortRuns('cost')">Cost <span class="sort-icon">↕</span></th>
              <th>Items</th><th></th>
            </tr></thead>
            <tbody id="runs-tbody"><tr><td colspan="10"><div class="empty"><span class="spinner"></span>Loading…</div></td></tr></tbody>
          </table>
        </div>
      </div>

      <!-- DETAIL -->
      <div class="view" id="view-detail">
        <div class="detail-header">
          <button class="btn btn-ghost" onclick="nav('runs')">
            <svg width="13" height="13" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2.5"><path stroke-linecap="round" stroke-linejoin="round" d="M15 19l-7-7 7-7"/></svg>Back
          </button>
          <div class="detail-title" id="detail-title"></div>
        </div>
        <div id="detail-stats" class="stat-row"></div>
        <div class="card" style="margin-bottom:16px;padding:14px 20px">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <span style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-right:4px">Filter</span>
            <button class="chip active-filter" onclick="filterItems('all')" id="filter-all">All items</button>
            <button class="chip" onclick="filterItems('fail')" id="filter-fail">Failures only</button>
            <button class="chip" onclick="filterItems('pass')" id="filter-pass">Passed only</button>
          </div>
        </div>
        <div class="table-wrap">
          <table id="detail-table">
            <thead><tr>
              <th style="width:36px">#</th>
              <th>Prompt</th><th>Expected</th><th>Output</th>
              <th id="detail-scorer-headers">Scores</th>
              <th>Latency</th><th>Cached</th>
            </tr></thead>
            <tbody id="detail-tbody"><tr><td colspan="7"><div class="empty"><span class="spinner"></span>Loading…</div></td></tr></tbody>
          </table>
        </div>
      </div>

      <!-- COMPARE -->
      <div class="view" id="view-compare">
        <div class="compare-controls">
          <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="var(--muted)" stroke-width="2" style="flex-shrink:0"><path stroke-linecap="round" stroke-linejoin="round" d="M8 7h12m0 0l-4-4m4 4l-4 4m0 6H4m0 0l4 4m-4-4l4-4"/></svg>
          <select class="cmp-select" id="cmp-a"><option value="">— Baseline run —</option></select>
          <span class="vs-label">vs</span>
          <select class="cmp-select" id="cmp-b"><option value="">— Candidate run —</option></select>
          <button class="btn btn-primary" onclick="doCompare()">Compare →</button>
        </div>
        <div id="cmp-result" style="display:none">
          <div id="cmp-banner" class="delta-banner"></div>
          <div class="charts-grid" style="margin-bottom:20px">
            <div class="chart-card"><div class="card-title">Accuracy per scorer</div><canvas id="cmp-scorer-chart"></canvas></div>
            <div class="chart-card"><div class="card-title">Latency percentiles (ms)</div><canvas id="cmp-latency-chart"></canvas></div>
          </div>
          <div class="card" id="cmp-regressions" style="display:none"></div>
          <div class="card" id="cmp-improvements" style="display:none"></div>
        </div>
        <div id="cmp-empty" class="empty">
          <svg width="48" height="48" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path stroke-linecap="round" stroke-linejoin="round" d="M8 7h12m0 0l-4-4m4 4l-4 4m0 6H4m0 0l4 4m-4-4l4-4"/></svg>
          <div class="empty-title">Nothing to compare yet</div>
          <div class="empty-sub">Select two completed runs above and click Compare</div>
        </div>
      </div>

      <!-- CHARTS -->
      <div class="view" id="view-charts">
        <div id="charts-loading" class="empty"><span class="spinner"></span>Loading charts…</div>
        <div id="charts-content" style="display:none">
          <div class="charts-grid">
            <div class="chart-card chart-full"><div class="card-title">Accuracy over runs</div><canvas id="chart-accuracy" style="max-height:220px"></canvas></div>
            <div class="chart-card"><div class="card-title">Latency distribution (ms)</div><canvas id="chart-latency"></canvas></div>
            <div class="chart-card"><div class="card-title">Cost by model (USD total)</div><canvas id="chart-cost"></canvas></div>
          </div>
        </div>
      </div>

    </div>
  </div>
</div>
<div id="toast"></div>

<script>
let allRuns=[],detailItems=[],detailFilter='all',sortKey='id',sortDir=-1;
const MODEL_COLORS=['badge-blue','badge-purple','badge-teal','badge-pink','badge-orange','badge-green'];
const modelColorCache={},scorerColorCache={};
let colorIdx=0,scorerIdx=0;
function modelBadge(m){if(!modelColorCache[m])modelColorCache[m]=MODEL_COLORS[colorIdx++%MODEL_COLORS.length];const s=m.includes('/')?m.split('/').pop():m;return`<span class="badge ${modelColorCache[m]}" title="${m}">${s}</span>`}
const SCORER_COLORS=['badge-teal','badge-purple','badge-orange','badge-pink','badge-yellow'];
function scorerChip(n){if(!scorerColorCache[n])scorerColorCache[n]=SCORER_COLORS[scorerIdx++%SCORER_COLORS.length];return`<span class="badge ${scorerColorCache[n]}" style="border-radius:4px;font-weight:500">${n}</span>`}
function accPill(v){if(v==null)return'<span class="score-na">—</span>';const p=(v*100).toFixed(1)+'%',c=v>=.8?'acc-green':v>=.5?'acc-yellow':'acc-red';return`<span class="acc-pill ${c}">${p}</span>`}
function fmt(n,d=2){return n==null?'—':Number(n).toFixed(d)}
function fmtMs(n){return n?fmt(n,0)+' ms':'—'}
function fmtCost(n){return n?'$'+Number(n).toFixed(5):'$0'}
let _tt;
function toast(msg){const el=document.getElementById('toast');el.textContent=msg;el.classList.add('show');clearTimeout(_tt);_tt=setTimeout(()=>el.classList.remove('show'),2800)}

const TITLES={runs:['Runs','All evaluation runs'],detail:['Run Detail',''],compare:['Compare','Diff two runs side by side'],charts:['Charts','Accuracy, latency & cost across runs']};
function nav(view){
  document.querySelectorAll('.view').forEach(v=>v.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n=>n.classList.remove('active'));
  document.getElementById('view-'+view)?.classList.add('active');
  document.querySelector(`.nav-item[data-view="${view}"]`)?.classList.add('active');
  const[t,s]=TITLES[view]||[view,''];
  document.getElementById('topbar-title').textContent=t;
  document.getElementById('topbar-sub').textContent=s;
  if(view==='charts')loadCharts();
}
function refreshCurrent(){const id=document.querySelector('.view.active')?.id.replace('view-','');if(id==='runs')loadRuns();else if(id==='charts')loadCharts(true);else if(id==='compare')populateCompareSelects();else toast('Refreshed')}

async function loadRuns(){
  try{
    allRuns=await fetch('/api/runs').then(r=>r.json());
    renderRunsStats(allRuns);renderRunsTable();populateCompareSelects();
  }catch(e){
    document.getElementById('runs-tbody').innerHTML=`<tr><td colspan="10"><div class="empty"><svg width="40" height="40" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg><div class="empty-title">Failed to load</div><div class="empty-sub">${e.message}</div></div></td></tr>`;
  }
}
function renderRunsStats(runs){
  const done=runs.filter(r=>r.status==='completed');
  const accs=done.map(r=>r.summary?.accuracy).filter(v=>v!=null);
  const avg=accs.length?accs.reduce((a,b)=>a+b,0)/accs.length:null;
  const cost=done.reduce((s,r)=>s+(r.summary?.cost_usd||0),0);
  const models=new Set(runs.map(r=>r.model)).size;
  const c=v=>v==null?'var(--muted)':v>=.8?'var(--green)':v>=.5?'var(--yellow)':'var(--red)';
  document.getElementById('runs-stats').innerHTML=`
    <div class="stat-card"><div class="stat-label">Total Runs</div><div class="stat-value">${runs.length}</div><div class="stat-sub">${done.length} completed</div></div>
    <div class="stat-card"><div class="stat-label">Avg Accuracy</div><div class="stat-value" style="color:${c(avg)}">${avg!=null?(avg*100).toFixed(1)+'%':'—'}</div><div class="stat-sub">across completed runs</div></div>
    <div class="stat-card"><div class="stat-label">Models Tested</div><div class="stat-value">${models}</div><div class="stat-sub">unique models</div></div>
    <div class="stat-card"><div class="stat-label">Total Cost</div><div class="stat-value" style="font-size:20px">$${cost.toFixed(4)}</div><div class="stat-sub">all runs combined</div></div>`;
}
function sortRuns(key){sortDir=sortKey===key?sortDir*-1:-1;sortKey=key;renderRunsTable()}
function renderRunsTable(){
  const km={id:0,dataset:1,model:2,accuracy:4,avg_score:5,latency:6,cost:7};
  document.querySelectorAll('#runs-table thead th').forEach((th,i)=>th.classList.toggle('sorted',km[sortKey]===i));
  const runs=[...allRuns].sort((a,b)=>{
    const g=r=>({id:r.id,dataset:r.dataset,model:r.model,accuracy:r.summary?.accuracy??-1,avg_score:r.summary?.avg_score??-1,latency:r.summary?.latency_ms?.p50??-1,cost:r.summary?.cost_usd??-1})[sortKey]??0;
    const av=g(a),bv=g(b);return av<bv?sortDir:av>bv?-sortDir:0;
  });
  if(!runs.length){document.getElementById('runs-tbody').innerHTML=`<tr><td colspan="10"><div class="empty"><svg width="48" height="48" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5"><path stroke-linecap="round" stroke-linejoin="round" d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z"/><path stroke-linecap="round" stroke-linejoin="round" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg><div class="empty-title">No runs yet</div><div class="empty-sub">Run an evaluation from the CLI to get started</div></div></td></tr>`;return}
  document.getElementById('runs-tbody').innerHTML=runs.map(r=>{
    const s=r.summary||{};
    const chips=r.scorers?r.scorers.split(',').map(sc=>scorerChip(sc.trim())).join(' '):'—';
    const err=s.errors?` <span class="badge badge-red">${s.errors} err</span>`:'';
    return`<tr>
      <td class="mono" style="color:var(--muted);font-size:12px">${r.id}</td>
      <td style="font-weight:500">${r.dataset}</td>
      <td>${modelBadge(r.model)}</td>
      <td><div class="chip-row">${chips}</div></td>
      <td>${accPill(s.accuracy)}</td>
      <td class="mono" style="color:var(--text2)">${s.avg_score!=null?fmt(s.avg_score,4):'—'}</td>
      <td class="mono" style="color:var(--text2)">${s.latency_ms?fmtMs(s.latency_ms.p50):'—'}</td>
      <td class="mono" style="color:var(--text2)">${s.cost_usd!=null?fmtCost(s.cost_usd):'—'}</td>
      <td class="mono" style="color:var(--text2)">${s.items!=null?s.items+err:'—'}</td>
      <td><button class="run-link" onclick="openDetail(${r.id})">View <svg width="11" height="11" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2.5"><path stroke-linecap="round" stroke-linejoin="round" d="M9 5l7 7-7 7"/></svg></button></td>
    </tr>`;
  }).join('');
}

async function openDetail(runId){
  nav('detail');
  document.getElementById('detail-tbody').innerHTML='<tr><td colspan="7"><div class="empty"><span class="spinner"></span>Loading…</div></td></tr>';
  document.getElementById('detail-title').textContent='';
  document.getElementById('detail-stats').innerHTML='';
  try{
    const data=await fetch(`/api/runs/${runId}/items`).then(r=>r.json());
    const s=data.summary,c=v=>v>=.8?'var(--green)':v>=.5?'var(--yellow)':'var(--red)';
    document.getElementById('topbar-sub').textContent=`Run #${runId} — ${s.model}`;
    document.getElementById('detail-title').innerHTML=`Run <code style="font-family:var(--mono);font-size:13px;background:var(--surface2);padding:1px 6px;border-radius:4px">#${runId}</code> &ensp;${modelBadge(s.model)}&ensp;<span style="color:var(--muted);font-weight:400;font-size:14px">on ${s.dataset}</span>`;
    document.getElementById('detail-stats').innerHTML=`
      <div class="stat-card"><div class="stat-label">Accuracy</div><div class="stat-value" style="color:${c(s.accuracy)}">${(s.accuracy*100).toFixed(1)}%</div><div class="stat-sub">${s.items} items · ${s.errors} errors</div></div>
      <div class="stat-card"><div class="stat-label">Avg Score</div><div class="stat-value">${fmt(s.avg_score,4)}</div><div class="stat-sub">aggregate</div></div>
      <div class="stat-card"><div class="stat-label">Latency p50</div><div class="stat-value" style="font-size:19px">${fmtMs(s.latency_ms.p50)}</div><div class="stat-sub">p95: ${fmtMs(s.latency_ms.p95)}</div></div>
      <div class="stat-card"><div class="stat-label">Tokens</div><div class="stat-value" style="font-size:19px">${(s.tokens.prompt+s.tokens.completion).toLocaleString()}</div><div class="stat-sub">${s.tokens.prompt.toLocaleString()} in · ${s.tokens.completion.toLocaleString()} out</div></div>
      <div class="stat-card"><div class="stat-label">Cost</div><div class="stat-value" style="font-size:19px">${fmtCost(s.cost_usd)}</div><div class="stat-sub">${s.cached} cached</div></div>`;
    const sc=new Set();
    for(const item of data.items)Object.keys(item.scores||{}).forEach(k=>sc.add(k));
    const sn=[...sc].sort();
    const thead=document.querySelector('#detail-table thead tr');
    thead.querySelectorAll('.scorer-th').forEach(el=>el.remove());
    const lth=thead.querySelector('th:nth-last-child(2)');
    for(const s of sn){const th=document.createElement('th');th.className='scorer-th';th.textContent=s;thead.insertBefore(th,lth)}
    detailItems=data.items;detailFilter='all';
    ['all','fail','pass'].forEach(id=>{const el=document.getElementById('filter-'+id);if(el)el.className='chip'+(id==='all'?' active-filter':'')});
    renderDetailTable(sn);
  }catch(e){
    document.getElementById('detail-tbody').innerHTML=`<tr><td colspan="7"><div class="empty"><div class="empty-title">Error</div><div class="empty-sub">${e.message}</div></div></td></tr>`;
  }
}
function filterItems(f){
  detailFilter=f;
  ['all','fail','pass'].forEach(id=>{const el=document.getElementById('filter-'+id);if(el)el.className='chip'+(id===f?' active-filter':'')});
  const sc=new Set();for(const i of detailItems)Object.keys(i.scores||{}).forEach(k=>sc.add(k));
  renderDetailTable([...sc].sort());
}
function renderDetailTable(sn){
  const items=detailItems.filter(i=>detailFilter==='all'?true:detailFilter==='pass'?i.passed:!i.passed);
  if(!items.length){document.getElementById('detail-tbody').innerHTML='<tr><td colspan="20"><div class="empty"><div class="empty-title">No items</div><div class="empty-sub">Nothing matches this filter</div></div></td></tr>';return}
  document.getElementById('detail-tbody').innerHTML=items.map((item,i)=>{
    const dot=`<span class="pass-dot ${item.passed?'pass':'fail'}"></span>`;
    const sc=sn.map(s=>{const v=item.scores?.[s];if(!v)return'<td class="score-na" style="color:var(--muted)">—</td>';const r=v.reason?` title="${v.reason.replace(/"/g,'&quot;')}"`:''
      ;return`<td class="mono ${v.passed?'score-pass':'score-fail'}"${r}>${fmt(v.score,3)}</td>`}).join('');
    const err=item.error?`<div style="color:var(--red);font-size:11px;margin-top:4px;font-family:var(--mono)">↳ ${item.error}</div>`:'';
    return`<tr>
      <td style="color:var(--muted);font-size:12px;white-space:nowrap">${dot}${i+1}</td>
      <td class="wrap">${item.prompt}</td>
      <td class="wrap" style="color:var(--muted)">${item.expected||'—'}</td>
      <td class="wrap">${item.output||(item.error?'<span style="color:var(--red)">error</span>':'—')}${err}</td>
      ${sc}
      <td class="mono" style="color:var(--muted)">${fmtMs(item.latency_ms)}</td>
      <td>${item.cached?'<span class="badge badge-teal">cached</span>':''}</td>
    </tr>`;
  }).join('');
}

function populateCompareSelects(){
  const opts=allRuns.filter(r=>r.status==='completed').map(r=>`<option value="${r.id}">#${r.id} — ${r.model.split('/').pop()} / ${r.dataset}</option>`).join('');
  ['cmp-a','cmp-b'].forEach(id=>{const sel=document.getElementById(id);const cur=sel.value;sel.innerHTML=`<option value="">— Select run —</option>${opts}`;if(cur)sel.value=cur});
}
let cmpSC=null,cmpLC=null;
async function doCompare(){
  const a=document.getElementById('cmp-a').value,b=document.getElementById('cmp-b').value;
  if(!a||!b){toast('Select both runs first');return}
  if(a===b){toast('Pick two different runs');return}
  document.getElementById('cmp-result').style.display='none';
  document.getElementById('cmp-empty').innerHTML='<span class="spinner"></span>Comparing…';
  document.getElementById('cmp-empty').style.display='block';
  try{
    const[cmpData,rA,rB]=await Promise.all([fetch(`/api/compare?a=${a}&b=${b}`).then(r=>r.json()),fetch(`/api/runs/${a}/items`).then(r=>r.json()),fetch(`/api/runs/${b}/items`).then(r=>r.json())]);
    document.getElementById('cmp-empty').style.display='none';
    document.getElementById('cmp-result').style.display='block';
    const d=cmpData.accuracy_delta,ds=(d>=0?'+':'')+(d*100).toFixed(2)+'%',dc=d>0?'delta-pos':d<0?'delta-neg':'delta-neu';
    document.getElementById('cmp-banner').innerHTML=`
      <div class="delta-card"><div class="label">Verdict</div><div class="val ${cmpData.verdict==='OK'?'verdict-ok':'verdict-bad'}">${cmpData.verdict}</div></div>
      <div class="delta-card"><div class="label">Accuracy delta</div><div class="val ${dc}">${ds}</div></div>
      <div class="delta-card"><div class="label">Baseline #${a}</div><div class="val">${(cmpData.baseline.accuracy*100).toFixed(1)}%</div></div>
      <div class="delta-card"><div class="label">Candidate #${b}</div><div class="val">${(cmpData.candidate.accuracy*100).toFixed(1)}%</div></div>
      <div class="delta-card"><div class="label">Regressions</div><div class="val ${cmpData.regressions.length?'delta-neg':'verdict-ok'}">${cmpData.regressions.length}</div></div>
      <div class="delta-card"><div class="label">Improvements</div><div class="val ${cmpData.improvements.length?'delta-pos':'delta-neu'}">${cmpData.improvements.length}</div></div>`;
    const saB=rA.summary.per_scorer_accuracy||{},saC=rB.summary.per_scorer_accuracy||{};
    const sn=[...new Set([...Object.keys(saB),...Object.keys(saC)])].sort();
    if(cmpSC)cmpSC.destroy();
    cmpSC=new Chart(document.getElementById('cmp-scorer-chart'),{type:'bar',data:{labels:sn,datasets:[{label:`Baseline #${a}`,data:sn.map(s=>(saB[s]||0)*100),backgroundColor:'rgba(88,166,255,.65)',borderRadius:4},{label:`Candidate #${b}`,data:sn.map(s=>(saC[s]||0)*100),backgroundColor:'rgba(63,185,80,.65)',borderRadius:4}]},options:chartDefaults({yLabel:'Accuracy %',yMax:100})});
    const pf=(arr,p)=>{if(!arr.length)return 0;const k=(arr.length-1)*p/100,lo=Math.floor(k),hi=Math.min(lo+1,arr.length-1);return arr[lo]+(arr[hi]-arr[lo])*(k-lo)};
    const lA=rA.items.map(i=>i.latency_ms).filter(v=>v>0).sort((a,b)=>a-b);
    const lB=rB.items.map(i=>i.latency_ms).filter(v=>v>0).sort((a,b)=>a-b);
    if(cmpLC)cmpLC.destroy();
    cmpLC=new Chart(document.getElementById('cmp-latency-chart'),{type:'bar',data:{labels:['p25','p50','p75','p95','p99'],datasets:[{label:`Baseline #${a}`,data:[25,50,75,95,99].map(p=>pf(lA,p)),backgroundColor:'rgba(88,166,255,.65)',borderRadius:4},{label:`Candidate #${b}`,data:[25,50,75,95,99].map(p=>pf(lB,p)),backgroundColor:'rgba(63,185,80,.65)',borderRadius:4}]},options:chartDefaults({yLabel:'ms'})});
    const re=document.getElementById('cmp-regressions');
    if(cmpData.regressions.length){re.innerHTML=`<div class="card-title" style="color:var(--red)">▼ Regressions (${cmpData.regressions.length})</div><div class="table-wrap" style="margin-top:8px"><table><thead><tr><th>Item</th><th>Prompt</th><th>Baseline</th><th>Candidate</th><th>Δ</th></tr></thead><tbody>${cmpData.regressions.map(r=>`<tr><td class="mono" style="color:var(--muted)">${r.item_id}</td><td class="wrap">${r.prompt}</td><td class="mono">${fmt(r.baseline_score,4)}</td><td class="mono">${fmt(r.candidate_score,4)}</td><td class="mono delta-neg">${fmt(r.delta,4)}</td></tr>`).join('')}</tbody></table></div>`;re.style.display='block'}else{re.style.display='none'}
    const ie=document.getElementById('cmp-improvements');
    if(cmpData.improvements.length){ie.innerHTML=`<div class="card-title" style="color:var(--green)">▲ Improvements (${cmpData.improvements.length})</div><div class="table-wrap" style="margin-top:8px"><table><thead><tr><th>Item</th><th>Prompt</th><th>Baseline</th><th>Candidate</th><th>Δ</th></tr></thead><tbody>${cmpData.improvements.map(r=>`<tr><td class="mono" style="color:var(--muted)">${r.item_id}</td><td class="wrap">${r.prompt}</td><td class="mono">${fmt(r.baseline_score,4)}</td><td class="mono">${fmt(r.candidate_score,4)}</td><td class="mono delta-pos">+${fmt(r.delta,4)}</td></tr>`).join('')}</tbody></table></div>`;ie.style.display='block'}else{ie.style.display='none'}
  }catch(e){
    document.getElementById('cmp-empty').innerHTML=`<div class="empty-title">Error</div><div class="empty-sub">${e.message}</div>`;
    document.getElementById('cmp-empty').style.display='block';
  }
}

let chartsLoaded=false,accChart=null,latChart=null,costChart=null;
async function loadCharts(force=false){
  if(chartsLoaded&&!force)return;chartsLoaded=true;
  document.getElementById('charts-loading').style.display='block';
  document.getElementById('charts-content').style.display='none';
  try{
    const d=await fetch('/api/charts').then(r=>r.json());
    if(accChart)accChart.destroy();
    accChart=new Chart(document.getElementById('chart-accuracy'),{type:'line',data:{labels:d.accuracy_series.map(r=>r.label),datasets:[{label:'Accuracy',data:d.accuracy_series.map(r=>+(r.accuracy*100).toFixed(2)),borderColor:'#58a6ff',backgroundColor:'rgba(88,166,255,.08)',tension:.35,fill:true,pointBackgroundColor:d.accuracy_series.map(r=>r.accuracy>=.8?'#3fb950':r.accuracy>=.5?'#d29922':'#f85149'),pointBorderColor:'transparent',pointRadius:6,pointHoverRadius:8}]},options:chartDefaults({yLabel:'Accuracy %',yMax:100,legend:false})});
    if(d.latencies.length){
      const mn=d.latencies[0],mx=d.latencies[d.latencies.length-1],bins=12,step=(mx-mn)/bins||1,counts=new Array(bins).fill(0);
      for(const v of d.latencies)counts[Math.min(Math.floor((v-mn)/step),bins-1)]++;
      const bl=Array.from({length:bins},(_,i)=>fmt(mn+i*step,0)+'-'+fmt(mn+(i+1)*step,0));
      if(latChart)latChart.destroy();
      latChart=new Chart(document.getElementById('chart-latency'),{type:'bar',data:{labels:bl,datasets:[{label:'Requests',data:counts,backgroundColor:'rgba(88,166,255,.55)',borderRadius:4}]},options:chartDefaults({yLabel:'Count',xLabel:'ms'})});
    }else{document.getElementById('chart-latency').parentElement.innerHTML='<div class="card-title">Latency distribution</div><div class="empty" style="padding:40px"><div class="empty-sub">No latency data yet</div></div>'}
    const models=Object.keys(d.cost_by_model);
    if(costChart)costChart.destroy();
    if(models.length){
      costChart=new Chart(document.getElementById('chart-cost'),{type:'doughnut',data:{labels:models.map(m=>m.split('/').pop()),datasets:[{data:models.map(m=>d.cost_by_model[m]),backgroundColor:['#58a6ff','#3fb950','#d29922','#f85149','#bc8cff','#39d0d8'],borderColor:'#0d1117',borderWidth:3,hoverOffset:6}]},options:{plugins:{legend:{labels:{color:'#6e7681',font:{size:12,family:'Inter'},padding:16}},tooltip:{callbacks:{label:ctx=>` $${ctx.raw.toFixed(5)}`}}},responsive:true,maintainAspectRatio:true,cutout:'62%'}});
    }else{document.getElementById('chart-cost').parentElement.innerHTML='<div class="card-title">Cost by model</div><div class="empty" style="padding:40px"><div class="empty-sub">No cost data yet</div></div>'}
    document.getElementById('charts-loading').style.display='none';
    document.getElementById('charts-content').style.display='block';
  }catch(e){document.getElementById('charts-loading').innerHTML=`<div class="empty-title">Failed to load</div><div class="empty-sub">${e.message}</div>`}
}

function chartDefaults({yLabel='',xLabel='',yMax=null,legend=true}={}){
  return{responsive:true,maintainAspectRatio:true,plugins:{legend:{display:legend,labels:{color:'#6e7681',font:{size:12,family:'Inter'},padding:16}},tooltip:{mode:'index',intersect:false,backgroundColor:'#1c2128',borderColor:'#30363d',borderWidth:1,titleColor:'#e6edf3',bodyColor:'#8b949e',padding:10,titleFont:{family:'Inter',weight:'600'},bodyFont:{family:'Inter'}}},scales:{x:{ticks:{color:'#6e7681',font:{size:11,family:'Inter'},maxRotation:40},grid:{color:'rgba(33,38,45,.8)'},title:xLabel?{display:true,text:xLabel,color:'#6e7681',font:{family:'Inter'}}:{}},y:{ticks:{color:'#6e7681',font:{size:11,family:'Inter'}},grid:{color:'rgba(33,38,45,.8)'},...(yMax!=null?{max:yMax}:{}),title:yLabel?{display:true,text:yLabel,color:'#6e7681',font:{family:'Inter'}}:{}}}}
}

loadRuns();
</script>
</body>
</html>"""
