import json
import logging
import os
from datetime import date, datetime, timedelta, timezone
from html import escape

import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

from .database import (
    create_candidate_run,
    init_db,
    recent_candidate_runs,
    recent_model_training_runs,
    recent_price_requests,
    save_candidates,
    save_model_training_run,
    save_price_request,
)
from .ml import (
    HORIZON_DAYS,
    TRAIN_START,
    THRESHOLD,
    build_dashboard_data,
    get_sp500_tickers,
    load_latest_models,
    parse_tickers,
    score_candidates_for_storage,
    train_and_save_models,
)


logger = logging.getLogger(__name__)
app = FastAPI(title="Stock Long Candidate API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_LOOKBACK = {
    "1m": 6,
    "5m": 59,
    "15m": 59,
    "1h": 729,
    "1d": None,
}


@app.on_event("startup")
def startup() -> None:
    init_db()
    if os.getenv("AUTO_TRAIN_ON_START", "true").lower() not in {"1", "true", "yes"}:
        return
    symbols = parse_tickers(os.getenv("TRAIN_TICKERS"))
    try:
        result = train_and_save_models(symbols, start=os.getenv("TRAIN_START", TRAIN_START))
        save_model_training_run(
            model_version=result["model_version"],
            model_name=result["model_name"],
            horizon_days=result["horizon_days"],
            threshold=result["threshold"],
            tickers=",".join(result["training_tickers"]),
            period=f"{result['start']}..{result['end'] or 'latest'}",
            trained_samples=result["trained_samples"],
            artifact_path=result["artifact_path"],
            validation_metrics=json.dumps(result["validation"]),
        )
        logger.info(
            "Trained model %s tickers %s samples %s",
            result["model_version"],
            len(result["training_tickers"]),
            result["trained_samples"],
        )
    except Exception as exc:
        logger.exception("Startup training failed: %s", exc)


def _fmt(interval: str) -> str:
    return "%Y-%m-%d %H:%M" if interval != "1d" else "%Y-%m-%d"


def _strdate(idx, fmt: str) -> str:
    if idx.tzinfo:
        return idx.tz_convert("UTC").strftime(fmt)
    return idx.strftime(fmt)


@app.get("/")
async def root() -> dict:
    return {
        "message": "Stock API is running",
        "endpoints": ["/price/AAPL", "POST /train", "/candidates", "/dashboard", "/history"],
    }


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def _usd(value) -> str:
    return "n/a" if value is None else f"${float(value):.2f}"


def _svg_path(points: list[dict], key: str, width: int, height: int, pad: dict[str, int], min_value: float, max_value: float) -> str:
    if not points:
        return ""

    def x(idx: int) -> float:
        return pad["left"] + idx * ((width - pad["left"] - pad["right"]) / max(len(points) - 1, 1))

    def y(value: float) -> float:
        return pad["top"] + (max_value - value) * ((height - pad["top"] - pad["bottom"]) / (max_value - min_value))

    return " ".join(
        f"{'M' if idx == 0 else 'L'} {x(idx):.1f} {y(float(point[key])):.1f}"
        for idx, point in enumerate(points)
    )


def _chart_svg(points: list[dict]) -> str:
    width = 1000
    height = 360
    pad = {"left": 58, "right": 18, "top": 20, "bottom": 44}
    if not points:
        return '<svg class="chart" viewBox="0 0 1000 360"><text x="20" y="40" fill="#667085">No validation curve available</text></svg>'

    values = [float(point[key]) for point in points for key in ("strategy_value", "sp500_value")]
    min_value = min(min(values), 0.95)
    max_value = max(max(values), 1.05)

    def y(value: float) -> float:
        return pad["top"] + (max_value - value) * ((height - pad["top"] - pad["bottom"]) / (max_value - min_value))

    grid = []
    for idx in range(5):
        value = min_value + (max_value - min_value) * idx / 4
        yy = y(value)
        grid.append(f'<line x1="{pad["left"]}" x2="{width - pad["right"]}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e7eaf0" />')
        grid.append(f'<text x="8" y="{yy + 4:.1f}" fill="#667085" font-size="12">{_pct(value - 1)}</text>')

    strategy_path = _svg_path(points, "strategy_value", width, height, pad, min_value, max_value)
    sp500_path = _svg_path(points, "sp500_value", width, height, pad, min_value, max_value)
    first_date = escape(str(points[0]["result_date"]))
    last_date = escape(str(points[-1]["result_date"]))

    return f"""
<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Long strategy versus S&P 500 performance chart">
  {''.join(grid)}
  <path d="{strategy_path}" fill="none" stroke="#126b4f" stroke-width="3" />
  <path d="{sp500_path}" fill="none" stroke="#4353a8" stroke-width="3" />
  <line x1="{pad["left"]}" x2="{width - pad["right"]}" y1="{y(1):.1f}" y2="{y(1):.1f}" stroke="#98a2b3" stroke-dasharray="4 4" />
  <text x="{pad["left"]}" y="{height - 14}" fill="#667085" font-size="12">{first_date}</text>
  <text x="{width - pad["right"] - 76}" y="{height - 14}" fill="#667085" font-size="12">{last_date}</text>
</svg>
"""


def _render_dashboard(data: dict) -> str:
    rows = data.get("long_candidates", [])
    if rows:
        table_body = "\n".join(
            "<tr>"
            f"<td>{int(row['rank'])}</td>"
            f"<td><strong>{escape(str(row['symbol']))}</strong></td>"
            f"<td class=\"right\">{_pct(row.get('predicted_return'))}</td>"
            f"<td class=\"right\">{_usd(row.get('predicted_close'))}</td>"
            f"<td class=\"right\">{_usd(row.get('last_close'))}</td>"
            "</tr>"
            for row in rows
        )
        candidates_html = f"""
<table>
  <thead>
    <tr><th>#</th><th>Ticker</th><th class="right">Predicted return</th><th class="right">Predicted close</th><th class="right">Last close</th></tr>
  </thead>
  <tbody>{table_body}</tbody>
</table>
"""
    else:
        candidates_html = '<div class="empty">No candidates passed the threshold.</div>'

    subtitle = f"Horizon {escape(str(data.get('prediction_horizon') or 'n/a'))}, validation {escape(str(data.get('validation_period') or 'n/a'))}"
    chart = _chart_svg(data.get("curve", []))

    return f"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Stock Long Candidates</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #17202a;
      --muted: #667085;
      --line: #d9dee7;
      --long: #126b4f;
      --bench: #4353a8;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    header, main {{ max-width: 1120px; margin: 0 auto; padding: 24px; }}
    header {{ padding-bottom: 8px; }}
    h1 {{ margin: 0 0 6px; font-size: 28px; font-weight: 700; letter-spacing: 0; }}
    .sub {{ color: var(--muted); font-size: 14px; }}
    .stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 18px 0; }}
    .stat, .panel {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04); }}
    .stat {{ padding: 14px; }}
    .label {{ color: var(--muted); font-size: 12px; margin-bottom: 6px; }}
    .value {{ font-size: 22px; font-weight: 700; }}
    .panel {{ padding: 16px; margin-top: 16px; }}
    .panel-title {{ font-size: 18px; font-weight: 700; margin-bottom: 10px; }}
    .chart {{ width: 100%; height: 380px; display: block; }}
    .legend {{ display: flex; gap: 18px; color: var(--muted); font-size: 13px; margin-top: 8px; }}
    .legend span::before {{ content: ""; display: inline-block; width: 22px; height: 3px; margin-right: 7px; vertical-align: middle; background: var(--long); }}
    .legend span:last-child::before {{ background: var(--bench); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 10px 8px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ color: var(--muted); font-size: 12px; font-weight: 600; }}
    .right {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .empty {{ padding: 24px; color: var(--muted); }}
    @media (max-width: 760px) {{
      header, main {{ padding: 16px; }}
      .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .chart {{ height: 300px; }}
      table {{ font-size: 13px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Stock Long Candidates</h1>
    <div class="sub">{subtitle}</div>
  </header>
  <main>
    <section class="stats">
      <div class="stat"><div class="label">Long annualized</div><div class="value">{_pct(data.get('annualized_long_return'))}</div></div>
      <div class="stat"><div class="label">S&P 500 2025</div><div class="value">{_pct(data.get('sp500_return_2025'))}</div></div>
      <div class="stat"><div class="label">Top-5 precision</div><div class="value">{_pct(data.get('long_precision_1pct'))}</div></div>
      <div class="stat"><div class="label">Hit-rate</div><div class="value">{_pct(data.get('long_hit_rate'))}</div></div>
    </section>
    <section class="panel">
      <div class="panel-title">Long strategy vs S&P 500, 2025</div>
      {chart}
      <div class="legend"><span>Long strategy</span><span>S&P 500</span></div>
    </section>
    <section class="panel">
      <div class="panel-title">Current top-5 long candidates</div>
      {candidates_html}
    </section>
  </main>
</body>
</html>
"""


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    try:
        data = build_dashboard_data(top_n=5)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _render_dashboard(data)


@app.get("/dashboard-data")
def dashboard_data() -> dict:
    try:
        return build_dashboard_data(top_n=5)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/train")
def train_models(
    tickers: str | None = Query(
        default=None,
        description="Comma-separated training tickers. Default is S&P 500.",
    ),
    start: str = Query(default=TRAIN_START),
) -> dict:
    symbols = parse_tickers(tickers)
    if not symbols:
        raise HTTPException(status_code=400, detail="No tickers selected")

    try:
        result = train_and_save_models(symbols, start=start)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    save_model_training_run(
        model_version=result["model_version"],
        model_name=result["model_name"],
        horizon_days=result["horizon_days"],
        threshold=result["threshold"],
        tickers=",".join(result["training_tickers"]),
        period=f"{result['start']}..{result['end'] or 'latest'}",
        trained_samples=result["trained_samples"],
        artifact_path=result["artifact_path"],
        validation_metrics=json.dumps(result["validation"]),
    )
    return result


@app.get("/model")
def get_model_info() -> dict:
    try:
        trained = load_latest_models()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return trained.metadata


@app.get("/price/{symbol}")
def get_price(
    symbol: str,
    interval: str = Query(default="1d"),
    start: str | None = Query(default=None),
    end: str | None = Query(default=None),
) -> dict:
    symbol = symbol.upper()
    interval = interval.lower()

    if interval not in MAX_LOOKBACK or interval == "30m":
        raise HTTPException(status_code=400, detail=f"Invalid interval '{interval}'")

    max_days = MAX_LOOKBACK[interval]
    today = date.today()
    try:
        end_dt = datetime.strptime(end, "%Y-%m-%d").date() if end else today
        end_dt = min(end_dt, today)
        if start:
            start_dt = datetime.strptime(start, "%Y-%m-%d").date()
        else:
            default_days = max_days if max_days else 30
            start_dt = today - timedelta(days=default_days)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Dates must be YYYY-MM-DD") from exc

    if max_days and (today - start_dt).days > max_days:
        start_dt = today - timedelta(days=max_days)
    if start_dt >= end_dt:
        raise HTTPException(status_code=400, detail="start must be before end")

    ticker = yf.Ticker(symbol)
    data = ticker.history(
        interval=interval,
        start=start_dt.strftime("%Y-%m-%d"),
        end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
    )
    if data.empty:
        raise HTTPException(status_code=404, detail=f"No data found for '{symbol}'")

    last = data.iloc[-1]
    info = ticker.info
    quote_ts = info.get("regularMarketTime")
    quote_time = (
        datetime.fromtimestamp(quote_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if quote_ts
        else None
    )
    fmt = _fmt(interval)
    history = [
        {
            "date": _strdate(idx, fmt),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
        }
        for idx, row in data.iterrows()
    ]

    response = {
        "symbol": symbol,
        "close": round(float(last["Close"]), 2),
        "close_date": _strdate(data.index[-1], fmt),
        "bid": info.get("bid"),
        "ask": info.get("ask"),
        "quote_time": quote_time,
        "history": history,
    }
    save_price_request(symbol, interval, response["close"], response["close_date"])
    return response


@app.get("/candidates")
def get_candidates(
    tickers: str | None = Query(
        default=None,
        description="Comma-separated tickers. Default is S&P 500.",
    ),
    top_n: int = Query(default=5, ge=1, le=20),
    period: str = Query(default="90d"),
) -> dict:
    symbols = parse_tickers(tickers)
    if not symbols:
        raise HTTPException(status_code=400, detail="No tickers selected")

    try:
        response, long_rows, short_rows = score_candidates_for_storage(symbols, top_n=top_n, period=period)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_id = create_candidate_run(
        horizon_days=HORIZON_DAYS,
        threshold=THRESHOLD,
        tickers=",".join(symbols),
        model_name=response["model_name"],
        model_version=response["model_version"],
    )
    save_candidates(run_id, "long", long_rows)
    save_candidates(run_id, "short", short_rows)
    response["run_id"] = run_id
    return response


@app.get("/watchlist")
def get_watchlist() -> dict:
    tickers = get_sp500_tickers()
    return {"source": "S&P 500", "count": len(tickers), "tickers": tickers}


@app.get("/history")
def get_history(limit: int = Query(default=20, ge=1, le=100)) -> dict:
    return {
        "price_requests": recent_price_requests(limit),
        "candidate_runs": recent_candidate_runs(limit),
        "model_training_runs": recent_model_training_runs(limit),
    }
