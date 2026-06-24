import json
import pickle
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


WINDOW_DAYS = 7
N_FEATURES = 5
HORIZON_DAYS = 7
LONG_RISE_THRESHOLD = 0.01
SHORT_DROP_THRESHOLD = 0.02
THRESHOLD = LONG_RISE_THRESHOLD
MODEL_NAME = "linear_price_regression"
TRAIN_START = "2015-01-01"
VALIDATION_START = date(2025, 1, 1)
VALIDATION_END = date(2025, 12, 31)
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
LATEST_MODEL_PATH = MODEL_DIR / "latest.pkl"
CURRENT_ROWS_CACHE_TTL_SECONDS = 600
_CURRENT_ROWS_CACHE: dict[tuple[tuple[str, ...], str], tuple[float, list[dict]]] = {}

RETURN_FEATURE_NAMES = [f"return_week_{idx + 1}" for idx in range(N_FEATURES)]
FEATURE_NAMES = ["last_close", *RETURN_FEATURE_NAMES]
REGRESSION_MODEL_PARAMS = {
    "ridge": {"alpha": 1.0},
    "lasso": {"alpha": 0.0001, "max_iter": 10000},
    "elasticnet": {"alpha": 0.0001, "l1_ratio": 0.5, "max_iter": 10000},
}

FALLBACK_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "BRK-B",
    "AVGO",
    "JPM",
    "LLY",
    "V",
    "UNH",
    "XOM",
    "MA",
    "COST",
    "HD",
    "PG",
    "NFLX",
    "BAC",
    "KO",
    "CRM",
    "AMD",
    "PEP",
    "WMT",
]


@dataclass
class ModelDataset:
    x_train: np.ndarray
    y_price_train: np.ndarray
    x_val: np.ndarray
    y_price_val: np.ndarray
    validation_rows: list[dict]
    current_rows: list[dict]
    train_rows_by_ticker: dict[str, int]
    validation_rows_by_ticker: dict[str, int]


@dataclass
class TrainedModels:
    model: Pipeline
    metadata: dict


def get_sp500_tickers() -> list[str]:
    try:
        data = pd.read_csv(
            "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
        )
        symbols = data["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
        return sorted(set(symbols))
    except Exception:
        try:
            tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
            symbols = tables[0]["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
            return sorted(set(symbols))
        except Exception:
            return FALLBACK_TICKERS


def parse_tickers(raw: str | None) -> list[str]:
    if not raw:
        return get_sp500_tickers()
    result = []
    for item in raw.replace(";", ",").split(","):
        symbol = item.strip().upper().replace(".", "-")
        if symbol and symbol not in result:
            result.append(symbol)
    return result


def _download_close_prices(
    tickers: list[str],
    start: str | None = None,
    end: str | None = None,
    period: str | None = None,
    chunk_size: int = 80,
) -> pd.DataFrame:
    frames = []
    for idx in range(0, len(tickers), chunk_size):
        chunk = tickers[idx : idx + chunk_size]
        kwargs = {
            "tickers": chunk,
            "interval": "1d",
            "auto_adjust": True,
            "progress": False,
            "group_by": "column",
            "threads": True,
        }
        if period:
            kwargs["period"] = period
        else:
            kwargs["start"] = start
            kwargs["end"] = end

        data = yf.download(**kwargs)
        if data.empty:
            continue

        close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
        if isinstance(close, pd.Series):
            close = close.to_frame(name=chunk[0])
        if len(chunk) == 1 and list(close.columns) == ["Close"]:
            close.columns = chunk
        frames.append(close)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, axis=1)
    result = result.loc[:, ~result.columns.duplicated()]
    return result.dropna(axis=1, how="all").sort_index()


def _row_date(value) -> date:
    if hasattr(value, "date"):
        return value.date()
    return pd.Timestamp(value).date()


def _feature_vector(values: np.ndarray, end_pos: int) -> list[float]:
    returns = [
        float(values[end_pos - idx * WINDOW_DAYS] / values[end_pos - (idx + 1) * WINDOW_DAYS] - 1.0)
        for idx in range(N_FEATURES)
    ]
    return [float(values[end_pos]), *returns]


def _build_dataset(close_prices: pd.DataFrame) -> ModelDataset:
    x_train: list[list[float]] = []
    y_price_train: list[float] = []
    x_val: list[list[float]] = []
    y_price_val: list[float] = []
    validation_rows: list[dict] = []
    current_rows: list[dict] = []
    train_rows_by_ticker: dict[str, int] = {}
    validation_rows_by_ticker: dict[str, int] = {}

    min_end_pos = WINDOW_DAYS * N_FEATURES

    for symbol in close_prices.columns:
        close = close_prices[symbol].dropna().astype(float)
        if len(close) < min_end_pos + HORIZON_DAYS + 20:
            continue

        values = close.to_numpy(dtype=float)
        dates = np.array([_row_date(index_value) for index_value in close.index])
        train_count = 0
        val_count = 0

        for end_pos in range(min_end_pos, len(values) - HORIZON_DAYS):
            signal_date = dates[end_pos]
            result_date = dates[end_pos + HORIZON_DAYS]
            features = _feature_vector(values, end_pos)
            future_close = float(values[end_pos + HORIZON_DAYS])
            last_close = float(values[end_pos])
            future_return = future_close / last_close - 1.0
            if any(np.isnan(features)) or np.isnan(future_close) or np.isnan(future_return):
                continue

            if result_date < VALIDATION_START:
                x_train.append(features)
                y_price_train.append(future_close)
                train_count += 1
            elif VALIDATION_START <= signal_date <= VALIDATION_END and result_date <= VALIDATION_END:
                x_val.append(features)
                y_price_val.append(future_close)
                validation_rows.append(
                    {
                        "symbol": symbol,
                        "signal_date": signal_date.isoformat(),
                        "result_date": result_date.isoformat(),
                        "last_close": last_close,
                        "future_close": future_close,
                        "future_return": future_return,
                        "features": features,
                    }
                )
                val_count += 1

        if train_count:
            train_rows_by_ticker[symbol] = train_count
        if val_count:
            validation_rows_by_ticker[symbol] = val_count

        current_rows.append(
            {
                "symbol": symbol,
                "features": _feature_vector(values, len(values) - 1),
                "last_close": float(values[-1]),
            }
        )

    return ModelDataset(
        x_train=np.array(x_train),
        y_price_train=np.array(y_price_train),
        x_val=np.array(x_val),
        y_price_val=np.array(y_price_val),
        validation_rows=validation_rows,
        current_rows=current_rows,
        train_rows_by_ticker=train_rows_by_ticker,
        validation_rows_by_ticker=validation_rows_by_ticker,
    )


def _candidate_row(row: dict, predicted_close: float, predicted_return: float, rank: int) -> dict:
    return {
        "rank": rank,
        "symbol": row["symbol"],
        "predicted_close": round(float(predicted_close), 2),
        "predicted_return": round(float(predicted_return), 4),
        "probability": round(float(predicted_return), 4),
        "last_close": round(float(row["last_close"]), 2),
        "features": {
            FEATURE_NAMES[idx]: round(float(value), 4)
            for idx, value in enumerate(row["features"])
        },
        "features_json": json.dumps(row["features"]),
    }


def _fit_regression_models(x: np.ndarray, y: np.ndarray) -> dict[str, Pipeline]:
    configs = {
        "ridge": Ridge(**REGRESSION_MODEL_PARAMS["ridge"]),
        "lasso": Lasso(**REGRESSION_MODEL_PARAMS["lasso"]),
        "elasticnet": ElasticNet(**REGRESSION_MODEL_PARAMS["elasticnet"]),
    }
    models = {}
    for name, regressor in configs.items():
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("regressor", regressor),
            ]
        )
        model.fit(x, y)
        models[name] = model
    return models


def _rank_regression_candidates(
    model: Pipeline,
    current_rows: list[dict],
    top_n: int,
) -> tuple[list[dict], list[dict]]:
    if not current_rows:
        return [], []

    x_current = np.array([row["features"] for row in current_rows])
    predicted_close = model.predict(x_current)
    scored = []
    for row, pred_close in zip(current_rows, predicted_close, strict=False):
        predicted_return = float(pred_close / row["last_close"] - 1.0)
        scored.append((row, float(pred_close), predicted_return))

    long_scored = sorted(
        [item for item in scored if item[2] > LONG_RISE_THRESHOLD],
        key=lambda item: item[2],
        reverse=True,
    )[:top_n]
    short_scored = sorted(
        [item for item in scored if item[2] < -SHORT_DROP_THRESHOLD],
        key=lambda item: item[2],
    )[:top_n]

    long_rows = [_candidate_row(row, pred_close, pred_return, rank) for rank, (row, pred_close, pred_return) in enumerate(long_scored, 1)]
    short_rows = [_candidate_row(row, pred_close, pred_return, rank) for rank, (row, pred_close, pred_return) in enumerate(short_scored, 1)]
    return long_rows, short_rows


def _compound_return(period_returns: list[float]) -> float:
    if not period_returns:
        return 0.0
    return float(np.prod([1.0 + value for value in period_returns]) - 1.0)


def _annualize_compounded_return(total_return: float, periods: int) -> float:
    if periods <= 0:
        return 0.0
    years = periods * HORIZON_DAYS / 252
    if years <= 0 or total_return <= -1:
        return total_return
    return float((1.0 + total_return) ** (1.0 / years) - 1.0)


def _sp500_return_2025() -> float | None:
    data = yf.download(
        "^GSPC",
        start=VALIDATION_START.isoformat(),
        end="2026-01-01",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if data.empty:
        return None
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()
    if len(close) < 2:
        return None
    return float(close.iloc[-1] / close.iloc[0] - 1.0)


def _linear_feature_importance(model: Pipeline, x_values: np.ndarray) -> dict:
    regressor = model.named_steps["regressor"]
    if not hasattr(regressor, "coef_"):
        return {}
    return {
        name: round(float(value), 4)
        for name, value in sorted(
            zip(FEATURE_NAMES, regressor.coef_, strict=False),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
    }


def _linear_shap_importance(model: Pipeline, x_values: np.ndarray) -> dict:
    if len(x_values) == 0:
        return {}
    regressor = model.named_steps["regressor"]
    if not hasattr(regressor, "coef_"):
        return {}
    scaler = model.named_steps["scaler"]
    transformed = scaler.transform(x_values)
    shap_values = transformed * regressor.coef_
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)
    return {
        name: {
            "mean_abs_price_impact": round(float(mean_abs[idx]), 4),
            "mean_signed_price_impact": round(float(mean_signed[idx]), 4),
        }
        for idx, name in enumerate(FEATURE_NAMES)
    }


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mape": round(float(np.mean(np.abs((y_true - y_pred) / y_true))), 4),
    }


def _evaluate_strategy(
    validation_df: pd.DataFrame,
    model: Pipeline,
    top_n: int,
) -> dict:
    predictions = model.predict(np.array(validation_df["features"].tolist()))
    df = validation_df.copy()
    df["predicted_close"] = predictions
    df["predicted_return"] = df["predicted_close"] / df["last_close"] - 1.0

    strategy_rows = []
    non_overlapping_rows = []
    selected_long_features = []
    selected_short_features = []
    signal_dates = sorted(df["signal_date"].unique())
    last_signal_pos = -HORIZON_DAYS

    for signal_date, group in df.groupby("signal_date"):
        long_picks = group[group["predicted_return"] > LONG_RISE_THRESHOLD].nlargest(top_n, "predicted_return")
        short_picks = group[group["predicted_return"] < -SHORT_DROP_THRESHOLD].nsmallest(top_n, "predicted_return")

        long_return = float(long_picks["future_return"].mean()) if len(long_picks) else 0.0
        short_asset_return = float(short_picks["future_return"].mean()) if len(short_picks) else 0.0
        short_pnl_return = -short_asset_return
        strategy_return = 0.5 * long_return + 0.5 * short_pnl_return

        selected_long_features.extend(long_picks["features"].tolist())
        selected_short_features.extend(short_picks["features"].tolist())

        row = {
            "signal_date": signal_date,
            "long_count": int(len(long_picks)),
            "short_count": int(len(short_picks)),
            "long_return_7d": long_return,
            "short_asset_return_7d": short_asset_return,
            "short_pnl_return_7d": short_pnl_return,
            "strategy_return_7d": strategy_return,
            "long_hit_rate": float((long_picks["future_return"] > 0).mean()) if len(long_picks) else 0.0,
            "short_hit_rate": float((short_picks["future_return"] < 0).mean()) if len(short_picks) else 0.0,
            "long_precision_1pct": float((long_picks["future_return"] > LONG_RISE_THRESHOLD).mean())
            if len(long_picks)
            else 0.0,
            "short_precision_2pct": float((short_picks["future_return"] < -SHORT_DROP_THRESHOLD).mean())
            if len(short_picks)
            else 0.0,
        }
        strategy_rows.append(row)

        signal_pos = signal_dates.index(signal_date)
        if signal_pos - last_signal_pos >= HORIZON_DAYS:
            non_overlapping_rows.append(row)
            last_signal_pos = signal_pos

    strategy_df = pd.DataFrame(strategy_rows)
    non_overlapping_df = pd.DataFrame(non_overlapping_rows)
    rebalance_periods = int(len(non_overlapping_df))
    long_compounded = _compound_return(non_overlapping_df["long_return_7d"].tolist())
    short_compounded = _compound_return(non_overlapping_df["short_pnl_return_7d"].tolist())
    strategy_compounded = _compound_return(non_overlapping_df["strategy_return_7d"].tolist())

    return {
        "top5_quality": {
            "avg_long_candidates_per_date": round(float(strategy_df["long_count"].mean()), 2),
            "avg_short_candidates_per_date": round(float(strategy_df["short_count"].mean()), 2),
            "long_precision_1pct": round(float(strategy_df["long_precision_1pct"].mean()), 4),
            "short_precision_2pct": round(float(strategy_df["short_precision_2pct"].mean()), 4),
            "long_hit_rate": round(float(strategy_df["long_hit_rate"].mean()), 4),
            "short_hit_rate": round(float(strategy_df["short_hit_rate"].mean()), 4),
            "mean_long_return_7d": round(float(strategy_df["long_return_7d"].mean()), 4),
            "mean_short_asset_return_7d": round(float(strategy_df["short_asset_return_7d"].mean()), 4),
            "mean_short_pnl_return_7d_before_costs": round(float(strategy_df["short_pnl_return_7d"].mean()), 4),
            "mean_long_short_return_7d_before_costs": round(float(strategy_df["strategy_return_7d"].mean()), 4),
        },
        "financial": {
            "top_n": top_n,
            "rebalance_periods": rebalance_periods,
            "compounded_long_return_2025": round(long_compounded, 4),
            "compounded_short_return_2025_before_costs": round(short_compounded, 4),
            "compounded_long_short_return_2025_before_costs": round(strategy_compounded, 4),
            "annualized_long_return": round(_annualize_compounded_return(long_compounded, rebalance_periods), 4),
            "annualized_short_return_before_costs": round(
                _annualize_compounded_return(short_compounded, rebalance_periods), 4
            ),
            "annualized_long_short_return_before_costs": round(
                _annualize_compounded_return(strategy_compounded, rebalance_periods), 4
            ),
        },
        "feature_importance": {
            "coefficients": _linear_feature_importance(model, np.array(validation_df["features"].tolist())),
            "long_top5_linear_shap": _linear_shap_importance(model, np.array(selected_long_features)),
            "short_top5_linear_shap": _linear_shap_importance(model, np.array(selected_short_features)),
        },
    }


def _validation_metrics(dataset: ModelDataset, models: dict[str, Pipeline], top_n: int = 5) -> dict:
    if len(dataset.x_val) == 0:
        return {}

    validation_df = pd.DataFrame(dataset.validation_rows)
    sp500_return = _sp500_return_2025()
    by_model = {}
    best_model_name = None
    best_score = -np.inf

    for name, model in models.items():
        y_pred = model.predict(dataset.x_val)
        strategy = _evaluate_strategy(validation_df, model, top_n)
        metrics = {
            "regression": _regression_metrics(dataset.y_price_val, y_pred),
            **strategy,
        }
        by_model[name] = metrics
        score = metrics["financial"]["annualized_long_return"]
        if score > best_score:
            best_score = score
            best_model_name = name

    selected = by_model[best_model_name]
    selected["financial"]["sp500_return_2025"] = None if sp500_return is None else round(sp500_return, 4)
    selected["financial"]["notes"] = (
        "Short returns use price PnL = -underlying return on non-overlapping 7-trading-day "
        "rebalances. Borrow fees, margin interest, recalls, slippage and hard-to-borrow constraints "
        "are not included."
    )

    return {
        "validation_period": f"{VALIDATION_START.isoformat()}..{VALIDATION_END.isoformat()}",
        "validation_samples": int(len(dataset.x_val)),
        "selection_scope": (
            f"user-facing long-only strategy: filter predicted return > +{LONG_RISE_THRESHOLD:.0%}, "
            f"then take top {top_n}. Short candidates are calculated internally for diagnostics."
        ),
        "model_selection_metric": "annualized_long_return",
        "selected_model": best_model_name,
        "model_comparison": by_model,
        **selected,
    }


def _sp500_close_2025() -> pd.Series:
    data = yf.download(
        "^GSPC",
        start=VALIDATION_START.isoformat(),
        end="2026-01-01",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if data.empty:
        return pd.Series(dtype=float)
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna().astype(float)
    close.index = [_row_date(index_value).isoformat() for index_value in close.index]
    return close


def _close_on_or_before(close: pd.Series, date_value: str) -> float | None:
    if close.empty:
        return None
    eligible = close.loc[close.index <= date_value]
    if eligible.empty:
        return None
    return float(eligible.iloc[-1])


def _long_strategy_curve(
    validation_rows: list[dict],
    model: Pipeline,
    top_n: int = 5,
) -> list[dict]:
    if not validation_rows:
        return []

    validation_df = pd.DataFrame(validation_rows)
    predictions = model.predict(np.array(validation_df["features"].tolist()))
    validation_df["predicted_close"] = predictions
    validation_df["predicted_return"] = validation_df["predicted_close"] / validation_df["last_close"] - 1.0

    sp500_close = _sp500_close_2025()
    signal_dates = sorted(validation_df["signal_date"].unique())
    last_signal_pos = -HORIZON_DAYS
    strategy_value = 1.0
    sp500_value = 1.0
    curve = []

    for signal_date, group in validation_df.groupby("signal_date"):
        signal_pos = signal_dates.index(signal_date)
        if signal_pos - last_signal_pos < HORIZON_DAYS:
            continue

        picks = group[group["predicted_return"] > LONG_RISE_THRESHOLD].nlargest(top_n, "predicted_return")
        result_date = str(group["result_date"].max())
        long_return = float(picks["future_return"].mean()) if len(picks) else 0.0
        strategy_value *= 1.0 + long_return

        sp500_signal = _close_on_or_before(sp500_close, str(signal_date))
        sp500_result = _close_on_or_before(sp500_close, result_date)
        sp500_return = (
            float(sp500_result / sp500_signal - 1.0)
            if sp500_signal and sp500_result
            else 0.0
        )
        sp500_value *= 1.0 + sp500_return

        curve.append(
            {
                "signal_date": str(signal_date),
                "result_date": result_date,
                "strategy_value": round(strategy_value, 4),
                "sp500_value": round(sp500_value, 4),
                "long_return_7d": round(long_return, 4),
                "sp500_return_7d": round(sp500_return, 4),
                "candidate_count": int(len(picks)),
            }
        )
        last_signal_pos = signal_pos

    return curve


def build_dashboard_data(top_n: int = 5) -> dict:
    trained = load_latest_models()
    metadata = trained.metadata
    curve = metadata.get("validation", {}).get("long_strategy_curve")

    if not curve:
        close_prices = _download_close_prices(metadata["training_tickers"], start=metadata.get("start", TRAIN_START))
        dataset = _build_dataset(close_prices)
        curve = _long_strategy_curve(dataset.validation_rows, trained.model, top_n)

    long_candidates = metadata.get("dashboard_long_candidates")
    prediction_horizon = f"next {HORIZON_DAYS} trading days"
    if not long_candidates:
        response, _, _ = score_candidates_for_storage(metadata["training_tickers"], top_n=top_n)
        long_candidates = response["long_candidates"]
        prediction_horizon = response["prediction_horizon"]

    validation = metadata.get("validation", {})
    financial = validation.get("financial", {})
    top5_quality = validation.get("top5_quality", {})

    return {
        "model_version": metadata["model_version"],
        "selected_model": metadata.get("selected_model"),
        "prediction_horizon": prediction_horizon,
        "validation_period": validation.get("validation_period"),
        "annualized_long_return": financial.get("annualized_long_return"),
        "sp500_return_2025": financial.get("sp500_return_2025"),
        "long_precision_1pct": top5_quality.get("long_precision_1pct"),
        "long_hit_rate": top5_quality.get("long_hit_rate"),
        "curve": curve,
        "long_candidates": long_candidates,
    }


def train_and_save_models(
    tickers: list[str],
    start: str = TRAIN_START,
    end: str | None = None,
) -> dict:
    close_prices = _download_close_prices(tickers, start=start, end=end)
    if len(tickers) > 100 and len(close_prices.columns) < int(len(tickers) * 0.8):
        raise ValueError(
            f"Only {len(close_prices.columns)} of {len(tickers)} requested tickers were downloaded. "
            "Refusing to overwrite the latest model with a partial universe."
        )
    dataset = _build_dataset(close_prices)
    if len(dataset.x_train) == 0:
        raise ValueError("No usable training data for selected tickers")

    models = _fit_regression_models(dataset.x_train, dataset.y_price_train)
    validation = _validation_metrics(dataset, models, top_n=5)
    if not validation:
        raise ValueError("No usable validation data for 2025 for selected tickers")
    selected_model_name = validation["selected_model"]
    selected_model = models[selected_model_name]
    validation["long_strategy_curve"] = _long_strategy_curve(dataset.validation_rows, selected_model, top_n=5)
    dashboard_long_candidates, _ = _rank_regression_candidates(selected_model, dataset.current_rows, top_n=5)
    model_version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    metadata = {
        "model_name": MODEL_NAME,
        "selected_model": selected_model_name,
        "model_version": model_version,
        "feature_description": "Current close price plus five 7-trading-day returns.",
        "model_candidates": REGRESSION_MODEL_PARAMS,
        "user_strategy": "long_only",
        "target": f"future close price in {HORIZON_DAYS} trading days",
        "target_long": f"predicted 7-trading-day return > +{LONG_RISE_THRESHOLD:.0%}",
        "target_short": f"predicted 7-trading-day return < -{SHORT_DROP_THRESHOLD:.0%}",
        "trained_samples": int(len(dataset.x_train)),
        "validation_samples": int(len(dataset.x_val)),
        "rows_per_ticker": {
            "mean_train": round(float(np.mean(list(dataset.train_rows_by_ticker.values()))), 2)
            if dataset.train_rows_by_ticker
            else 0,
            "min_train": min(dataset.train_rows_by_ticker.values()) if dataset.train_rows_by_ticker else 0,
            "max_train": max(dataset.train_rows_by_ticker.values()) if dataset.train_rows_by_ticker else 0,
            "mean_validation": round(float(np.mean(list(dataset.validation_rows_by_ticker.values()))), 2)
            if dataset.validation_rows_by_ticker
            else 0,
        },
        "training_tickers": list(close_prices.columns),
        "start": start,
        "end": end,
        "horizon_days": HORIZON_DAYS,
        "long_rise_threshold": LONG_RISE_THRESHOLD,
        "short_drop_threshold": SHORT_DROP_THRESHOLD,
        "threshold": LONG_RISE_THRESHOLD,
        "dashboard_long_candidates": [
            {k: v for k, v in row.items() if k not in {"features_json", "probability"}}
            for row in dashboard_long_candidates
        ],
        "validation": validation,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    versioned_path = MODEL_DIR / f"{MODEL_NAME}_{model_version}.pkl"
    artifact = {
        "model": selected_model,
        "all_models": models,
        "metadata": metadata,
    }
    with versioned_path.open("wb") as file:
        pickle.dump(artifact, file)
    with LATEST_MODEL_PATH.open("wb") as file:
        pickle.dump(artifact, file)

    return {**metadata, "artifact_path": str(versioned_path)}


def load_latest_models() -> TrainedModels:
    if not LATEST_MODEL_PATH.exists():
        raise FileNotFoundError("Model is not trained yet. Restart FastAPI with AUTO_TRAIN_ON_START=true.")
    with LATEST_MODEL_PATH.open("rb") as file:
        artifact = pickle.load(file)
    if "model" not in artifact:
        raise FileNotFoundError("Latest model uses the old classifier format. Retrain the regression model.")
    return TrainedModels(
        model=artifact["model"],
        metadata=artifact["metadata"],
    )


def download_current_rows(tickers: list[str], period: str = "90d") -> list[dict]:
    cache_key = (tuple(tickers), period)
    cached = _CURRENT_ROWS_CACHE.get(cache_key)
    if cached and time() - cached[0] < CURRENT_ROWS_CACHE_TTL_SECONDS:
        return cached[1]

    close_prices = _download_close_prices(tickers, period=period)
    if close_prices.empty:
        return []

    current_rows = []
    min_end_pos = WINDOW_DAYS * N_FEATURES
    for symbol in close_prices.columns:
        close = close_prices[symbol].dropna().astype(float)
        if len(close) <= min_end_pos:
            continue
        values = close.to_numpy(dtype=float)
        current_rows.append(
            {
                "symbol": symbol,
                "features": _feature_vector(values, len(values) - 1),
                "last_close": float(values[-1]),
            }
        )
    _CURRENT_ROWS_CACHE[cache_key] = (time(), current_rows)
    return current_rows


def score_candidates_for_storage(
    tickers: list[str],
    top_n: int = 5,
    period: str = "90d",
) -> tuple[dict, list[dict], list[dict]]:
    trained = load_latest_models()
    current_rows = download_current_rows(tickers, period)
    if not current_rows:
        raise ValueError("No usable market data for selected tickers")

    long_rows, short_rows = _rank_regression_candidates(trained.model, current_rows, top_n)

    response = {
        **trained.metadata,
        "prediction_horizon": f"next {HORIZON_DAYS} trading days",
        "scored_tickers_count": len(current_rows),
        "scored_tickers": [row["symbol"] for row in current_rows],
        "long_candidates": [
            {k: v for k, v in row.items() if k not in {"features_json", "probability"}}
            for row in long_rows
        ],
        "short_candidates": [
            {k: v for k, v in row.items() if k not in {"features_json", "probability"}}
            for row in short_rows
        ],
        "short_candidates_low_long": [],
    }
    return response, long_rows, short_rows
