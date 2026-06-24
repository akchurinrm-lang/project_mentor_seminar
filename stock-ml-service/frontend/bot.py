import asyncio
import os

import httpx
from dotenv import load_dotenv
from telegram import ReplyKeyboardMarkup, Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters


load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
WEB_URL = os.getenv("WEB_URL", API_URL).rstrip("/")
MENU = ReplyKeyboardMarkup([["Long candidates"], ["AAPL", "MSFT", "NVDA"]], resize_keyboard=True)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Send a ticker like AAPL, or press Long candidates.",
        reply_markup=MENU,
    )


async def price(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    symbol = update.message.text.strip().upper()
    await update.message.reply_text(f"Fetching {symbol} through FastAPI...")
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(f"{API_URL}/price/{symbol}")
    if response.status_code != 200:
        await update.message.reply_text(f"API error: {response.text[:300]}")
        return

    data = response.json()
    await update.message.reply_text(
        f"*{data['symbol']}*\n"
        f"Close: `${data['close']:.2f}` on `{data['close_date']}`\n"
        f"Bid: `{data['bid'] if data['bid'] else 'n/a'}`\n"
        f"Ask: `{data['ask'] if data['ask'] else 'n/a'}`\n"
        f"Quote time: `{data['quote_time'] or 'n/a'}`",
        parse_mode="Markdown",
    )


def _format_candidate_block(title: str, rows: list[dict]) -> str:
    lines = [f"*{title}*"]
    if not rows:
        lines.append("No candidates passed the threshold.")
        return "\n".join(lines)

    for row in rows:
        lines.append(
            f"{row['rank']}. `{row['symbol']}` - predicted return `{row['predicted_return']:.2%}`, "
            f"predicted close `${row['predicted_close']:.2f}`, last close `${row['last_close']:.2f}`"
        )
    return "\n".join(lines)


def _format_validation_metrics(data: dict) -> str:
    validation = data.get("validation") or {}
    regression = validation.get("regression") or {}
    financial = validation.get("financial") or {}
    top5 = validation.get("top5_quality") or {}

    def pct(value) -> str:
        return "n/a" if value is None else f"{value:.2%}"

    def num(value) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    return "\n".join(
        [
            "*Validation 2025*",
            f"RMSE: `{num(regression.get('rmse'))}`, MAE: `{num(regression.get('mae'))}`, R2: `{num(regression.get('r2'))}`",
            f"Top-5 long >1% precision: `{pct(top5.get('long_precision_1pct'))}`",
            f"Top-5 long avg 7d: `{pct(top5.get('mean_long_return_7d'))}`",
            f"Long annualized: `{pct(financial.get('annualized_long_return'))}`",
            f"S&P 500 2025: `{pct(financial.get('sp500_return_2025'))}`",
            f"Long hit-rate: `{pct(top5.get('long_hit_rate'))}`",
        ]
    )


async def candidates(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Scoring long candidates with the latest trained model...")
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.get(f"{API_URL}/candidates")
    if response.status_code == 404:
        await update.message.reply_text("Model is not trained yet. Run POST /train in FastAPI first.")
        return
    if response.status_code != 200:
        await update.message.reply_text(f"API error: {response.text[:300]}")
        return

    data = response.json()
    blocks = [
        _format_candidate_block("Candidates long", data["long_candidates"]),
    ]
    blocks.extend(
        [
            _format_validation_metrics(data),
            f"Prediction horizon: `{data['prediction_horizon']}`",
            f"Web dashboard: {WEB_URL}/dashboard",
        ]
    )
    text = "\n\n".join(blocks)
    await update.message.reply_text(text, parse_mode="Markdown")


async def route_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = update.message.text.strip().lower()
    if text in {"hello", "hi", "start"}:
        await start(update, context)
    elif "candidate" in text or "long" in text:
        await candidates(update, context)
    else:
        await price(update, context)


async def main() -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    app = (
        ApplicationBuilder()
        .token(token)
        .connect_timeout(30)
        .read_timeout(30)
        .write_timeout(30)
        .pool_timeout(30)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("candidates", candidates))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, route_text))

    await app.initialize()
    await app.start()
    await app.updater.start_polling(drop_pending_updates=True)
    try:
        await asyncio.Event().wait()
    finally:
        await app.updater.stop()
        await app.stop()
        await app.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
