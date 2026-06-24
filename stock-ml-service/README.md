# Stock Long Candidate Bot

Учебный проект с разделением на backend и frontend.

- Telegram bot: [@test_bot_forproj_hello_bot](https://t.me/test_bot_forproj_hello_bot)
- Backend: FastAPI.
- Frontend: Telegram bot, который обращается к FastAPI.
- Web: FastAPI dashboard с графиком стратегии и таблицей рекомендаций.
- Market data: yfinance.
- ML: Ridge / Lasso / ElasticNet регрессия цены.
- Training: при старте FastAPI модель обучается один раз на S&P 500; кандидаты считаются уже по сохраненной модели.
- DB: SQLite для истории запросов и запусков скоринга.
- Docker: `docker-compose.yml` для запуска backend и bot.

## Демо

Telegram bot показывает текущие top-5 long-кандидаты, validation-метрики и ссылку на web dashboard.

![Telegram bot demo](docs/images/telegram-bot-demo.png)

Web dashboard показывает прибыльность long-стратегии против S&P 500 за 2025 год и текущие рекомендации.

![Web dashboard demo](docs/images/web-dashboard-demo.png)

## Идея ML

Модель предсказывает будущую цену закрытия акции через 7 торговых дней.
После этого backend переводит прогноз цены в ожидаемую доходность:

```text
predicted_return = predicted_close / last_close - 1
```

Дальше применяется пользовательская продуктовая логика:

- `candidates long` - акции, где ожидаемый рост больше `+1%`, затем top-5 по максимальному ожидаемому росту.

Short-расчеты в backend оставлены как внутренний диагностический эксперимент, но пользователю в Telegram bot не выводятся.

При обучении сравниваются три линейные модели:

```text
Ridge(alpha=1.0)
Lasso(alpha=0.0001, max_iter=10000)
ElasticNet(alpha=0.0001, l1_ratio=0.5, max_iter=10000)
```

Выбранной считается модель с лучшей annualized long return на validation-логике top-5.

Фичи - шесть чисел:

1. текущая цена закрытия;
2. доходность за последние 7 торговых дней;
3. доходность за предыдущие 7 торговых дней;
4. доходность за 7 дней перед ними;
5. еще одно предыдущее 7-дневное окно;
6. еще одно предыдущее 7-дневное окно.

При старте backend берет актуальный список S&P 500 из публичного CSV `datasets/s-and-p-500-companies`, скачивает дневные цены через `yfinance`, обучает модель на данных до 2025 года и валидирует на 2025 году.
После обучения backend сохраняет модель в `models/latest.pkl`.
Endpoint `/candidates` уже не переобучает модель, а только загружает последнюю версию, считает текущие фичи и возвращает:

- топ 5 `candidates long` для пользовательского сценария;
- внутренние short-кандидаты в API для диагностики, без вывода в Telegram bot.

## Роль FastAPI

FastAPI - это backend-слой между Telegram bot и ML/данными:

- при старте или через `POST /train` обучает модель и сохраняет артефакт;
- через `/candidates` отдает top-5 long по уже обученной модели для Telegram bot;
- через `/dashboard` показывает web-страницу с графиком long-стратегии против S&P 500 за 2025 год и текущими top-5 long рекомендациями;
- через `/price/{symbol}` отдает текущую цену и историю по тикеру;
- пишет историю запросов, скорингов и обучений в SQLite.

В этом проекте FastAPI полезен по нескольким причинам:

1. **Разделение frontend и backend.** Telegram bot и web dashboard не знают, как устроены `yfinance`, ML-модель и SQLite. Они получают готовые данные по HTTP.
2. **Единая точка бизнес-логики.** Отбор top-5 long-кандидатов, расчет прогнозной доходности и validation-метрик живут на backend, а не дублируются в боте.
3. **Переиспользование данных.** Один и тот же `/candidates` можно использовать из Telegram bot, браузера, curl или другого frontend.
4. **Контроль жизненного цикла модели.** Backend умеет обучать модель через `POST /train`, сохранять `models/latest.pkl`, отдавать информацию о модели через `/model` и использовать уже обученную модель без переобучения на каждый запрос.
5. **История и наблюдаемость.** FastAPI пишет запросы, скоринги и обучения в SQLite, поэтому можно открыть `/history` и посмотреть, что происходило.

Telegram bot не обучает модели и не ходит напрямую в ML-код. Он только вызывает HTTP endpoints FastAPI и показывает ответ пользователю.

## Метрики

Validation считается на 2025 годе. Основные метрики считаются не только на всех validation-строках, но и на фактической long-only логике продукта: top-5 long на каждую дату.

Внутренний short-эксперимент использует упрощенный price PnL:

```text
short_pnl = -underlying_return
```

Это не полноценная брокерская модель short selling. Borrow fees, margin interest, recalls, slippage, hard-to-borrow ограничения и операционные ограничения не учитываются.

Annualized returns считаются через компаундинг неперекрывающихся 7-дневных ребалансировок, а не через среднюю 7-дневную доходность.

Feature importance:

- коэффициенты выбранной линейной регрессии;
- linear SHAP-style attribution для выбранных top-5 сделок: средний абсолютный вклад фичи в прогнозируемую цену.

## Локальный запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

API будет доступен на `http://127.0.0.1:8000`.
Web dashboard будет доступен на `http://127.0.0.1:8000/dashboard`.

Примеры:

```bash
curl http://127.0.0.1:8000/price/AAPL
curl "http://127.0.0.1:8000/price/AAPL?start=2026-05-01&end=2026-06-01"
curl http://127.0.0.1:8000/model
curl http://127.0.0.1:8000/candidates
curl http://127.0.0.1:8000/dashboard-data
curl "http://127.0.0.1:8000/candidates?tickers=AAPL,MSFT,NVDA,TSLA,AMZN"
curl http://127.0.0.1:8000/history
```

## Запуск Telegram bot

Создай `.env` по примеру `.env.example`:

```bash
TELEGRAM_BOT_TOKEN=...
API_URL=http://127.0.0.1:8000
WEB_URL=http://127.0.0.1:8000
```

Затем:

```bash
python frontend/bot.py
```

Команды бота:

- `/start` - показать меню.
- `/candidates` или кнопка `Long candidates` - посчитать long-кандидатов по последней сохраненной модели, показать validation-метрики и ссылку на web dashboard.
- любой тикер, например `AAPL` - получить цену через FastAPI.

## Docker

```bash
cp .env.example .env
# впиши TELEGRAM_BOT_TOKEN в .env
docker compose up --build
```

Backend будет доступен на `http://127.0.0.1:8000`.

SQLite-файлы в `data/` и артефакты моделей в `models/` создаются при запуске и не коммитятся в GitHub.
