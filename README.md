# Сервис прогнозирования дефолта по кредитным картам

## Описание проекта и его целей

Сервис реализует полный цикл внедрения ML-модели в production-like-среду:
от обучения и сохранения модели до упаковки в Docker-контейнер и плана
A/B-тестирования двух версий модели.

Задача сервиса - по признакам клиента (кредитный лимит, демографические
данные, история платежей за последние 6 месяцев) предсказать вероятность
того, что клиент допустит дефолт по кредитной карте в следующем месяце.

**Домен:** финансы / кредитный скоринг.

**Датасет:** [Default of Credit Card Clients Dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(UCI Machine Learning Repository), 30000 клиентов кредитных карт на Тайване,
целевая переменная `default.payment.next.month`.

Архитектурные решения (монолит vs микросервисы, роль брокера сообщений,
логирование и мониторинг, инструменты MLOps, бизнес-метрики) подробно
разобраны в файле [`ARCHITECTURE.md`](ARCHITECTURE.md). План A/B-теста
двух версий модели описан в [`ab_test_plan.md`](ab_test_plan.md).

## Структура репозитория

```
credit-card-ml-deployment/
│
├── app/
│   ├── __init__.py
│   ├── api.py                 # Flask-приложение: эндпоинты /predict и /health
│   └── model_handler.py       # Загрузка моделей и подготовка признаков
│
├── models/
│   ├── train_model.py         # Скрипт обучения моделей v1 и v2
│   ├── model_v1.pkl           # Обученная модель v1 (GradientBoostingClassifier)
│   ├── model_v2.pkl           # Обученная модель v2 (RandomForestClassifier)
│   ├── feature_columns.pkl    # Порядок признаков, ожидаемый моделями
│   └── metrics.json           # Метрики качества моделей на тестовой выборке
│
├── tests/
│   └── test_api.py            # Тесты эндпоинтов /predict и /health
│
├── notebooks/
│   └── exploratory_analysis.ipynb   # Разведочный анализ датасета
│
├── data/
│   └── raw/
│       └── UCI_Credit_Card.csv      # Исходный датасет
│
├── docker/
│   └── Dockerfile             # Конфигурация Docker-образа сервиса
│
├── docs/
│   └── screenshots/            # Скриншоты работы сервиса (см. раздел "Демонстрация работы")
│
├── logs/                      # Логи запросов в формате JSON Lines (создаётся при запуске)
│
├── requirements.txt           # Зависимости Python с зафиксированными версиями
├── docker-compose.yml         # Оркестрация ML-сервиса и имитации сборщика логов
├── sample_client.json         # Пример признаков клиента для curl-запросов
├── ARCHITECTURE.md            # Архитектурное обоснование и концепты MLOps
├── ab_test_plan.md            # План A/B-тестирования моделей v1 и v2
└── README.md                  # Этот файл
```

## Установка зависимостей

Требуется Python 3.12 или новее.

```bash
python3 -m venv venv
source venv/bin/activate        # для Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Обучение модели

Модели уже обучены и сохранены в каталоге `models/`, но при необходимости
переобучить их на исходном датасете:

```bash
python models/train_model.py
```

Скрипт обучает две модели (GradientBoostingClassifier как v1 и
RandomForestClassifier как v2), сохраняет их в `models/model_v1.pkl` и
`models/model_v2.pkl`, а метрики качества - в `models/metrics.json`.

Текущие метрики моделей на отложенной выборке (20% датасета, 6000 клиентов):

| Метрика   | Модель v1 (GradientBoosting) | Модель v2 (RandomForest) |
|-----------|-------------------------------|---------------------------|
| Accuracy  | 0.8188                        | 0.7785                    |
| Precision | 0.6635                        | 0.4994                    |
| Recall    | 0.3670                        | 0.5961                    |
| F1-score  | 0.4726                        | 0.5435                    |
| ROC-AUC   | 0.7787                        | 0.7747                    |

Модель v2 выигрывает по F1-score и Recall за счёт балансировки классов
(`class_weight="balanced"`), что соответствует бизнес-приоритету не
пропускать реальные дефолты (см. обоснование выбора метрик в
[`ab_test_plan.md`](ab_test_plan.md)).

## Запуск сервиса локально

```bash
python -m app.api
```

Сервис поднимется на `http://localhost:5000`.

## Запуск в Docker

Сборка образа (контекст сборки - корень репозитория):

```bash
docker build -f docker/Dockerfile -t credit-default-ml-service:latest .
```

Запуск контейнера:

```bash
docker run -p 5000:5000 credit-default-ml-service:latest
```

Запуск через Docker Compose (поднимает сервис и учебную имитацию сборщика
логов на nginx, порт 8080):

```bash
docker-compose up --build
```

## Примеры запросов к API

Примеры даны в двух вариантах: для Linux/macOS (curl) и для Windows
PowerShell, где системный алиас `curl` указывает на `Invoke-WebRequest` и
не поддерживает синтаксис `-d @file.json`, поэтому используется
`Invoke-RestMethod`.

### Проверка работоспособности сервиса

Linux/macOS:

```bash
curl http://localhost:5000/health
```

Windows PowerShell:

```powershell
Invoke-RestMethod -Uri "http://localhost:5000/health"
```

Ответ:

```json
{"status": "healthy", "available_models": ["v1", "v2"]}
```

### Прогноз по умолчанию (модель v1)

Linux/macOS:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d @sample_client.json
```

Windows PowerShell:

```powershell
Invoke-RestMethod -Uri "http://localhost:5000/predict" -Method Post -ContentType "application/json" -InFile "sample_client.json"
```

Ответ:

```json
{"model_version": "v1", "prediction": 1, "probability": 0.7475}
```

### Прогноз с использованием модели v2 (для A/B-тестирования)

Linux/macOS:

```bash
curl -X POST "http://localhost:5000/predict?model_version=v2" \
  -H "Content-Type: application/json" \
  -d @sample_client.json
```

Windows PowerShell:

```powershell
Invoke-RestMethod -Uri "http://localhost:5000/predict?model_version=v2" -Method Post -ContentType "application/json" -InFile "sample_client.json"
```

Ответ:

```json
{"model_version": "v2", "prediction": 1, "probability": 0.7759}
```

### Обработка ошибки: несуществующая версия модели

Windows PowerShell (ошибки `Invoke-RestMethod` перехватываются через
`try/catch`, в отличие от curl, который просто печатает тело ответа):

```powershell
try {
    Invoke-RestMethod -Uri "http://localhost:5000/predict?model_version=v3" -Method Post -ContentType "application/json" -InFile "sample_client.json"
} catch {
    Write-Host "Status code:" $_.Exception.Response.StatusCode.value__
}
```

Ответ: `Status code: 404`.

## Формат запросов и ответов

### `POST /predict`

**Параметры запроса (query string):**

| Параметр        | Обязательный | Значения | Описание                                   |
|------------------|--------------|----------|---------------------------------------------|
| `model_version`  | нет          | `v1`, `v2` | Версия модели. По умолчанию `v1`.          |

**Тело запроса (JSON):** объект с 23 числовыми признаками клиента:
`LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`, `PAY_0`, `PAY_2`,
`PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`, `BILL_AMT1`-`BILL_AMT6`,
`PAY_AMT1`-`PAY_AMT6`. Полный пример - в файле `sample_client.json`.

**Успешный ответ (200):**

```json
{
  "prediction": 1,
  "probability": 0.7475,
  "model_version": "v1"
}
```

- `prediction` - бинарный класс: 1 (ожидается дефолт), 0 (дефолт не ожидается).
- `probability` - вероятность дефолта (значение модели `predict_proba`).
- `model_version` - версия модели, фактически обработавшая запрос.

**Ошибки:**

| Код | Причина                                                        |
|-----|------------------------------------------------------------------|
| 400 | Тело запроса не является валидным JSON                          |
| 400 | В теле запроса отсутствуют обязательные признаки                |
| 400 | Значение одного из признаков нельзя привести к числовому типу   |
| 404 | Запрошена несуществующая версия модели (`model_version`)        |
| 500 | Внутренняя ошибка сервиса при инференсе                         |

### `GET /health`

Ответ (200): `{"status": "healthy", "available_models": ["v1", "v2"]}`.

## Логирование

Каждый запрос к `/predict` логируется в формате JSON Lines в файл
`logs/requests.log`: версия модели, прогноз, вероятность, время обработки
в миллисекундах, а для ошибок - причина отказа. Подробнее о том, как эти
логи могли бы собираться в production-системе, - в [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Тестирование

```bash
pytest tests/test_api.py -v
```

Тесты проверяют: работоспособность `/health`, корректный прогноз по
модели v1 и v2, обработку неизвестной версии модели, неполного набора
признаков, невалидного JSON и нечисловых значений признаков.

## Демонстрация работы

Скриншоты работы сервиса лежат в папке `docs/screenshots/`. Ниже - тот же
порядок проверки, который приведён в разделах "Запуск в Docker" и
"Примеры запросов к API" этого README.

### Проверка `/health` и `/predict` (модели v1, v2, обработка ошибки)

![Проверка health и predict в PowerShell](docs/screenshots/01_health_and_predict.png)

На скриншоте: успешный ответ `/health`, прогноз модели v1
(`probability: 0.75`), прогноз модели v2 с другим значением вероятности
(`probability: 0.78`) и ошибка `404` при запросе несуществующей версии
модели `v3`.

### Сборка Docker-образа

![Сборка Docker-образа](docs/screenshots/02_docker_build.png)

На скриншоте: команда `docker build -f docker/Dockerfile -t
credit-default-ml-service:latest .` и успешное завершение сборки образа.

### Запуск контейнера и повторная проверка API

![Запуск контейнера и проверка API](docs/screenshots/03_docker_run_predict.png)

На скриншоте: контейнер запущен командой `docker run -p 5000:5000
credit-default-ml-service:latest`, и те же запросы к `/health` и
`/predict`, что и в шаге 1, но уже обслуживаются контейнером, а не
локальным процессом.

### Docker Compose: ML-сервис и имитация сборщика логов

![Docker Compose и лог-файл в браузере](docs/screenshots/04_docker_compose.png)

На скриншоте: вывод команды `docker-compose up --build` с двумя
поднятыми сервисами (`ml-service` и `log-viewer`) и открытая в браузере
страница `http://localhost:8080`, показывающая накопленный файл
`logs/requests.log`.

### Публикация образа в Docker Hub

![docker push в Docker Hub](docs/screenshots/05_docker_push.png)

На скриншоте: команда `docker push deadfixit/credit-default-ml-service:latest`
и подтверждение репозитория на странице
[hub.docker.com/r/deadfixit/credit-default-ml-service](https://hub.docker.com/r/deadfixit/credit-default-ml-service).

## Ссылка на Docker-образ

Образ опубликован в Docker Hub:
[deadfixit/credit-default-ml-service](https://hub.docker.com/r/deadfixit/credit-default-ml-service).

Запуск опубликованного образа без локальной сборки:

```bash
docker run -p 5000:5000 deadfixit/credit-default-ml-service:latest
```

## Дополнительно: преобразование модели в ONNX-ML

Обученную модель `scikit-learn` можно преобразовать в формат ONNX для
последующей оптимизации инференса (например, для запуска через ONNX
Runtime без зависимости от Python-окружения `scikit-learn`) при помощи
библиотеки `skl2onnx`:

```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import pickle

with open("models/model_v1.pkl", "rb") as f:
    model = pickle.load(f)

initial_type = [("float_input", FloatTensorType([None, 23]))]
onnx_model = convert_sklearn(model, initial_types=initial_type)

with open("models/model_v1.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
```

Формат ONNX даёт переносимость модели между разными средами исполнения и,
как правило, ускоряет инференс за счёт оптимизированного графа вычислений,
что актуально при высокой частоте запросов к `/predict`.

## Дополнительно: uWSGI и NGINX в production-среде

Встроенный сервер разработки Flask (`app.run(...)`), используемый в этом
проекте, не предназначен для промышленной эксплуатации: он однопоточный
по умолчанию и не рассчитан на высокую конкурентную нагрузку. В
production-среде перед сервисом обычно ставят связку:

- **uWSGI** (или аналог, например Gunicorn) - WSGI-сервер, который
  запускает несколько worker-процессов приложения Flask, распределяет
  между ними входящие запросы и перезапускает упавшие воркеры, обеспечивая
  устойчивость сервиса под нагрузкой.
- **NGINX** - обратный прокси-сервер перед uWSGI, который принимает
  внешние HTTP/HTTPS-соединения, терминирует TLS, отдаёт статический
  контент (если он есть), ограничивает частоту запросов и балансирует
  нагрузку между несколькими экземплярами uWSGI, если сервис развёрнут в
  нескольких копиях.

В рамках данного учебного проекта эта связка не является обязательной
частью и не настраивалась: сервис запускается штатным сервером Flask
внутри Docker-контейнера, что достаточно для демонстрации работы API и
A/B-тестирования моделей.
