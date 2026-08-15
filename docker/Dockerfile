FROM python:3.12-slim

WORKDIR /service

# Копирование зависимостей
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копирование кода приложения и обученных моделей
COPY app/ ./app/
COPY models/ ./models/

# Открытие порта
EXPOSE 5000

# Запуск приложения
CMD ["python", "-m", "app.api"]
