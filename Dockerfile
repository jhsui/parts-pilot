FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
RUN python -m app.data_prep \
    && useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
# The API key is passed in at run time (docker run --env-file .env), never baked in.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
