FROM python:3.12.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY tests ./tests
ENV PYTHONPATH=/app/src
CMD ["sh", "-c", "python -m pytest -q && python -m mm.run --seeds 10"]
