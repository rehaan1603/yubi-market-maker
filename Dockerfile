FROM python:3.12.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pytest.ini .
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
ENV PYTHONPATH=/app/src
CMD ["sh", "-c", "python -m pytest -q && python -m mm.run --seeds 20"]

