# Stage 1 installs dependencies and trains the baseline from the committed training data,
# so no binary model file has to live in git.
FROM python:3.11-slim AS build
WORKDIR /app
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY pyproject.toml README.md ./
COPY src src
RUN pip install --no-cache-dir --no-deps .
COPY scripts/train.py scripts/train.py
COPY data/processed/train.csv data/processed/train.csv
RUN python scripts/train.py

FROM python:3.11-slim
RUN useradd --uid 10001 --create-home app && mkdir /data && chown app /data
WORKDIR /app
COPY --from=build /venv /venv
COPY --from=build /app/models models
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 SCAMSHIELD_DB_PATH=/data/scamshield.db
USER app
VOLUME /data
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn --factory scamshield.api:create_app --host 0.0.0.0 --port ${PORT:-8000}"]
