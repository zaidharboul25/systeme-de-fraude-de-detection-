FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 FRAUD_ROOT=/srv
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml params.yaml ./
COPY src src
RUN pip install --no-cache-dir --no-deps -e .
COPY app app
COPY .streamlit .streamlit
COPY knowledge_base knowledge_base
RUN useradd --create-home app && mkdir -p var && chown -R app /srv
USER app
