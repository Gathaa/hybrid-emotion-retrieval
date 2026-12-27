FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home app && mkdir data && chown app data
USER app
EXPOSE 8000
HEALTHCHECK --start-period=90s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "emotion_retrieval.api:app", "--host", "0.0.0.0", "--port", "8000"]
