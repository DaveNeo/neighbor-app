FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV DATABASE_PATH=/data/neighbor.sqlite3 COOKIE_SECURE=1 TRUST_PROXY=1
VOLUME /data
EXPOSE 8000
CMD ["sh", "-c", "gunicorn app:app --workers 1 --threads 4 --bind 0.0.0.0:${PORT:-8000}"]
