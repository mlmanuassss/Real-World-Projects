FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY artifacts ./artifacts
RUN useradd --create-home runner && mkdir /data && chown runner /data
USER runner
ENV DB_PATH=/data/requests.db ARTIFACTS=/srv/artifacts
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
