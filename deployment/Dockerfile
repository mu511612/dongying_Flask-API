FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir typing-extensions==4.15.0 \
 && pip install --no-cache-dir --timeout 120 --retries 5 torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r environments/requirements-api.txt
ENV THERMAL_HOST=0.0.0.0
EXPOSE 4605
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:4605/api/health', timeout=8).close()"
CMD ["python","main.py"]
