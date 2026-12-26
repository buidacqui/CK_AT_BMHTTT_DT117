# Đã build và test trên Docker Desktop (26/12/2026): 54 test qua, /health trả 200.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.lock requirements.txt ./
RUN pip install --no-cache-dir -r requirements.lock
COPY . .
ENV PYTHONPATH=/app/src
EXPOSE 8000
# Demo API (nhóm tự dựng, chỉ lắng nghe trong container/localhost)
CMD ["python", "scripts/serve_demo.py", "--dataset", "breast_cancer", "--defense", "gated_probs", "--host", "0.0.0.0"]
