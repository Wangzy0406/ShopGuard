FROM python:3.12-slim
WORKDIR /project
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.lock requirements.txt ./
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
COPY app/ app/
COPY scripts/ scripts/
COPY data/ data/
COPY frontend/ frontend/
COPY evaluation/ evaluation/
COPY LICENSE .
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
