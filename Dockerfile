FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_TIMEOUT=300 \
    PIP_RETRIES=5

COPY requirements.txt .

RUN --mount=type=cache,target=/root/.cache/pip,id=qa-pip \
    pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    -r requirements.txt

COPY . .

CMD ["python", "main.py"]
