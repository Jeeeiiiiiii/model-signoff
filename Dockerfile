# The signoff CLI with the credit dataset baked in (CC BY 4.0), for pipeline steps.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY signoff signoff
COPY models models
COPY data/frozen data/frozen
COPY ["data/raw/default of credit card clients.xls", "data/raw/"]
RUN mkdir -p .local evidence && chown -R 1000:1000 .local evidence
ENV MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
USER 1000
ENTRYPOINT ["python", "-m", "signoff"]
