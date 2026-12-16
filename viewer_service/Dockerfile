# Large-volume viewer service
#   docker build -f viewer_service/Dockerfile -t trabecular-viewer .
#   docker run -d -p 8600:8600 -v trabecular-volumes:/app/viewer_service/data \
#       -e VIEWER_PUBLIC_URL=https://viewer.example.org trabecular-viewer
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY viewer_service/requirements.txt viewer_service/requirements.txt
RUN pip install -r viewer_service/requirements.txt
COPY viewer_service viewer_service
RUN useradd --create-home appuser && mkdir -p viewer_service/data && chown -R appuser viewer_service/data
USER appuser
EXPOSE 8600
CMD ["uvicorn", "viewer_service.app:app", "--host", "0.0.0.0", "--port", "8600"]
