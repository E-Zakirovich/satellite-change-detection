# Build from the REPOSITORY ROOT:  docker build -f api/Dockerfile -t changescope-api .
# Put your trained weights at checkpoints/siamese.pt first (or set CHECKPOINT).
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt
COPY model model
COPY api api
COPY checkpoints checkpoints
ENV PORT=7860
CMD ["sh", "-c", "uvicorn api.server:app --host 0.0.0.0 --port ${PORT}"]
