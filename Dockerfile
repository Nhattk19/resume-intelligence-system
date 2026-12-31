FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgl1 libglib2.0-0 libgomp1 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*
ARG RUNTIME=gpu
COPY requirements.txt install.py ./
COPY src/device.py src/
RUN --mount=type=cache,target=/root/.cache/pip \
    python install.py --runtime "$RUNTIME" && python -m pip check

COPY models/ocr/ models/ocr/
COPY models/checksums.json models/LICENSE-2.0.txt models/
COPY configs/config.yaml configs/
COPY prompts/evaluation/qa_judge.txt prompts/evaluation/
COPY src/ src/
COPY run.py resume.schema.json job_description.md ./
RUN mkdir -p models/rag data labels outputs
CMD ["python", "run.py", "--help"]
