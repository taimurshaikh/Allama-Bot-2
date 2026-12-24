# One image for base-model comparison, training, evaluation and the demo server.
# Build on Modal:  modal-image-build < cloud/Dockerfile   (or modal.Image.from_dockerfile)
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
    "unsloth==2026.12.15" "unsloth_zoo==2026.12.12" "trl==1.20.0" "peft==0.22.0" "transformers==5.18.0" \
    "datasets>=3.4.1,<5,!=4.4.*,!=4.5.0" bitsandbytes accelerate "huggingface_hub[hf_xet]" safetensors \
    sentencepiece protobuf pyyaml flash-linear-attention pillow torchvision "fastapi[standard]"
