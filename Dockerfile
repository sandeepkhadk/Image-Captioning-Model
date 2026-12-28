FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV CAPTION_MODEL_ID=Salesforce/blip-image-captioning-base
ENV HOME=/home/user
ENV PATH=/home/user/.local/bin:$PATH
ENV HF_HOME=/home/user/.cache/huggingface
ENV DATA_DIR=/data/caption-studio
ENV MODEL_DIR=/data/caption-studio/models/captioner

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip git \
    && ln -s /usr/bin/python3 /usr/local/bin/python \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user \
    && mkdir -p /data/caption-studio /home/user/.cache/huggingface \
    && chown -R user:user /data /home/user

WORKDIR /home/user/app
USER user

COPY --chown=user:user requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
