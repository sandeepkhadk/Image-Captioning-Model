---
title: Image Caption Studio
emoji: 🖼️
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app_hf.py
fullWidth: true
short_description: Generate image captions with BLIP on free ZeroGPU.
models:
  - Salesforce/blip-image-captioning-base
tags:
  - image-to-text
  - image-captioning
  - transformers
  - gradio
  - zerogpu
---

# Image Caption Studio

`Image Caption Studio is a production-oriented, end-to-end FastAPI application that:

- uploads and previews an image in the browser;
- generates a natural-language caption with a vision-language model;
- stores user-approved image/caption pairs for retraining;
- fine-tunes the model and automatically reloads the resulting checkpoint;
- exposes health, model, training, and log endpoints for deployment monitoring.

The application does not depend on the original TensorFlow/Xception caption files at runtime.
`
## Model used

### Inference model

The default model is:

```text
Salesforce/blip-image-captioning-base
```

It is loaded through Hugging Face Transformers with:

- `BlipProcessor` for image preprocessing and caption token decoding;
- `BlipForConditionalGeneration` for image-to-text generation;
- RGB PIL images as input;
- beam search with 5 beams;
- 50 tokens by default, with an API range of 5 to 100 tokens;
- CUDA automatically when a supported GPU is available, otherwise CPU.

The model is resolved in this order:

1. `models/captioner/` when it contains `config.json`;
2. the Hugging Face model configured by `CAPTION_MODEL_ID`;
3. `Salesforce/blip-image-captioning-base` as the built-in default.

Set `CAPTION_MODEL_ID` only to a compatible BLIP image-captioning checkpoint.

### Retraining model

Retraining starts from the configured base model and uses Hugging Face `Trainer` for supervised fine-tuning.

Current training defaults:

| Setting | Default |
| --- | --- |
| Base model | `Salesforce/blip-image-captioning-base` |
| Epochs | 3 |
| Batch size | 4 |
| Learning rate | `5e-6` |
| Weight decay | `0.01` |
| Maximum caption length | 64 tokens |
| Optimizer | Hugging Face Transformers/Trainer default |
| Mixed precision | Enabled with `fp16` on CUDA |
| Logging interval | Every 10 steps |
| Checkpoint directory | `models/captioner/checkpoints` |
| Final model directory | `models/captioner` |

Training is supervised: every image is paired with the exact corrected caption entered by the user or supplied through the existing Flickr data loader.

## Application architecture

```text
Browser
  ├── upload image
  ├── request caption
  ├── submit image/caption training pair
  └── start and monitor retraining
        │
        ▼
FastAPI application
  ├── app.py
  ├── Pillow validation and image conversion
  ├── BLIP processor and model
  ├── JSONL training data store
  └── background retraining subprocess
        │
        ▼
fine_tune.py
  ├── user training JSONL
  ├── optional Flickr8k records
  ├── Hugging Face Trainer
  └── saved fine-tuned BLIP checkpoint
```

Only one retraining process is allowed at a time. The job runs outside the inference request worker so browser requests continue to be handled.

## Run locally

Create or activate the existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

The first caption request downloads the base model from Hugging Face. Internet access is required until the model is cached or a fine-tuned model is present locally.

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `CAPTION_MODEL_ID` | `Salesforce/blip-image-captioning-base` | Base or alternative compatible BLIP model |
| `MAX_UPLOAD_BYTES` | `15000000` | Maximum image upload size, approximately 15 MB |
| `DATA_DIR` | `data` | Directory used for uploaded training images, records, status, and logs |
| `MODEL_DIR` | `models/captioner` | Directory containing the active fine-tuned model |
| `ADMIN_TOKEN` | unset | Optional token required by training-data and retraining endpoints |

## Using the web interface

### Generate a caption

1. Select or drag a JPEG, PNG, or WebP image.
2. Select **Generate caption**.
3. The server converts the image to RGB and returns a generated caption.

The upload endpoint rejects:

- missing files;
- non-image MIME types;
- files larger than `MAX_UPLOAD_BYTES`;
- files that Pillow cannot decode.

### Add training data

1. Select a training image.
2. Enter an accurate expected caption.
3. Select **Save training sample**.

For every saved sample, the application:

- generates a random UUID;
- converts the image to JPEG;
- writes it to `data/training_images/`;
- appends the image path and caption to `data/training_samples.jsonl`.

Example JSONL record:

```json
{"image":"C:/path/to/project/data/training_images/abc123.jpg","caption":"A little girl stands near a wooden playhouse"}
```

### Start retraining

One of the following conditions must be met:

- at least 8 valid user training records exist; or
- **Include Flickr** is enabled and the Flickr loader can find valid data.

After retraining starts, the UI polls `/api/training-status`. The application writes progress and status to `data/training_status.json` and execution output to `data/training.log`.

After a successful run, the application clears its cached processor/model instances and loads `models/captioner` for the next caption request.

## Retraining from the command line

Use user-provided records:

```powershell
.\.venv\Scripts\python.exe fine_tune.py `
  --data data/training_samples.jsonl `
  --output models/captioner `
  --base-model Salesforce/blip-image-captioning-base `
  --epochs 3 `
  --batch-size 4
```

Use the optional Flickr records:

```powershell
.\.venv\Scripts\python.exe fine_tune.py `
  --data data/training_samples.jsonl `
  --output models/captioner `
  --include-flickr `
  --epochs 3
```

Flickr loading requires both:

- `dataset/Flicker8k_Dataset/` containing the images; and
- `dataset/Flicker8k_text/Flickr8k.token.txt`.

The loader uses up to two captions for each matching image.

## API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Web interface |
| `GET` | `/healthz` | Basic application health and whether a model is cached |
| `GET` | `/api/model` | Active model source, sample count, and training status |
| `POST` | `/api/caption` | Generate a caption; multipart fields: `file`, optional `max_new_tokens` |
| `POST` | `/api/training-samples` | Save training data; multipart fields: `file`, `caption` |
| `POST` | `/api/retrain` | Start retraining; multipart field: `include_dataset=true/false` |
| `GET` | `/api/training-status` | Read the latest retraining status |
| `GET` | `/api/training-log` | Download the retraining process log |

Example caption request:

```powershell
curl.exe -F "file=@C:\path\to\image.jpg;type=image/jpeg" `
  -F "max_new_tokens=50" `
  http://localhost:8000/api/caption
```

Example response:

```json
{
  "filename": "image.jpg",
  "caption": "a little girl standing in front of a wooden playhouse"
}
```

## Persistent files

| Path | Purpose |
| --- | --- |
| `data/training_images/` | Saved user training images |
| `data/training_samples.jsonl` | Image/caption training records |
| `data/training_status.json` | Latest retraining status |
| `data/training.log` | Fine-tuning standard output and errors |
| `models/captioner/` | Active fine-tuned model and processor |
| `models/captioner/checkpoints/` | Intermediate training checkpoints |

`data/` and the fine-tuned model directory should be backed up or mounted as persistent storage in containers.

## Docker

Build the image:

```powershell
docker build -t image-caption-studio .
```

Run with persistent training data and model storage:

```powershell
docker run --rm -p 8000:8000 `
  -v image-caption-data:/app/data `
  -v image-caption-model:/app/models `
  image-caption-studio
```

Configure an alternative model:

```powershell
docker run --rm -p 8000:8000 `
  -e CAPTION_MODEL_ID=Salesforce/blip-image-captioning-base `
  -e MAX_UPLOAD_BYTES=15000000 `
  -v image-caption-data:/app/data `
  -v image-caption-model:/app/models `
  image-caption-studio
```

For GPU deployment, use a CUDA-enabled PyTorch base image and a container runtime configured for GPU access. CPU inference and retraining are also supported, but retraining is significantly slower.

## Deploy on Hugging Face Spaces

**Live deployment:** [Image Caption Studio](https://huggingface.co/spaces/sand27/Image_Caption)

The repository includes a dedicated Gradio entry point at `app_hf.py`. It is compatible with the free Hugging Face ZeroGPU allocation and runs only the caption-generation workload on GPU.

The Space uses the dependencies in `requirements_hf.txt`, rather than the full local FastAPI requirements, to stay compatible with the Python version managed by Hugging Face Spaces.

1. Use a Hugging Face personal account with a verified email and an age of at least 30 days.
2. Create a **Gradio SDK** Space at `https://huggingface.co/new-space`. Keep it public for the free option.
3. Select **ZeroGPU** in the Space hardware settings.
4. Optionally set `CAPTION_MODEL_ID` to another compatible BLIP checkpoint.
5. Push this repository to the Space's Git remote:

```powershell
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE
git push space main
```

ZeroGPU is intended for short inference calls and supplies a free daily quota. Public retraining is not exposed by `app_hf.py`; use the local FastAPI application and `fine_tune.py`, then publish the resulting compatible checkpoint to Hugging Face if you want the Space to use it.

The optional Docker configuration remains available for self-hosting, but new Hugging Face Docker Spaces require a paid plan.

## Testing

Run the endpoint tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_app.py
```

Compile the Python sources:

```powershell
.\.venv\Scripts\python.exe -m compileall -q app.py app_hf.py fine_tune.py test_app.py
```

## Production considerations

- This application is not a multi-tenant production service without authentication.
- Add authentication and authorization before exposing retraining endpoints publicly.
- Use a reverse proxy and HTTPS for public deployment.
- Limit upload size and application request concurrency.
- Monitor disk usage because training images and checkpoints grow over time.
- Back up `data/training_samples.jsonl` together with `data/training_images/`.
- Keep a known-good base model or model artifact before replacing `models/captioner/`.
- Use a validation/holdout set and quality review before promoting retrained weights.
- Pin dependencies for strict reproducible deployments.
