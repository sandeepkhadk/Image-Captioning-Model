import io
import json
import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
UPLOAD_DIR = DATA_DIR / "training_images"
TRAINING_DATA = DATA_DIR / "training_samples.jsonl"
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(BASE_DIR / "models" / "captioner")))
STATUS_FILE = DATA_DIR / "training_status.json"
MODEL_ID = os.getenv("CAPTION_MODEL_ID", "Salesforce/blip-image-captioning-base")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "15_000_000"))
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN")

for directory in (DATA_DIR, UPLOAD_DIR, MODEL_DIR.parent, BASE_DIR / "static", BASE_DIR / "templates"):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Image Caption Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

_model = None
_processor = None
_model_lock = threading.Lock()
_training_lock = threading.Lock()


def write_status(status: dict) -> None:
    temporary = STATUS_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(STATUS_FILE)


def read_status() -> dict:
    if not STATUS_FILE.exists():
        return {"status": "idle", "message": "No retraining has been started"}
    try:
        return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"status": "idle", "message": "Training status is unavailable"}


def require_admin_token(x_admin_token: str | None) -> None:
    if ADMIN_TOKEN and x_admin_token != ADMIN_TOKEN:
        raise HTTPException(status_code=401, detail="A valid admin token is required")


def load_caption_model():
    global _model, _processor
    with _model_lock:
        if _model is not None:
            return _processor, _model

        source = str(MODEL_DIR) if (MODEL_DIR / "config.json").exists() else MODEL_ID
        try:
            import torch
            from transformers import BlipForConditionalGeneration, BlipProcessor

            _processor = BlipProcessor.from_pretrained(source)
            _model = BlipForConditionalGeneration.from_pretrained(source)
            _model.to("cuda" if torch.cuda.is_available() else "cpu")
            _model.eval()
            return _processor, _model
        except Exception as exc:
            raise RuntimeError(
                f"Unable to load the caption model from '{source}'. "
                "Check internet access and installed dependencies."
            ) from exc


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_ready": _model is not None}


@app.get("/api/model")
def model_info():
    status = read_status()
    source = "fine-tuned local model" if (MODEL_DIR / "config.json").exists() else MODEL_ID
    return {
        "model": source,
        "training_samples": sum(1 for _ in TRAINING_DATA.open("r", encoding="utf-8")) if TRAINING_DATA.exists() else 0,
        "training": status,
    }


@app.post("/api/caption")
async def generate_caption(file: UploadFile = File(...), max_new_tokens: int = Form(50)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="An image file is required")

    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="The uploaded file must be an image")

    payload = await file.read()
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than the upload limit")

    try:
        image = Image.open(io.BytesIO(payload)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The uploaded image could not be decoded") from exc

    try:
        processor, model = load_caption_model()
        import torch

        inputs = processor(images=image, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max(5, min(max_new_tokens, 100)),
                num_beams=5,
            )
        caption = processor.decode(output[0], skip_special_tokens=True).strip()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Caption generation failed: {exc}") from exc

    return {"filename": file.filename, "caption": caption}


@app.post("/api/training-samples")
async def add_training_sample(
    file: UploadFile = File(...),
    caption: str = Form(...),
    x_admin_token: str | None = Header(default=None),
):
    require_admin_token(x_admin_token)
    caption = " ".join(caption.strip().split())
    if len(caption) < 3:
        raise HTTPException(status_code=400, detail="Caption must contain at least 3 characters")
    if not file.filename or not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="A valid image file is required")

    payload = await file.read()
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than the upload limit")

    try:
        image = Image.open(io.BytesIO(payload)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The uploaded image could not be decoded") from exc

    sample_id = uuid.uuid4().hex
    image_path = UPLOAD_DIR / f"{sample_id}.jpg"
    image.save(image_path, format="JPEG", quality=92)

    with TRAINING_DATA.open("a", encoding="utf-8") as output:
        output.write(json.dumps({"image": str(image_path), "caption": caption}) + "\n")

    return {"status": "saved", "sample_id": sample_id}


def training_process(log_path: Path, include_dataset: bool) -> None:
    with _training_lock:
        write_status({"status": "running", "message": "Fine-tuning started"})
        command = [
            sys.executable,
            str(BASE_DIR / "fine_tune.py"),
            "--data",
            str(TRAINING_DATA),
            "--output",
            str(MODEL_DIR),
            "--base-model",
            MODEL_ID,
        ]
        if include_dataset:
            command.extend(["--include-flickr"])

        try:
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=str(BASE_DIR), stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                global _model, _processor
                _model = None
                _processor = None
                write_status({"status": "completed", "message": "Fine-tuning completed; the new model is active"})
            else:
                write_status({
                    "status": "failed",
                    "message": f"Fine-tuning exited with code {result.returncode}",
                    "log": str(log_path),
                })
        except Exception as exc:
            write_status({"status": "failed", "message": str(exc), "log": str(log_path)})


@app.post("/api/retrain")
def retrain(
    include_dataset: bool = Form(False),
    x_admin_token: str | None = Header(default=None),
):
    require_admin_token(x_admin_token)
    status = read_status()
    if status.get("status") == "running":
        raise HTTPException(status_code=409, detail="A retraining job is already running")

    sample_count = sum(1 for _ in TRAINING_DATA.open("r", encoding="utf-8")) if TRAINING_DATA.exists() else 0
    if sample_count < 8 and not include_dataset:
        raise HTTPException(
            status_code=400,
            detail="Add at least 8 training samples, or include the Flickr dataset",
        )

    log_path = DATA_DIR / "training.log"
    thread = threading.Thread(
        target=training_process,
        args=(log_path, include_dataset),
        daemon=True,
    )
    thread.start()
    return {"status": "started", "include_dataset": include_dataset}


@app.get("/api/training-status")
def training_status():
    return read_status()


@app.get("/api/training-log")
def training_log():
    log_path = DATA_DIR / "training.log"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail="Training log is not available")
    return FileResponse(log_path, media_type="text/plain")
