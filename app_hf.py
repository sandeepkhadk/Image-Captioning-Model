import os

import gradio as gr
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

try:
    import spaces
except ImportError:
    spaces = None


MODEL_ID = os.getenv("CAPTION_MODEL_ID", "Salesforce/blip-image-captioning-base")
LOCAL_ONLY = os.getenv("HF_HUB_OFFLINE", "0") == "1"
IS_ZERO_GPU = spaces is not None and os.getenv("SPACE_ID") is not None
DEVICE = "cuda" if IS_ZERO_GPU or torch.cuda.is_available() else "cpu"

processor = BlipProcessor.from_pretrained(MODEL_ID, local_files_only=LOCAL_ONLY)
model = BlipForConditionalGeneration.from_pretrained(MODEL_ID, local_files_only=LOCAL_ONLY)
model.to(DEVICE)
model.eval()


def gpu(function):
    if not IS_ZERO_GPU or spaces is None:
        return function
    return spaces.GPU(duration=60)(function)


@gpu
def generate_caption(image: Image.Image) -> str:
    if image is None:
        return "Upload an image to generate a caption."

    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {name: value.to(model.device) for name, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=50, num_beams=5)
    return processor.decode(output[0], skip_special_tokens=True).strip()


with gr.Blocks(title="Image Caption Studio") as demo:
    gr.Markdown(
        """
        # Image Caption Studio
        Upload an image and generate a caption with BLIP.

        The public Hugging Face deployment uses ZeroGPU for inference.
        Fine-tuning remains available through the local FastAPI application.
        """
    )
    with gr.Row():
        image_input = gr.Image(type="pil", label="Image")
        caption_output = gr.Textbox(label="Generated caption", lines=4)
    submit = gr.Button("Generate caption", variant="primary")
    submit.click(generate_caption, inputs=image_input, outputs=caption_output)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
