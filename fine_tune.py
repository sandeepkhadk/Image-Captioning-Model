import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    Trainer,
    TrainingArguments,
)


class CaptionDataset(Dataset):
    def __init__(self, records, processor):
        self.records = records
        self.processor = processor

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = Image.open(record["image"]).convert("RGB")
        encoding = self.processor(
            images=image,
            text=record["caption"],
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        return {
            "pixel_values": encoding["pixel_values"].squeeze(0),
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": encoding["input_ids"].squeeze(0),
        }


def load_jsonl(path):
    records = []
    path = Path(path)
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                record = json.loads(line)
                if Path(record["image"]).exists() and record.get("caption"):
                    records.append(record)
    return records


def load_flickr_records(base_dir):
    image_dir = base_dir / "dataset" / "Flicker8k_Dataset"
    token_file = base_dir / "dataset" / "Flicker8k_text" / "Flickr8k.token.txt"
    records = []
    if not token_file.exists():
        return records

    captions_by_image = {}
    with token_file.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if "\t" not in line:
                continue
            image_name, caption = line.rstrip("\n").split("\t", 1)
            image_name = image_name.split("#", 1)[0]
            captions_by_image.setdefault(image_name, []).append(caption.strip())

    for image_name, captions in captions_by_image.items():
        image_path = image_dir / image_name
        if image_path.exists():
            records.extend({"image": str(image_path), "caption": caption} for caption in captions[:2])
    return records


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-model", default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--include-flickr", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    records = load_jsonl(args.data)
    if args.include_flickr:
        records.extend(load_flickr_records(base_dir))
    if len(records) < 8:
        raise RuntimeError("At least 8 image-caption samples are required")

    processor = BlipProcessor.from_pretrained(args.base_model)
    model = BlipForConditionalGeneration.from_pretrained(args.base_model)
    dataset = CaptionDataset(records, processor)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=5e-6,
        weight_decay=0.01,
        logging_steps=10,
        save_steps=500,
        save_total_limit=1,
        remove_unused_columns=False,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=dataset)
    trainer.train()
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    print(f"Fine-tuning complete. Saved {len(records)} samples to {output_dir}")


if __name__ == "__main__":
    main()
