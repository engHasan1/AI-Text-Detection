#!/usr/bin/env python3
r"""
تجربة سريعة لنموذج bert_mlp_classifier (DistilBERT + MLP) بدون API أو واجهة.

المتطلبات (مرة واحدة):
  pip install torch transformers numpy

موقع الملف:
  يُبحث أولاً عن bert_mlp_classifier.pth في جذر المشروع، ثم في models/

أمثلة من جذر المشروع (المجلد الذي يحتوي try_classifier.py):
  python try_classifier.py
      نصوص عينة جاهزة للتحقق السريع.

  python try_classifier.py -i
      وضع تفاعلي: اكتب نصاً ثم Enter؛ سطر فارغ للخروج.

  python try_classifier.py -t "نص بالإنجليزية يفضّل أن يكون طويلاً قليلاً."
  python try_classifier.py -t "First sample." -t "Second sample."

  python try_classifier.py --no-samples -t "نص واحد فقط بدون عينات افتراضية."

المخرجات: Human أو AI مع P_AI و P_Human (احتمال يعتمِد على sigmoid).

ملاحظة: رسائل التشغيل في الطرفية بالإنجليزية لتجنب مشاكل الترميز في Windows.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    ROOT / "bert_mlp_classifier.pth",
    ROOT / "models" / "bert_mlp_classifier.pth",
]
DISTILBERT_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 8

DEFAULT_SAMPLES = [
    "Hello, this is a casual human message with enough words to pass the tokenizer.",
    "The quantum mechanical properties of the system can be described by a wave function.",
    "In conclusion, it is important to note that further research may be warranted.",
    "lol i dont think thats how it works but ok whatever you say dude",
]


def find_model_path() -> Path:
    for p in MODEL_CANDIDATES:
        if p.is_file():
            return p
    print("Could not find bert_mlp_classifier.pth. Tried:", file=sys.stderr)
    for p in MODEL_CANDIDATES:
        print(f"  - {p}", file=sys.stderr)
    sys.exit(1)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s.,!?']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class BERT_MLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 768,
        hidden1: int = 512,
        hidden2: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(hidden2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout1(self.relu1(self.fc1(x)))
        x = self.dropout2(self.relu2(self.fc2(x)))
        return self.fc3(x)


def embed_batch(
    texts: list[str],
    tokenizer: AutoTokenizer,
    encoder: AutoModel,
    device: torch.device,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            enc = tokenizer(
                batch,
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = encoder(**enc)
            emb = out.last_hidden_state.mean(dim=1).cpu().numpy()
            chunks.append(emb)
    return np.vstack(chunks)


def load_classifier(path: Path, device: torch.device) -> BERT_MLP:
    m = BERT_MLP().to(device)
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    m.load_state_dict(state)
    m.eval()
    return m


def predict_texts(
    raw_texts: list[str],
    tokenizer: AutoTokenizer,
    encoder: AutoModel,
    classifier: BERT_MLP,
    device: torch.device,
) -> list[dict]:
    cleaned = [clean_text(t) for t in raw_texts]
    emb = embed_batch(cleaned, tokenizer, encoder, device)
    x = torch.tensor(emb, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = classifier(x)
        prob_ai = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
    out: list[dict] = []
    for i, raw in enumerate(raw_texts):
        p_ai = float(prob_ai[i])
        p_h = 1.0 - p_ai
        label = "AI" if p_ai >= 0.5 else "Human"
        out.append(
            {
                "text": raw,
                "label": label,
                "probability_ai": p_ai,
                "probability_human": p_h,
            }
        )
    return out


def print_results(rows: list[dict]) -> None:
    print()
    for i, r in enumerate(rows, 1):
        print(f"--- [{i}] {r['label']}  (P_AI={r['probability_ai']:.4f}, P_Human={r['probability_human']:.4f})")
        preview = r["text"][:200] + ("..." if len(r["text"]) > 200 else "")
        print(preview)
        print()


def interactive_loop(tokenizer, encoder, classifier, device: torch.device) -> None:
    print("Interactive mode: type text (English recommended). Empty line = exit.\n")
    while True:
        try:
            line = input("text> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            break
        rows = predict_texts([line], tokenizer, encoder, classifier, device)
        print_results(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local test for bert_mlp_classifier")
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Type texts manually until empty line",
    )
    parser.add_argument(
        "-t", "--text",
        action="append",
        dest="texts",
        metavar="TEXT",
        help="One text (repeat -t for multiple)",
    )
    parser.add_argument(
        "--no-samples",
        action="store_true",
        help="Do not run built-in sample texts",
    )
    args = parser.parse_args()

    model_path = find_model_path()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model file: {model_path}")
    print("Loading DistilBERT (first run may download weights)...")

    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_NAME)
    encoder = AutoModel.from_pretrained(DISTILBERT_NAME).to(device)
    encoder.eval()
    classifier = load_classifier(model_path, device)
    print("Ready.\n")

    to_run: list[str] = []
    if args.texts:
        to_run.extend(args.texts)
    if not args.no_samples and not args.interactive and not args.texts:
        to_run.extend(DEFAULT_SAMPLES)
    if to_run:
        rows = predict_texts(to_run, tokenizer, encoder, classifier, device)
        print_results(rows)

    if not to_run and not args.interactive:
        print(
            "No texts to run. Try: python try_classifier.py | python try_classifier.py -i | -t \"...\"",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.interactive:
        interactive_loop(tokenizer, encoder, classifier, device)


if __name__ == "__main__":
    main()
