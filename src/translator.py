"""MarianMT translator for English to Indonesian sentence translation."""

from __future__ import annotations

import re

import pysbd
import torch
from transformers import MarianMTModel, MarianTokenizer


class MarianTranslator:
    """Wraps a MarianMT checkpoint with sentence splitting and batched inference."""

    def __init__(
        self,
        model_name_or_path: str,
        max_length: int = 128,
        device: str | None = None,
        adapter_dir: str | None = None,
    ):
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = MarianTokenizer.from_pretrained(model_name_or_path)
        self.model = MarianMTModel.from_pretrained(model_name_or_path).to(self.device).eval()
        if adapter_dir:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_dir).to(self.device).eval()
        self.segmenter = pysbd.Segmenter(language="en", clean=False)

    def split(self, text: str, min_words: int = 3) -> list[str]:
        text = re.sub(r"\s+", " ", str(text).replace("\u00ad", "")).strip()
        if not text:
            return []
        return [s.strip() for s in self.segmenter.segment(text) if len(s.split()) >= min_words]

    def translate_sentences(self, sentences: list[str], batch_size: int = 32, num_beams: int = 4) -> list[str]:
        outputs: list[str] = []
        for start in range(0, len(sentences), batch_size):
            chunk = [s if s.strip() else "." for s in sentences[start : start + batch_size]]
            batch = self.tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self.device)
            with torch.no_grad():
                generated = self.model.generate(
                    **batch,
                    max_length=self.max_length,
                    num_beams=num_beams,
                )
            outputs.extend(self.tokenizer.batch_decode(generated, skip_special_tokens=True))
        return outputs

    def translate_abstract(self, paragraph: str, num_beams: int = 4) -> dict:
        sentences = self.split(paragraph)
        translations = self.translate_sentences(sentences, num_beams=num_beams) if sentences else []
        return {
            "sentences": sentences,
            "translations": translations,
            "paragraph": " ".join(translations),
        }
