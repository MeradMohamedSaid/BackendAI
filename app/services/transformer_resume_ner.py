from pathlib import Path
from typing import Any


class TransformerResumeNER:
    def __init__(
        self,
        model_dir: Path,
        *,
        stride: int = 64,
        aggregation_gap: int = 2,
    ) -> None:
        self.model_dir = model_dir
        self.stride = stride
        self.aggregation_gap = aggregation_gap
        self.tokenizer = None
        self.model = None
        self.torch = None
        self.labels: list[str] = []

    def load(self) -> None:
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        import torch

        if not self.model_dir.exists():
            raise FileNotFoundError(f"Resume NER model was not found: {self.model_dir}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            local_files_only=True,
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_dir,
            local_files_only=True,
        )
        self.model.eval()
        self.torch = torch
        self.labels = [
            self.model.config.id2label[index]
            for index in sorted(self.model.config.id2label)
        ]

    @property
    def loaded(self) -> bool:
        return self.tokenizer is not None and self.model is not None

    def extract_entities(self, text: str) -> dict[str, list[str]]:
        if not self.loaded:
            raise RuntimeError("resume NER model is not loaded")
        if not text.strip():
            return {}

        encoded = self.tokenizer(
            text,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            stride=self.stride,
            padding=False,
            return_tensors=None,
        )
        offset_batches = encoded.pop("offset_mapping")
        encoded.pop("overflow_to_sample_mapping", None)

        spans: list[dict[str, Any]] = []
        for index, offsets in enumerate(offset_batches):
            inputs = {
                key: self.torch.tensor([value[index]])
                for key, value in encoded.items()
            }
            with self.torch.no_grad():
                logits = self.model(**inputs).logits[0]
                predictions = logits.argmax(dim=-1).tolist()

            for token_index, label_id in enumerate(predictions):
                start, end = offsets[token_index]
                if start == end:
                    continue
                label = self.model.config.id2label[int(label_id)]
                if label == "O":
                    continue
                prefix, _, entity_type = label.partition("-")
                if prefix not in {"B", "I"} or not entity_type:
                    continue
                spans.append(
                    {
                        "start": int(start),
                        "end": int(end),
                        "label": entity_type,
                        "prefix": prefix,
                    }
                )

        return self._spans_to_entities(text, spans)

    def _spans_to_entities(
        self,
        text: str,
        spans: list[dict[str, Any]],
    ) -> dict[str, list[str]]:
        entities: dict[str, list[str]] = {}
        current: dict[str, Any] | None = None

        for span in sorted(spans, key=lambda item: (item["start"], item["end"])):
            if current and span["start"] < current["end"]:
                continue
            if (
                current
                and span["label"] == current["label"]
                and (span["prefix"] == "I" or span["start"] == current["end"])
                and span["start"] - current["end"] <= self.aggregation_gap
            ):
                current["end"] = span["end"]
                continue

            self._add_current_entity(text, entities, current)
            current = {
                "start": span["start"],
                "end": span["end"],
                "label": span["label"],
            }

        self._add_current_entity(text, entities, current)
        return entities

    @staticmethod
    def _add_current_entity(
        text: str,
        entities: dict[str, list[str]],
        current: dict[str, Any] | None,
    ) -> None:
        if not current:
            return
        value = text[current["start"] : current["end"]].strip(" \t\n\r,;:")
        if not value:
            return
        values = entities.setdefault(current["label"], [])
        if value not in values:
            values.append(value)
