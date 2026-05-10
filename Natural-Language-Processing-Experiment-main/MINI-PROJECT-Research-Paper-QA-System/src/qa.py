from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.processing import DocumentChunk


def load_qa_pipeline(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.eval()
    return {"tokenizer": tokenizer, "model": model}


def _select_answer_span(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    valid_token_indices: list[int],
    max_answer_len: int = 40,
) -> tuple[int, int, float]:
    best_score = float("-inf")
    best_start = 0
    best_end = 0

    start_scores = start_logits.tolist()
    end_scores = end_logits.tolist()

    valid_index_set = set(valid_token_indices)

    for start_idx in valid_token_indices:
        start_score = start_scores[start_idx]
        max_end = min(len(end_scores), start_idx + max_answer_len)
        for end_idx in range(start_idx, max_end):
            if end_idx not in valid_index_set:
                continue
            span_score = start_score + end_scores[end_idx]
            if span_score > best_score:
                best_score = float(span_score)
                best_start = start_idx
                best_end = end_idx

    return best_start, best_end, best_score


@dataclass
class QuestionAnswerer:
    qa_pipeline: dict
    max_length: int = 512

    def _extract_answer(self, question: str, context: str) -> dict:
        tokenizer = self.qa_pipeline["tokenizer"]
        model = self.qa_pipeline["model"]

        encoded = tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation="only_second",
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        offset_mapping = encoded.pop("offset_mapping")[0].tolist()
        sequence_ids = encoded.sequence_ids(0)

        with torch.no_grad():
            outputs = model(**encoded)

        valid_token_indices = [
            idx
            for idx, token_type in enumerate(sequence_ids)
            if token_type == 1 and offset_mapping[idx] != [0, 0]
        ]
        if not valid_token_indices:
            return {"answer": "", "score": 0.0}

        start_idx, end_idx, score = _select_answer_span(
            outputs.start_logits[0],
            outputs.end_logits[0],
            valid_token_indices,
        )

        start_char = offset_mapping[start_idx][0]
        end_char = offset_mapping[end_idx][1]
        answer = context[start_char:end_char].strip()

        if not answer:
            return {"answer": "", "score": 0.0}

        confidence = torch.sigmoid(torch.tensor(score)).item()
        return {"answer": answer, "score": float(confidence)}

    def answer(self, question: str, retrieved_chunks: list[DocumentChunk]) -> dict:
        candidates = []
        for chunk in retrieved_chunks:
            result = self._extract_answer(question, chunk.text)
            candidates.append(
                {
                    "answer": result["answer"].strip() or "No answer found in this chunk.",
                    "score": float(result["score"]),
                    "context": chunk.text,
                    "section": chunk.section,
                    "page_label": chunk.page_number if chunk.page_number is not None else "-",
                    "chunk_id": chunk.chunk_id,
                }
            )

        ranked = sorted(candidates, key=lambda item: item["score"], reverse=True)
        return {
            "best_answer": ranked[0],
            "candidates": ranked,
        }
