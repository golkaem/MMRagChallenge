import tempfile
import unittest
from pathlib import Path

import numpy as np
from baseline import PREFIX, build_index, predict

from challenge import read_jsonl, write_jsonl


class ToyEncoder:
    device = "cpu"

    def peak_mib(self):
        return None

    def encode(self, texts):
        return np.array([[1.0, 0.0] if t.startswith((PREFIX, "x")) else [0.0, 1.0] for t in texts])


class IndexTest(unittest.TestCase):
    def test_batch_order_document_filter_and_ties(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            pages = folder / "pages.jsonl"
            questions = folder / "questions.jsonl"
            index = folder / "index.npz"
            predictions = folder / "predictions.jsonl"
            write_jsonl(
                pages,
                [
                    {"doc_id": "a", "page_id": 1, "ocr_text": "xxxx"},
                    {"doc_id": "b", "page_id": 0, "ocr_text": "xxx"},
                    {"doc_id": "a", "page_id": 2, "ocr_text": ""},
                    {"doc_id": "a", "page_id": 0, "ocr_text": "x"},
                ],
            )
            write_jsonl(questions, [{"doc_id": "a", "question_id": "q", "question": "find"}])
            stats = build_index(ToyEncoder(), pages, index, 2)
            self.assertEqual(stats["index_bytes"], index.stat().st_size)
            predict(ToyEncoder(), index, questions, predictions)
            self.assertEqual(
                list(read_jsonl(predictions)), [{"question_id": "q", "page_ids": [0, 1, 2]}]
            )
