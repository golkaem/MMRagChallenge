"""Гибридный поиск страниц: BM25 по чанкам OCR + MiniLM + структурные признаки."""

import argparse
import collections
import heapq
import json
import math
import pickle
import re
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np

from challenge import read_jsonl, write_jsonl

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LENGTH = 384
CHUNK_WORDS = 200
CHUNK_STRIDE = 100

# Веса гибридного объединения и бонусов (подобраны на dev)
DENSE_WEIGHT = 0.5
BM25_WEIGHT = 0.5
IMAGE_BONUS = 0.9
TABLE_BONUS = 0.5
PAGE_REF_BONUS = 0.9
PAGE_RANGE_BONUS = 0.4

@dataclass
class Config:
    dense_weight: float = DENSE_WEIGHT
    bm25_weight: float = BM25_WEIGHT
    image_bonus: float = IMAGE_BONUS
    table_bonus: float = TABLE_BONUS
    page_ref_bonus: float = PAGE_REF_BONUS
    page_range_bonus: float = PAGE_RANGE_BONUS

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP_WORDS = set(
    "a an the and or of to in on for is are was were be been being with by from as at "
    "that this these those it its what which who whom how many much does do did has have "
    "had than then there their they them can could should would will about into over after "
    "before between under above out up down no not".split()
)
VISUAL_RE = re.compile(
    r"\b(charts?|graphs?|figures?|diagrams?|maps?|images?|pictures?|photos?|"
    r"pie chart|bar chart|visuals?)\b",
    re.IGNORECASE,
)
TABLE_RE = re.compile(r"\btables?\b", re.IGNORECASE)
FIRST_N_PAGES_RE = re.compile(r"\bfirst\s+(\d+)\s+pages?\b", re.IGNORECASE)

WORD_NUMBERS = {w: i for i, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), 1)}
ORDINALS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
ORDINAL_PAGE_RE = re.compile(r"\b(" + "|".join(ORDINALS) + r")\s+page\b", re.IGNORECASE)
PAGE_N_RE = re.compile(r"\bpage\s+(\d+|[a-z]+)\b", re.IGNORECASE)


def page_hints(question):
    """Номера страниц из вопроса -> нулевой page_id."""
    hints = {}
    for m in ORDINAL_PAGE_RE.finditer(question):
        pid = ORDINALS[m.group(1).lower()] - 1
        hints[pid] = hints.get(pid, 0) + 1
    for m in PAGE_N_RE.finditer(question):
        token = m.group(1).lower()
        n = int(token) if token.isdigit() else WORD_NUMBERS.get(token)
        if n:  # None и 0 пропускаем
            hints[n - 1] = hints.get(n - 1, 0) + 1
    return hints


def stem(word):
    if len(word) > 4 and word.endswith("zzes"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text):
    return [stem(w) for w in TOKEN_RE.findall(text.lower()) if w not in STOP_WORDS]


class BM25:
    """Okapi BM25 по чанкам; страница получает максимум по своим чанкам."""

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(docs_tokens)
        self.tf = [collections.Counter(tokens) for tokens in docs_tokens]
        self.lengths = [len(tokens) for tokens in docs_tokens]
        self.avg_length = sum(self.lengths) / max(1, self.n_docs)
        df = collections.Counter()
        for tf in self.tf:
            df.update(tf.keys())
        self.idf = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query_tokens):
        result = [0.0] * self.n_docs
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                freq = tf.get(term, 0)
                if freq:
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                    result[i] += idf * freq * (self.k1 + 1) / (freq + norm)
        return result

    def state(self):
        return {"k1": self.k1, "b": self.b, "tf": self.tf, "lengths": self.lengths,
                "avg_length": self.avg_length, "idf": self.idf}

    @classmethod
    def from_state(cls, state):
        obj = cls.__new__(cls)
        obj.k1, obj.b = state["k1"], state["b"]
        obj.tf, obj.lengths = state["tf"], state["lengths"]
        obj.avg_length, obj.idf = state["avg_length"], state["idf"]
        obj.n_docs = len(obj.tf)
        return obj


class Encoder:
    def __init__(self, model_dir=None, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        source = model_dir or MODEL
        kwargs = {} if model_dir else {"revision": REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        self.model = AutoModel.from_pretrained(source, **kwargs).eval().to(self.device)

    def encode(self, texts, batch_size=2, max_length=MAX_LENGTH):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start : start + batch_size], padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                pooled = self.torch.nn.functional.normalize(pooled, dim=1)
            vectors.append(pooled.float().cpu().numpy())
        return np.vstack(vectors)

    def peak_mib(self):
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated() / 2**20
        return None


def split_chunks(text, width=CHUNK_WORDS, stride=CHUNK_STRIDE):
    words = text.split()
    if not words:
        return [""]
    if len(words) <= width:
        return [text]
    return [" ".join(words[i : i + width]) for i in range(0, len(words), stride)]


def build_index(pages_path, index_dir, batch_size=2, model_dir=None):

    if batch_size <= 0:
        raise ValueError("Нужен положительный batch_size")
    encoder = Encoder(model_dir)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = list(read_jsonl(pages_path))

    # BM25 по перекрывающимся чанкам OCR
    chunk_tokens, chunk_page_index = [], []
    for i, row in enumerate(rows):
        for chunk in split_chunks(row["ocr_text"]):
            chunk_tokens.append(tokenize(chunk))
            chunk_page_index.append(i)
    bm25 = BM25(chunk_tokens)
    bm25_path = index_dir / "bm25.pkl"
    with bm25_path.open("wb") as file:
        pickle.dump({
            "bm25": bm25.state(),
            "chunk_page_index": chunk_page_index,
            "docs": [r["doc_id"] for r in rows],
            "pages": [r["page_id"] for r in rows],
        }, file)
    bm25_seconds = time.perf_counter() - start

    # Плотные эмбеддинги MiniLM (mean pooling), сортировка по длине для ровных батчей
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ocr_text"]))
    vectors = np.zeros((len(rows), 384), dtype=np.float32)
    for pos in range(0, len(order), batch_size):
        ids = order[pos : pos + batch_size]
        vectors[ids] = encoder.encode([rows[i]["ocr_text"] for i in ids], batch_size)
    dense_path = index_dir / "dense.npz"
    np.savez(
        dense_path,
        vectors=vectors,
        docs=np.array([r["doc_id"] for r in rows]),
        pages=np.array([r["page_id"] for r in rows], dtype=np.int64),
        has_image=np.array([any(b["type"] == "image" for b in r["blocks"]) for r in rows]),
        has_table=np.array([any(b["type"] == "table" for b in r["blocks"]) for r in rows]),
    )
    return {
        "device": encoder.device,
        "pages": len(rows),
        "chunks": len(chunk_tokens),
        "dense_index_bytes": dense_path.stat().st_size,
        "bm25_index_bytes": bm25_path.stat().st_size,
        "bm25_seconds": bm25_seconds,
        "index_bytes": dense_path.stat().st_size + bm25_path.stat().st_size,
        "seconds": time.perf_counter() - start,
        "peak_vram_mib": encoder.peak_mib(),
    }


def structural_bonus(question, page_id, has_image, has_table, cfg):
    hints = page_hints(question)
    range_max = None
    match = FIRST_N_PAGES_RE.search(question)
    if match:
        range_max = int(match.group(1))
    in_range = range_max is None or page_id < range_max
    bonus = 0.0
    if VISUAL_RE.search(question) and has_image and in_range:
        bonus += cfg.image_bonus
    if TABLE_RE.search(question) and has_table and in_range:
        bonus += cfg.table_bonus
    if page_id in hints:
        bonus += cfg.page_ref_bonus * hints[page_id]
    if range_max is not None and page_id < range_max:
        bonus += cfg.page_range_bonus / range_max
    return bonus


def search(index_dir, questions_path, output, model_dir=None, cfg=None):
    cfg = cfg or Config()
    index_dir = Path(index_dir)
    with np.load(index_dir / "dense.npz", allow_pickle=False) as f:
        vectors, docs = f["vectors"], f["docs"]
        pages, has_image, has_table = f["pages"], f["has_image"], f["has_table"]
    with (index_dir / "bm25.pkl").open("rb") as file:
        saved = pickle.load(file)
    bm25 = BM25.from_state(saved["bm25"])
    chunk_page_index = saved["chunk_page_index"]
    chunk_page_ids = pages[chunk_page_index]
    chunk_docs = docs[chunk_page_index]

    doc_indices = {}
    for i, doc_id in enumerate(docs):
        doc_indices.setdefault(str(doc_id), []).append(i)

    encoder = Encoder(model_dir) if cfg.dense_weight > 0 else None
    predictions, latencies = [], []
    for q in read_jsonl(questions_path):
        start = time.perf_counter()
        doc_id = q["doc_id"]
        ids = np.array(doc_indices.get(doc_id, []), dtype=np.int64)
        if not len(ids):
            raise ValueError(f"Документ отсутствует в индексе: {doc_id}")
        page_ids = pages[ids]

        # BM25: максимум по чанкам страницы внутри нужного документа
        bm_scores = bm25.scores(tokenize(q["question"]))
        bm_by_page = {}
        for score, page_id, chunk_doc in zip(bm_scores, chunk_page_ids, chunk_docs):
            if chunk_doc == doc_id and score > 0:
                pid = int(page_id)
                if score > bm_by_page.get(pid, 0.0):
                    bm_by_page[pid] = score

        # Плотный канал MiniLM
        if encoder is not None:
            query_vec = encoder.encode([q["question"]], batch_size=1)[0]
            dense_scores = vectors[ids] @ query_vec
        else:
            dense_scores = np.zeros(len(ids))

        bm_values = np.array([bm_by_page.get(int(p), 0.0) for p in page_ids])
        bm_max, dense_max = float(bm_values.max()), float(dense_scores.max())
        fused = {}
        for j, idx in enumerate(ids):
            pid = int(pages[idx])
            bn = float(bm_values[j] / bm_max) if bm_max > 0 else 0.0
            dn = float(dense_scores[j] / dense_max) if dense_max > 0 else 0.0
            score = cfg.bm25_weight * bn + cfg.dense_weight * dn
            score += structural_bonus(q["question"], pid, bool(has_image[idx]),
                                      bool(has_table[idx]), cfg)
            fused[pid] = score

        k = min(5, len(fused))
        best = heapq.nsmallest(k, fused.items(), key=lambda item: (-item[1], item[0]))
        predictions.append({"question_id": q["question_id"], "page_ids": [pid for pid, _ in best]})
        latencies.append(1000 * (time.perf_counter() - start))

    write_jsonl(output, predictions)
    return {
        "device": encoder.device if encoder else "cpu",
        "questions": len(predictions),
        "search_ms": sum(latencies),
        "p95_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "peak_vram_mib": encoder.peak_mib() if encoder else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["index", "search"])
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--index-dir", type=Path, default=Path("runs/retrieval"))
    parser.add_argument("--pages", type=Path, default=Path("data/pages.jsonl"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path)

    parser.add_argument("--dense-weight", type=float)
    parser.add_argument("--bm25-weight", type=float)
    parser.add_argument("--image-bonus", type=float)
    parser.add_argument("--table-bonus", type=float)
    parser.add_argument("--page-ref-bonus", type=float)
    parser.add_argument("--page-range-bonus", type=float)
    parser.add_argument("--no-structure", action="store_true",
                        help="обнулить все структурные бонусы")

    args = parser.parse_args()
    if args.action == "index":
        stats = build_index(args.pages, args.index_dir, args.batch_size, args.model_dir)
    else:
        overrides = {k: v for k, v in {
            "dense_weight": args.dense_weight, "bm25_weight": args.bm25_weight,
            "image_bonus": args.image_bonus, "table_bonus": args.table_bonus,
            "page_ref_bonus": args.page_ref_bonus, "page_range_bonus": args.page_range_bonus,
        }.items() if v is not None}
        if args.no_structure:
            overrides.update(image_bonus=0, table_bonus=0, page_ref_bonus=0, page_range_bonus=0)
        stats = search(args.index_dir, f"data/{args.split}.jsonl",
                       args.output or f"runs/solution_{args.split}.jsonl",
                       args.model_dir, Config(**overrides))
        
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
