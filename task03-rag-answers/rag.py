from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

NOT_FOUND_MESSAGE = (
    "Not in the documents: I could not find sufficient evidence in the "
    "indexed documents to answer this question."
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "from", "with", "into",
    "and", "or", "but", "not", "no", "if", "as", "that", "this", "these",
    "those", "it", "its", "they", "them", "their", "we", "our", "you",
    "your", "my", "me", "i", "he", "she", "what", "how", "when", "where",
    "who", "why", "which", "do", "does", "did", "can", "could", "will",
    "would", "shall", "should", "may", "might", "must", "has", "have",
    "had", "any", "all", "than", "then", "about", "per", "also", "up",
    "s", "t", "m", "d", "re", "ve", "ll",
}

DEMO_QUESTIONS: list[tuple[str, str]] = [
    (
        "Answerable 1 (Damage SOP)",
        "How quickly must we inspect a damaged crate and how many photos are required?",
    ),
    (
        "Answerable 2 (Cancellation Reversal)",
        "What is the policy when a client asks to ignore an earlier cancellation request?",
    ),
    (
        "Answerable 3 (Backorder Hold)",
        "What happens when items on an order are backordered, and how long can stock be held?",
    ),
    (
        "Answerable 4 (Weather Delay SLA)",
        "What is the SLA for notifying a customer when a Hyderabad hub shipment is delayed by heavy rain?",
    ),
    (
        "Out-of-scope 1 (Unrelated)",
        "What is the company annual maternity leave policy for HR staff?",
    ),
    (
        "Out-of-scope 2 (In-domain trap)",
        "What is the international customs duty rate for shipping electronics to Germany?",
    ),
]


@dataclass
class Chunk:
    chunk_id: str
    source: str
    heading: str
    text: str
    embedding: dict[str, float]


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    coverage: float
    matched_terms: list[str]


@dataclass
class RagAnswer:
    question: str
    grounded: bool
    answer: str
    retrieved: list[RetrievalResult]
    reason: str


def _normalize_token(word: str) -> str:
    """Lightweight English stemmer so inflections align across queries and docs."""
    if len(word) <= 3:
        return word
    if word.endswith(("ies", "ied")) and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] != "s":
            stem = stem[:-1]
        return stem
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] != "s":
            stem = stem[:-1]
        return stem
    if word.endswith(("xes", "ches", "shes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word = word[:-1]
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    raw_words = re.findall(r"[a-z0-9]+", text.lower())
    tokens: list[str] = []
    for word in raw_words:
        if word in STOPWORDS or len(word) <= 1:
            continue
        norm = _normalize_token(word)
        if norm not in STOPWORDS and len(norm) > 1:
            tokens.append(norm)
    return tokens


def extract_features(text: str) -> tuple[list[str], list[str]]:
    unigrams = tokenize(text)
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams, unigrams + bigrams


def chunk_markdown_document(
    source: str,
    content: str,
    chunk_size: int = 380,
    overlap: int = 80,
) -> list[tuple[str, str, str, str]]:
    """Split a markdown document into overlapping section-aware chunks.

    Returns tuples of (chunk_id, source, heading, text).
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size.")

    blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if b.strip()]
    active_heading = source
    sections: list[tuple[str, str]] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if len(lines) == 1 and lines[0].startswith("#"):
            active_heading = lines[0].lstrip("#").strip()
            continue
        if lines[0].startswith("#"):
            active_heading = lines[0].lstrip("#").strip()
            body = " ".join(lines[1:]).strip()
            if body:
                sections.append((active_heading, body))
        else:
            sections.append((active_heading, " ".join(lines)))

    chunks: list[tuple[str, str, str, str]] = []
    counter = 0

    for heading, body in sections:
        full_text = f"{heading}: {body}"
        if len(full_text) <= chunk_size:
            chunks.append((f"chunk-{counter}", source, heading, full_text))
            counter += 1
            continue

        start = 0
        step = max(1, chunk_size - overlap)
        while start < len(full_text):
            end = min(len(full_text), start + chunk_size)
            if end < len(full_text):
                split_at = full_text.rfind(" ", start, end)
                if split_at > start + step // 2:
                    end = split_at
            piece = full_text[start:end].strip()
            if piece:
                chunks.append((f"chunk-{counter}", source, heading, piece))
                counter += 1
            if end >= len(full_text):
                break
            next_start = max(start + 1, end - overlap)
            align = full_text.find(" ", next_start)
            if 0 < align < end:
                next_start = align + 1
            start = next_start

    return chunks


class TfidfEmbedder:
    """L2-normalized sublinear TF-IDF + bigram sparse vector embedder."""

    def __init__(self, idf: Optional[dict[str, float]] = None) -> None:
        self.idf: dict[str, float] = idf or {}

    def fit(self, texts: list[str]) -> None:
        doc_freq: dict[str, int] = {}
        for text in texts:
            _, features = extract_features(text)
            for term in set(features):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        n_docs = len(texts)
        self.idf = {
            term: math.log((1 + n_docs) / (1 + count)) + 1.0
            for term, count in sorted(doc_freq.items())
        }

    def transform(self, text: str) -> dict[str, float]:
        _, features = extract_features(text)
        counts: dict[str, int] = {}
        for term in features:
            if term in self.idf:
                counts[term] = counts.get(term, 0) + 1
        if not counts:
            return {}
        raw = {
            term: (1.0 + math.log(tf)) * self.idf[term]
            for term, tf in counts.items()
        }
        norm = math.sqrt(sum(val * val for val in raw.values()))
        if norm == 0.0:
            return {}
        return {term: round(val / norm, 6) for term, val in raw.items()}


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b[term] for term, val in vec_a.items() if term in vec_b)


def build_index(
    docs_dir: Path,
    index_path: Path,
    chunk_size: int = 380,
    overlap: int = 80,
) -> tuple[list[Chunk], TfidfEmbedder]:
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    doc_files = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix in {".md", ".txt"}
    )
    if not doc_files:
        raise ValueError(f"No .md or .txt documents found in {docs_dir}")

    raw_chunks: list[tuple[str, str, str, str]] = []
    for doc_path in doc_files:
        content = doc_path.read_text(encoding="utf-8")
        raw_chunks.extend(
            chunk_markdown_document(
                source=doc_path.name,
                content=content,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    embedder = TfidfEmbedder()
    embedder.fit([text for _, _, _, text in raw_chunks])

    chunks = [
        Chunk(
            chunk_id=chunk_id,
            source=source,
            heading=heading,
            text=text,
            embedding=embedder.transform(text),
        )
        for chunk_id, source, heading, text in raw_chunks
    ]

    payload = {
        "embedding_method": "tfidf_word_unigram_bigram_l2",
        "embedding_dim": len(embedder.idf),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "documents": [p.name for p in doc_files],
        "idf": embedder.idf,
        "chunks": [asdict(c) for c in chunks],
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return chunks, embedder


def load_index(index_path: Path) -> tuple[list[Chunk], TfidfEmbedder]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    embedder = TfidfEmbedder(idf=data["idf"])
    chunks = [Chunk(**item) for item in data["chunks"]]
    return chunks, embedder


def ensure_index(
    docs_dir: Path,
    index_path: Path,
    chunk_size: int = 380,
    overlap: int = 80,
) -> tuple[list[Chunk], TfidfEmbedder]:
    if index_path.exists():
        return load_index(index_path)
    return build_index(docs_dir, index_path, chunk_size=chunk_size, overlap=overlap)


def retrieve(
    question: str,
    chunks: list[Chunk],
    embedder: TfidfEmbedder,
    top_k: int = 3,
    min_score: float = 0.16,
    min_coverage: float = 0.35,
) -> tuple[bool, list[RetrievalResult], str]:
    q_unigrams = set(tokenize(question))
    if not q_unigrams:
        return False, [], "Query has no searchable content terms."

    q_vec = embedder.transform(question)
    if not q_vec:
        return False, [], "No query terms exist in the document vocabulary."

    min_matched = 1 if len(q_unigrams) == 1 else min(2, len(q_unigrams))
    scored: list[RetrievalResult] = []
    for chunk in chunks:
        c_unigrams = set(tokenize(chunk.text))
        matched = sorted(q_unigrams & c_unigrams)
        coverage = len(matched) / len(q_unigrams)
        score = cosine_similarity(q_vec, chunk.embedding)
        scored.append(
            RetrievalResult(
                chunk=chunk,
                score=score,
                coverage=coverage,
                matched_terms=matched,
            )
        )

    scored.sort(key=lambda r: (r.score, r.coverage, r.chunk.chunk_id), reverse=True)
    qualifying = [
        r
        for r in scored
        if r.score >= min_score
        and r.coverage >= min_coverage
        and len(r.matched_terms) >= min_matched
    ]

    if not qualifying:
        top = scored[0]
        reason = (
            f"Top candidate {top.chunk.source}#{top.chunk.chunk_id} failed "
            f"grounding gate (score={top.score:.3f} vs min {min_score:.2f}, "
            f"coverage={top.coverage:.2f} vs min {min_coverage:.2f}, "
            f"matched={len(top.matched_terms)} vs min {min_matched})."
        )
        return False, scored[:top_k], reason

    selected = qualifying[:top_k]
    selected_ids = {(r.chunk.source, r.chunk.chunk_id) for r in selected}
    covered: set[str] = set()
    for r in selected:
        covered.update(r.matched_terms)
    uncovered = q_unigrams - covered

    if uncovered and len(selected) < top_k:
        complementary = [
            r
            for r in scored
            if (r.chunk.source, r.chunk.chunk_id) not in selected_ids
            and r.score >= max(0.10, min_score * 0.6)
            and (set(r.matched_terms) & uncovered)
        ]
        complementary.sort(
            key=lambda r: (
                sum(embedder.idf.get(t, 1.0) for t in set(r.matched_terms) & uncovered),
                r.chunk.source == selected[0].chunk.source,
                r.score,
            ),
            reverse=True,
        )
        for r in complementary:
            if len(selected) >= top_k:
                break
            new_terms = set(r.matched_terms) & uncovered
            if not new_terms:
                continue
            selected.append(r)
            selected_ids.add((r.chunk.source, r.chunk.chunk_id))
            uncovered -= new_terms

    return True, selected, "Passed grounding threshold."


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"^[^:]{2,80}:\s*", "", text, count=1)
    parts = re.split(r"(?<=[.!?])\s+", cleaned.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 12]


def generate_extractive_answer(
    question: str,
    retrieved: list[RetrievalResult],
    embedder: TfidfEmbedder,
    max_sentences: int = 2,
) -> str:
    q_unigrams, q_all = extract_features(question)
    q_uni_set = set(q_unigrams)
    q_bi_set = set(q_all) - q_uni_set

    candidates: list[tuple[int, set[str], set[str], str, str]] = []
    for rank, item in enumerate(retrieved):
        cite = f"[{item.chunk.source}#{item.chunk.chunk_id}]"
        for sentence in _split_sentences(item.chunk.text):
            s_uni, s_all = extract_features(sentence)
            s_uni_set = set(s_uni)
            s_bi_set = set(s_all) - s_uni_set
            if q_uni_set & s_uni_set:
                candidates.append((rank, q_uni_set & s_uni_set, q_bi_set & s_bi_set, sentence, cite))

    if not candidates:
        first = retrieved[0]
        return f"{first.chunk.text} [{first.chunk.source}#{first.chunk.chunk_id}]"

    chosen: list[str] = []
    seen: set[str] = set()
    covered: set[str] = set()
    for _ in range(max_sentences):
        best_key = -1.0
        best_item = None
        for cand in candidates:
            rank, matched_uni, matched_bi, sentence, cite = cand
            if sentence in seen:
                continue
            new_uni = matched_uni - covered
            old_uni = matched_uni & covered
            score = (
                sum(embedder.idf.get(t, 1.0) for t in new_uni)
                + 0.45 * sum(embedder.idf.get(t, 1.0) for t in old_uni)
                + 0.25 * sum(embedder.idf.get(t, 1.0) for t in matched_bi)
                + (0.25 if rank == 0 else 0.0)
            )
            if score > best_key:
                best_key = score
                best_item = cand
        if best_item is None:
            break
        _, matched_uni, _, sentence, cite = best_item
        seen.add(sentence)
        covered.update(matched_uni)
        chosen.append(f"{sentence} {cite}")
    return " ".join(chosen)


def build_grounded_prompt(question: str, retrieved: list[RetrievalResult]) -> str:
    passages = "\n\n".join(
        f"[{r.chunk.source}#{r.chunk.chunk_id}] {r.chunk.text}" for r in retrieved
    )
    return (
        "Answer the user question strictly using the passages below. "
        "Cite every factual claim inline using the exact format "
        "[source#chunk-id]. Do not use outside knowledge. If the passages "
        "do not answer the question, reply exactly: Not in the documents.\n\n"
        f"Passages:\n{passages}\n\n"
        f"Question: {question}"
    )


def call_openai_compatible_api(prompt: str) -> str:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL")
    if not api_key or not model:
        raise EnvironmentError(
            "Set LLM_API_KEY (or OPENAI_API_KEY) and LLM_MODEL to use --backend api."
        )

    payload = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API HTTP {exc.code}: {detail}") from exc

    return body["choices"][0]["message"]["content"].strip()


def answer_question(
    question: str,
    chunks: list[Chunk],
    embedder: TfidfEmbedder,
    top_k: int = 3,
    min_score: float = 0.16,
    min_coverage: float = 0.35,
    backend: str = "local",
) -> RagAnswer:
    grounded, retrieved, reason = retrieve(
        question=question,
        chunks=chunks,
        embedder=embedder,
        top_k=top_k,
        min_score=min_score,
        min_coverage=min_coverage,
    )
    if not grounded:
        return RagAnswer(
            question=question,
            grounded=False,
            answer=NOT_FOUND_MESSAGE,
            retrieved=retrieved,
            reason=reason,
        )

    if backend == "api":
        prompt = build_grounded_prompt(question, retrieved)
        response = call_openai_compatible_api(prompt)
        if "not in the documents" in response.lower():
            return RagAnswer(
                question=question,
                grounded=False,
                answer=NOT_FOUND_MESSAGE,
                retrieved=retrieved,
                reason="LLM judged the retrieved passages insufficient.",
            )
        answer_text = response
    else:
        answer_text = generate_extractive_answer(question, retrieved, embedder)

    return RagAnswer(
        question=question,
        grounded=True,
        answer=answer_text,
        retrieved=retrieved,
        reason=reason,
    )


def format_result(label: str, result: RagAnswer) -> str:
    lines = [
        f"=== {label} ===",
        f"Question : {result.question}",
        f"Grounded : {'YES' if result.grounded else 'NO'}",
        f"Answer   : {result.answer}",
    ]
    if not result.grounded:
        lines.append(f"Reason   : {result.reason}")
    lines.append("Retrieved passages:")
    if not result.retrieved:
        lines.append("  (none)")
    for idx, item in enumerate(result.retrieved, start=1):
        lines.append(
            f"  [{idx}] {item.chunk.source}#{item.chunk.chunk_id} "
            f"(score={item.score:.3f}, coverage={item.coverage:.2f}, "
            f"matched={item.matched_terms})"
        )
        lines.append(f"      {item.chunk.text}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local RAG script: chunk, embed, retrieve, cite, or refuse honestly."
    )
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--index-path", type=Path, default=Path("index.json"))
    parser.add_argument("--chunk-size", type=int, default=380)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.16)
    parser.add_argument("--min-coverage", type=float, default=0.35)
    parser.add_argument("--backend", choices=["local", "api"], default="local")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("index", help="Chunk and embed all docs into index.json.")

    ask_parser = subparsers.add_parser("ask", help="Answer a single question.")
    ask_parser.add_argument("question", help="Question to answer from indexed docs.")

    subparsers.add_parser(
        "demo", help="Run 4 answerable + 2 out-of-scope demo questions."
    )
    args = parser.parse_args()

    if args.command == "index":
        chunks, embedder = build_index(
            args.docs_dir,
            args.index_path,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
        sources = sorted({c.source for c in chunks})
        print(
            f"Indexed {len(sources)} documents into {len(chunks)} chunks "
            f"(embedding_dim={len(embedder.idf)}) -> {args.index_path}"
        )
        return

    chunks, embedder = ensure_index(
        args.docs_dir,
        args.index_path,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    if args.command == "ask":
        result = answer_question(
            question=args.question,
            chunks=chunks,
            embedder=embedder,
            top_k=args.top_k,
            min_score=args.min_score,
            min_coverage=args.min_coverage,
            backend=args.backend,
        )
        print(format_result("Query", result))
        return

    for label, question in DEMO_QUESTIONS:
        result = answer_question(
            question=question,
            chunks=chunks,
            embedder=embedder,
            top_k=args.top_k,
            min_score=args.min_score,
            min_coverage=args.min_coverage,
            backend=args.backend,
        )
        print(format_result(label, result))
        print()


if __name__ == "__main__":
    main()
