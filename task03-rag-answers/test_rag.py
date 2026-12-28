import math
import tempfile
import unittest
from pathlib import Path

from rag import (
    DEMO_QUESTIONS,
    NOT_FOUND_MESSAGE,
    answer_question,
    build_grounded_prompt,
    build_index,
    chunk_markdown_document,
    load_index,
    retrieve,
)

DOCS_DIR = Path(__file__).parent / "docs"


class RagPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.index_path = Path(self.tmp.name) / "index.json"
        self.chunks, self.embedder = build_index(DOCS_DIR, self.index_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_chunking_creates_overlapping_chunks(self) -> None:
        long_text = "# Section\n\n" + " ".join(f"policyword{i}" for i in range(120))
        parts = chunk_markdown_document(
            "sample.md", long_text, chunk_size=220, overlap=60
        )
        self.assertGreaterEqual(len(parts), 3)
        tokens_0 = set(parts[0][3].split())
        tokens_1 = set(parts[1][3].split())
        self.assertTrue(tokens_0 & tokens_1)

    def test_embeddings_are_l2_normalized(self) -> None:
        for chunk in self.chunks:
            norm = math.sqrt(sum(v * v for v in chunk.embedding.values()))
            self.assertAlmostEqual(norm, 1.0, places=4)

    def test_index_save_and_load_roundtrip(self) -> None:
        loaded_chunks, loaded_embedder = load_index(self.index_path)
        self.assertEqual(len(loaded_chunks), len(self.chunks))
        self.assertEqual(loaded_embedder.idf, self.embedder.idf)
        self.assertEqual(loaded_chunks[0].embedding, self.chunks[0].embedding)

    def test_answerable_queries_cite_expected_source(self) -> None:
        expected_sources = [
            "damage_inspection_sop.md",
            "cancellations_refunds_policy.md",
            "inventory_backorder_policy.md",
            "sla_delivery_policy.md",
        ]
        for (_, question), expected_doc in zip(DEMO_QUESTIONS[:4], expected_sources):
            result = answer_question(question, self.chunks, self.embedder)
            self.assertTrue(result.grounded, f"Expected grounded for: {question}")
            self.assertEqual(result.retrieved[0].chunk.source, expected_doc)
            self.assertIn(f"[{expected_doc}#", result.answer)

    def test_out_of_scope_unrelated_query_refuses(self) -> None:
        _, question = DEMO_QUESTIONS[4]
        result = answer_question(question, self.chunks, self.embedder)
        self.assertFalse(result.grounded)
        self.assertEqual(result.answer, NOT_FOUND_MESSAGE)

    def test_in_domain_trap_query_refuses_via_coverage_gate(self) -> None:
        _, question = DEMO_QUESTIONS[5]
        result = answer_question(question, self.chunks, self.embedder)
        self.assertFalse(result.grounded)
        self.assertEqual(result.answer, NOT_FOUND_MESSAGE)

    def test_stopword_only_query_refuses(self) -> None:
        result = answer_question("what is the and or", self.chunks, self.embedder)
        self.assertFalse(result.grounded)
        self.assertEqual(result.answer, NOT_FOUND_MESSAGE)

    def test_missing_docs_directory_raises_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            build_index(Path(self.tmp.name) / "missing", self.index_path)

    def test_grounded_prompt_requires_citations_and_refusal(self) -> None:
        grounded, retrieved, _ = retrieve(
            DEMO_QUESTIONS[0][1], self.chunks, self.embedder
        )
        self.assertTrue(grounded)
        prompt = build_grounded_prompt(DEMO_QUESTIONS[0][1], retrieved)
        self.assertIn("[source#chunk-id]", prompt)
        self.assertIn("Not in the documents.", prompt)
        self.assertIn("damage_inspection_sop.md#", prompt)


    def test_compound_damage_query_cites_both_chunks(self) -> None:
        _, question = DEMO_QUESTIONS[0]
        result = answer_question(question, self.chunks, self.embedder)
        self.assertTrue(result.grounded)
        self.assertIn("2 hours", result.answer)
        self.assertIn("4 clear photos", result.answer)
        self.assertIn("damage_inspection_sop.md#chunk-0", result.answer)
        self.assertIn("damage_inspection_sop.md#chunk-1", result.answer)


if __name__ == "__main__":
    unittest.main()
