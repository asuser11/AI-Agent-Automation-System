"""Offline unit tests for pluggable RAG subsystem and grounded tools (no API key required)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

if HAS_NUMPY:
    from ai_agent_system.knowledge import (
        chunk_text,
        cosine_top_k,
        keyword_retrieve,
        normalize_vectors,
        read_supported_documents,
    )
    from ai_agent_system.tools import (
        analyze_structured_data,
        bind_rag,
        calculate_battery_backup,
        draft_support_ticket,
        search_knowledge_base,
    )


class _StubRAG:
    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.45):
        if "e04" in query.lower():
            return [
                {
                    "chunk_id": "solar_manual.txt#c0",
                    "source": "solar_manual.txt",
                    "score": 0.91,
                    "text": "Error E04 Overload Fault",
                }
            ]
        return []


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestOfflineRAGAndTools(unittest.TestCase):
    def test_chunk_text_overlap_and_ids(self):
        text = "A" * 500
        chunks = chunk_text(text, source="doc.txt", chunk_size=200, overlap=50)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0]["chunk_id"], "doc.txt#c0")
        self.assertEqual(chunks[1]["chunk_id"], "doc.txt#c1")
        with self.assertRaises(ValueError):
            chunk_text(text, source="doc.txt", chunk_size=100, overlap=100)

    def test_cosine_top_k_threshold(self):
        vecs = normalize_vectors(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        chunks = [
            {"chunk_id": "a#c0", "source": "a", "text": "inverter overload"},
            {"chunk_id": "b#c0", "source": "b", "text": "battery warranty"},
        ]
        matches = cosine_top_k(vecs, np.array([1.0, 0.0], dtype=np.float32), chunks, top_k=2, min_score=0.5)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["chunk_id"], "a#c0")

    def test_read_solar_manual_and_keyword_fallback(self):
        docs = read_supported_documents(str(ROOT / "data"))
        self.assertTrue(any(name == "solar_manual.txt" for name, _ in docs))
        chunks = []
        for name, content in docs:
            chunks.extend(chunk_text(content, name, chunk_size=350, overlap=50))
        hits = keyword_retrieve("Error E04 overload", chunks, top_k=2)
        self.assertTrue(hits)
        self.assertIn("E04", hits[0]["text"])

    def test_calculate_battery_backup_validation(self):
        ok = calculate_battery_backup(5.0, 1000.0, efficiency=0.90)
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["estimated_backup_hours"], 4.5)
        self.assertEqual(calculate_battery_backup(-1, 500)["status"], "error")
        self.assertEqual(calculate_battery_backup(5, 0)["status"], "error")
        self.assertEqual(calculate_battery_backup(5, 500, efficiency=1.5)["status"], "error")

    def test_search_knowledge_base_tool(self):
        bind_rag(None)
        self.assertEqual(search_knowledge_base("E04")["status"], "error")
        bind_rag(_StubRAG(), min_score=0.45)  # type: ignore[arg-type]
        self.assertEqual(search_knowledge_base("   ")["status"], "error")
        self.assertEqual(search_knowledge_base("Error E04")["status"], "ok")
        self.assertEqual(search_knowledge_base("iPhone price")["status"], "no_match")

    def test_draft_support_ticket_human_in_the_loop(self):
        self.assertEqual(draft_support_ticket("   ")["status"], "error")
        ticket = draft_support_ticket("Inverter shuts down under AC load", error_code="e04", severity="high")
        self.assertEqual(ticket["status"], "draft")
        self.assertTrue(ticket["requires_human_approval"])
        self.assertEqual(ticket["error_code"], "E04")
        self.assertEqual(ticket["assigned_queue"], "Hardware-Safety")

    def test_analyze_structured_data_csv_and_json(self):
        csv_res = analyze_structured_data("id,name,score\n1,A,95\n2,B,\n", fmt="csv")
        self.assertEqual(csv_res["status"], "ok")
        self.assertEqual(csv_res["rows"], 2)
        self.assertEqual(csv_res["missing_cells"], 1)

        json_res = analyze_structured_data('[{"a": 1, "b": 2}, {"a": 3}]', fmt="json")
        self.assertEqual(json_res["status"], "ok")
        self.assertEqual(json_res["rows"], 2)
        self.assertEqual(json_res["columns"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
