import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pymupdf

from app import app
from rag_engine import Engine, MISSING


def sample():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "The annual report")
        page.insert_text((40, 90), "Fig. 1: Growth")
        for x in (40, 140, 240):
            page.draw_line((x, 150), (x, 240))
        for y in (150, 180, 210, 240):
            page.draw_line((40, y), (240, y))
        for i, row in enumerate([("Year", "Sales"), ("2023", "10"), ("2024", "20")]):
            for j, cell in enumerate(row):
                page.insert_text((50 + j*100, 170 + i*30), cell)
        page = doc.new_page()
        page.insert_text((40, 50), "Figure 2. Summary")
        for n in range(45):
            page.insert_text((40, 100+14*n), " ".join(str(n*10+j) for j in range(10)))
        return io.BytesIO(doc.tobytes())


class TestApp(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.engine.client = Mock()
        self.models = self.engine.client.models
        self.models.embed_content.side_effect = lambda **kw: SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0]*768) for _ in kw["contents"]])
        context = patch("app.engine", self.engine)
        context.start()
        self.addCleanup(context.stop)
        self.web = app.test_client()
        response = self.web.post("/ingest", data={"file": (sample(), "report.pdf")})
        self.assertEqual(response.status_code, 200, response.json)

    def test_layout(self):
        self.assertEqual(self.web.get("/").status_code, 200)
        health = self.web.get("/health").json
        assert health is not None
        self.assertEqual(health["files"]["report.pdf"], 7)
        rows, captions, prose = [[i["text"] for i in self.engine.items if i["block_type"] == k]
                                 for k in ("table", "figure", "text")]
        self.assertTrue(all(r.startswith("| Year | Sales |") for r in rows))
        self.assertEqual(len(rows), 2)
        self.assertEqual(captions, ["Fig. 1: Growth", "Figure 2. Summary"])
        self.assertEqual(prose[0], "The annual report")
        self.assertEqual(len(prose[1].split()), 400)
        self.assertEqual(prose[1].split()[-60:], prose[2].split()[:60])
        self.assertEqual(len(self.engine.search("sales", "all")), 5)

    def ask(self, kind, *responses):
        self.models.generate_content.side_effect = [SimpleNamespace(text=r) for r in responses]
        response = self.web.post("/query", json={"question": "Sales?", "block_type": kind})
        self.assertEqual(response.status_code, 200, response.json)
        assert response.json is not None
        return response.json

    # Five other chunks are checked after the prioritized content type.
    remaining = '{"grades":["Irrelevant","Irrelevant","Irrelevant","Irrelevant","Irrelevant"]}'

    def test_rewrite(self):
        result = self.ask("table", '{"grades":["Irrelevant","Irrelevant"]}', "Total sales",
                          '{"grades":["Relevant","Relevant"]}',
                          self.remaining, "10 [report.pdf, p. 1, Table 1 row 1]", '{"verified":true}')
        self.assertTrue(result["verified"])
        self.assertEqual(len(result["chunk_grades"]), 9)
        self.assertEqual(len(result["matched_table_markdown"]), 2)
        self.assertEqual(result["rewritten_query"], "Total sales")

    def test_missing(self):
        bad = '{"grades":["Irrelevant","Irrelevant"]}'
        result = self.ask("figure", bad, "Revenue", bad, self.remaining)
        self.assertEqual(result["answer"], MISSING)
        self.assertFalse(result["verified"])
        self.assertEqual(self.models.generate_content.call_count, 4)

    def test_incomplete_grades_are_retried(self):
        mismatch = '{"grades":["Irrelevant"]}'
        irrelevant = '{"grades":["Irrelevant","Irrelevant","Irrelevant","Irrelevant","Irrelevant"]}'
        result = self.ask("all", mismatch, irrelevant, "Revenue", irrelevant,
                          '{"grades":["Irrelevant","Irrelevant"]}')
        self.assertEqual(result["answer"], MISSING)
        self.assertFalse(result["verified"])

    def test_unverified_caption(self):
        result = self.ask("figure", '{"grades":["Relevant","Relevant"]}',
                          self.remaining, "Growth doubled [report.pdf, p. 1, Fig. 1]", '{"verified":false}')
        self.assertFalse(result["verified"])
        self.assertEqual(len(result["matched_figures"]), 2)
        self.assertIsNone(result["rewritten_query"])

    def test_batching(self):
        self.models.reset_mock()
        vectors = self.engine.embed(["test"]*65, "RETRIEVAL_DOCUMENT")
        self.assertEqual(self.models.embed_content.call_count, 3)
        self.assertEqual(len(vectors), 65)
        self.assertEqual(vectors[0].shape, (768,))

    def test_provider_error_is_logged_without_exposing_details(self):
        with patch.object(self.engine, "ingest", side_effect=RuntimeError("provider detail")):
            with self.assertLogs("app", level="ERROR") as captured:
                response = self.web.post("/ingest", data={"file": (sample(), "other.pdf")})
        self.assertEqual(response.status_code, 502)
        assert response.json is not None
        self.assertNotIn("provider detail", response.json["error"])
        self.assertIn("provider detail", "\n".join(captured.output))

    def test_validation(self):
        self.assertEqual(self.web.post("/query", json={"question":"test", "block_type":"bad"}).status_code, 400)
        self.assertEqual(self.web.post("/ingest", data={"file":(io.BytesIO(b"bad"),"bad.pdf")}).status_code, 400)
        for url in ("/", "/static/style.css", "/static/app.js", "/health"):
            with self.web.get(url) as response:
                self.assertEqual(response.status_code, 200)
