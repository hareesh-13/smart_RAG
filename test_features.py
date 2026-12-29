import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import httpx
import pymupdf
from google.genai.errors import ClientError, ServerError
from PIL import Image

from app import app
from rag_engine import Engine, MISSING, Grades, ServiceError, Verification
from test_app import sample


class Features(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.engine.client = Mock()
        self.models = self.engine.client.models
        self.models.embed_content.side_effect = lambda **kw: NS(
            embeddings=[NS(values=[1.] * 768) for _ in kw["contents"]])
        context = patch("app.engine", self.engine)
        context.start()
        self.addCleanup(context.stop)
        self.web = app.test_client()

    def upload(self, name="demo.pdf", stream=None, **options):
        response = self.web.post("/ingest", data={"file": (stream or sample(), name), **options})
        self.assertEqual(response.status_code, 200, response.json)
        return response.get_json()["document_id"]

    def test_vision_scope_and_delete(self):
        with self.web.get("/") as home:
            self.assertIn(b'id="vision" type="checkbox">', home.data)
            self.assertIn(b'id="lookup-submit" type="submit" disabled', home.data)
        first = self.upload()
        self.models.generate_content.assert_not_called()
        self.models.generate_content.return_value = NS(text=json.dumps({"diagrams":[
            dict(title="flow", labels=["A","B"], arrows=["A to B"], steps=[], relationships=[])]}))
        second = self.upload("flow.pdf", vision="true")
        self.models.generate_content.assert_called_once()
        self.assertEqual(self.models.generate_content.call_args.kwargs["contents"][1].inline_data.mime_type,
                         "image/png")
        diagram = self.engine.corpus(second)[-1]
        self.assertEqual((diagram["source_type"], diagram["document_id"], diagram["page_number"]),
                         ("vision_diagram", second, 1))
        with patch.object(self.engine.index, "get_scores", side_effect=AssertionError):
            self.assertEqual({i["document_id"] for i in self.engine.search("a", "all", second)}, {second})
        self.engine.cache["old"] = {}
        url = f"/documents/{second}"
        self.assertEqual(self.web.get(url+"/pages/1").mimetype, "image/png")
        self.assertEqual(self.web.delete(url).status_code, 200)
        self.assertEqual(self.web.get(url+"/pages/1").status_code, 404)
        self.assertNotIn(second, self.engine.documents)
        self.assertFalse(self.engine.cache)
        self.assertEqual({i["document_id"] for i in self.engine.items}, {first})
        assert self.engine.index is not None
        self.assertEqual(self.engine.index.corpus_size, 7)
        self.assertEqual(self.web.post("/query", json=dict(question="q", document_id=second)).status_code, 404)
        self.web.delete(f"/documents/{first}")
        self.assertIsNone(self.engine.index)

    def test_sample_vector_workflow(self):
        raw = Path(__file__).with_name("sample_test.pdf").read_bytes()
        self.models.generate_content.return_value = NS(text=json.dumps({"diagrams":[
            dict(title="workflow", labels=[], arrows=[], steps=[], relationships=[])]}))
        key = self.upload(stream=io.BytesIO(raw), vision="true")
        self.models.generate_content.assert_called_once()
        self.assertEqual(self.engine.corpus(key)[-1]["page_number"], 2)

    def test_failed_replacement_keeps_original_and_cache(self):
        key = self.upload()
        self.engine.cache["old"] = {}
        self.models.embed_content.side_effect = RuntimeError("failed")
        with self.assertLogs("app", level="ERROR"):
            response = self.web.post("/ingest", data={"file": (sample(), "demo.pdf")})
        self.assertEqual(response.status_code, 502)
        self.assertIn(key, self.engine.documents)
        self.assertIn("old", self.engine.cache)

    def test_exact_cache(self):
        key = self.upload()
        with patch.object(self.engine, "_documents", return_value={"answer":" a\n\n  b "}) as run:
            def ask(**options):
                return self.web.post("/query", json={"question":"Q?", **options}).get_json()
            self.assertEqual(ask(), ask())
            self.assertEqual(run.call_count, 1)
            for change in [dict(question="Q? "), dict(question="q?"), dict(question="Q"),
                           dict(document_id=key), dict(internet=True), dict(explain=True),
                           dict(detail="short"), dict(block_type="text")]:
                self.assertEqual(ask(**change)["answer"], " a\n\n  b ")
            self.assertEqual(run.call_count, 9)
            self.upload()
            self.assertFalse(self.engine.cache)
            ask()
            self.assertEqual(run.call_count, 10)

    def test_deep_hit_prevents_web(self):
        self.upload()
        def respond(instruction, data, schema=None):
            if schema is Grades:
                return Grades(grades=["Relevant" if "449" in t else "Irrelevant" for t in data["passages"]])
            if schema is Verification:
                return Verification(verified=True)
            return "449" if isinstance(data, dict) else "final number"
        with patch.object(self.engine, "generate", side_effect=respond):
            result = self.engine.query("unknown", kind="table", online_search_confirmed=True)
        self.assertIn("449", result["answer"])
        self.assertIn(3, [g["attempt"] for g in result["chunk_grades"]])
        self.models.generate_content.assert_not_called()

    def test_grounded_web_only_after_miss(self):
        self.upload()
        def miss(instruction, data, schema=None):
            if schema is Grades:
                return Grades(grades=["Irrelevant"] * len(data["passages"]))
            return "another query"
        metadata = NS(grounding_chunks=[NS(web=NS(uri="https://example.org", title="Example"))])
        self.models.generate_content.return_value = NS(text="Grounded", candidates=[NS(grounding_metadata=metadata)])
        with patch.object(self.engine, "generate", side_effect=miss):
            question = "  Explain Easily?\n  "
            initial = self.engine.query(question, internet=True, explain=True)
            self.assertEqual(initial["answer"], "Not found in the uploaded documents.")
            self.assertNotIn("web", initial)
            self.models.generate_content.assert_not_called()
            result = self.engine.query(question, internet=True, explain=True, online_search_confirmed=True)
            self.assertEqual(result["answer"], MISSING)
            self.assertEqual(result["web"]["source"], "web")
            self.assertEqual(result["web"]["sources"][0]["url"], "https://example.org")
            self.assertEqual(self.models.generate_content.call_args.kwargs["contents"], question)
            config = self.models.generate_content.call_args.kwargs["config"]
            self.assertIsNotNone(config.tools[0].google_search)
            self.assertIn("step-by-step", config.system_instruction)
            self.assertIn("Define", config.system_instruction)
            self.assertEqual(len({g["citation"] for g in result["chunk_grades"]}), 7)
            self.assertEqual(result, self.engine.query(question, internet=True, explain=True, online_search_confirmed=True))
            self.assertEqual(initial, self.engine.query(question, internet=True, explain=True))
            self.assertNotIn("web", initial)
            self.assertEqual(len(self.engine.cache), 2)
            self.models.generate_content.assert_called_once()

    def test_online_search_falls_back_to_flash_lite_after_quota(self):
        metadata = NS(grounding_chunks=[NS(web=NS(uri="https://example.org", title="Example"))])
        grounded = NS(text="Grounded", candidates=[NS(grounding_metadata=metadata)])
        self.models.generate_content.side_effect = [ClientError(429, {"error":{"message":"private"}}), grounded]

        response = self.engine._search_web("question", "")

        self.assertIs(response, grounded)
        calls = self.models.generate_content.call_args_list
        self.assertEqual([call.kwargs["model"] for call in calls],
                         [self.engine.model, "gemini-2.5-flash-lite"])
        self.assertIsNotNone(calls[1].kwargs["config"].tools[0].google_search)

    def test_online_search_falls_back_when_primary_has_no_sources(self):
        metadata = NS(grounding_chunks=[NS(web=NS(uri="https://example.org", title="Example"))])
        grounded = NS(text="Grounded", candidates=[NS(grounding_metadata=metadata)])
        self.models.generate_content.side_effect = [NS(text="Unsupported", candidates=[]), grounded]

        response = self.engine._search_web("question", "")

        self.assertIs(response, grounded)
        self.assertEqual([call.kwargs["model"] for call in self.models.generate_content.call_args_list],
                         [self.engine.model, "gemini-2.5-flash-lite"])

    def test_lookup_uses_exact_query_and_context_cache_key(self):
        metadata = NS(grounding_chunks=[NS(web=NS(uri="https://example.org", title="Example"))],
                      grounding_supports=[NS(segment=NS(text="A grounded definition."),
                                             grounding_chunk_indices=[0])])
        search = NS(text="Grounded source summary", candidates=[NS(grounding_metadata=metadata)])
        structured = NS(text=json.dumps(dict(meaning="A short meaning.", definition="A precise definition.",
            explanation="A fuller explanation.", applications=["A real use."])))
        self.models.generate_content.side_effect = [search, structured] * 3

        first = self.engine.lookup("  Wifi password?  ", "Hostel answer snippet")
        self.assertEqual(first["query"], "Wifi password?")
        self.assertEqual(first["meaning"], "A short meaning.")
        self.assertEqual(first["sources"][0]["url"], "https://example.org")
        self.assertEqual(self.engine.lookup("Wifi password?", "Hostel answer snippet"), first)
        self.engine.lookup("wifi password?", "Hostel answer snippet")
        self.engine.lookup("Wifi password?", "Different answer snippet")

        calls = self.models.generate_content.call_args_list
        self.assertEqual(len(calls), 6)
        search_inputs = [json.loads(calls[index].kwargs["contents"]) for index in (0, 2, 4)]
        self.assertEqual([item["exact_query"] for item in search_inputs],
                 ["Wifi password?", "wifi password?", "Wifi password?"])
        self.assertEqual([item["parent_answer_context"] for item in search_inputs],
                 ["Hostel answer snippet", "Hostel answer snippet", "Different answer snippet"])

    def test_lookup_endpoint_validation_and_no_document_requirement(self):
        result = dict(query="term", meaning="Meaning", definition="Definition",
                      explanation="Explanation", applications=["Example"], sources=[])
        with patch.object(self.engine, "lookup", return_value=result) as lookup:
            response = self.web.post("/api/lookup-term", json={"query":" term ", "context":"answer"})
        self.assertEqual(response.status_code, 200)
        lookup.assert_called_once_with("term", "answer")
        self.assertEqual(self.web.post("/api/lookup-term", json={"query":"  "}).status_code, 400)
        self.assertEqual(self.web.post("/api/lookup-term", json={"query":"term", "context":3}).status_code, 400)

    def test_lookup_without_grounded_results_is_not_cached(self):
        self.models.generate_content.return_value = NS(text="No support", candidates=[])
        with patch("rag_engine.DDGS") as search:
            search.return_value.text.return_value = []
            for _ in range(2):
                with self.assertRaises(ServiceError):
                    self.engine.lookup("some term")
        self.assertEqual(search.return_value.text.call_count, 2)
        self.assertEqual(self.models.generate_content.call_count, 4)

    def test_lookup_uses_duckduckgo_when_gemini_quota_is_exhausted(self):
        results = [dict(title="User experience", href="https://example.org/ux",
                        body="User experience is how someone interacts with a product or service.")]
        quota = ClientError(429, {"error":{"message":"private"}})
        with patch.object(self.engine, "_search_web", side_effect=quota), \
                patch("rag_engine.DDGS") as search, \
                patch.object(self.engine, "generate", side_effect=quota):
            search.return_value.text.return_value = results
            result = self.engine.lookup("user experience")

        search.assert_called_once_with(timeout=10)
        search.return_value.text.assert_called_once_with("user experience", max_results=5)
        self.assertIn("User experience is how someone interacts", result["meaning"])
        self.assertIn("User experience is how someone interacts", result["explanation"])
        self.assertEqual(result["sources"], [dict(url="https://example.org/ux", title="User experience")])

    def test_formula(self):
        formula = r"$$\lim_{x\to 0}\frac{x_i^2}{x}$$"
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((40, 40), formula)
            page.insert_text((40, 80), "y = x")
            page.insert_text((65, 75), "2", fontsize=7)
            page.draw_line((60, 85), (90, 85))
            raw = pdf.tobytes()
            expected = page.get_pixmap(matrix=pymupdf.Matrix(2400/842, 2400/842)).tobytes()
        key = self.upload(stream=io.BytesIO(raw))
        self.models.generate_content.side_effect = [NS(text='{"grades":["Relevant"]}'),
                                                  NS(text="@@MATH0@@"), NS(text='{"verified":true}')]
        self.assertEqual(self.engine.query("formula")["answer"].splitlines()[0], formula)
        layout = json.loads(self.models.generate_content.call_args.kwargs["contents"])["layout"]
        self.assertTrue(next(iter(layout.values()))["horizontal_rules"])
        top, bottom = self.engine.query("formula")["pages"][0]["regions"][0]
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            clip = pymupdf.Rect(0, top, 595, bottom)
            strip = pdf[0].get_pixmap(matrix=pymupdf.Matrix(2400/842, 2400/842), clip=clip).tobytes()
        self.assertEqual(strip, self.web.get(f"/documents/{key}/pages/1?top={top}&bottom={bottom}").data)
        self.assertEqual(expected, self.web.get(f"/documents/{key}/pages/1").data)

    def test_images_and_thumbnails(self):
        self.models.generate_content.return_value = NS(text=json.dumps({"diagrams":[
            dict(title="notes", labels=["sales"], arrows=[], steps=[], relationships=[],
                 values=["20"], transcription="Sales reached 20.")]}))
        for ext, fmt in [("jpg", "JPEG"), ("png", "PNG"), ("webp", "WEBP")]:
            stream = io.BytesIO()
            Image.new("RGB", (900, 450), "white").save(stream, fmt)
            size = stream.tell()
            stream.seek(0)
            key = self.upload("notes." + ext, stream)
            info = self.web.get("/health").get_json()["documents"][-1]
            self.assertEqual((info["type"], info["size"]), (ext.upper(), size))
            self.assertIn("Sales reached 20", self.engine.corpus(key)[0]["text"])
            self.assertEqual(self.engine.search("sales", "text", key)[0]["source_type"], "vision_text")
            response = self.web.get(f"/documents/{key}/pages/1?thumbnail=1")
            self.assertEqual(Image.open(io.BytesIO(response.data)).size, (320, 160))
        self.assertEqual(self.models.generate_content.call_count, 3)
        bad = self.web.post("/ingest", data={"file":(sample(), "invalid.jpg")})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.models.generate_content.call_count, 3)

    def test_multiple_scope_and_stale_selection(self):
        a, b, c = [self.upload(name + ".pdf") for name in "abc"]
        with patch.object(self.engine.index, "get_scores", side_effect=AssertionError):
            hits = self.engine.search("sales", "table", (a, c))
        self.assertEqual({i["document_id"] for i in hits}, {a, c})
        with patch.object(self.engine, "_documents", return_value={"answer":"ok"}) as run:
            data = dict(question="sales", document_ids=[a,c])
            self.assertEqual(self.web.post("/query", json=data).status_code, 200)
            self.assertEqual(run.call_args.args[2], (a,c))
            self.web.delete("/documents/" + a)
            self.assertEqual(self.web.post("/query", json=data).status_code, 404)
            self.assertEqual(self.web.post("/query", json=dict(question="q", document_ids=[])).status_code, 400)
            self.assertIn(b, self.engine.documents)

    def test_online_conflict_and_replay(self):
        self.upload()
        citation = "[demo.pdf, p. 1, Fig. 1]"
        draft = dict(takeaway="Sales grew. " + citation, formulas=["x_i^2"],
                     key_points=["One", "Two", "Three", "Four"])
        doc = [NS(text='{"grades":["Relevant","Irrelevant"]}'),
               NS(text=json.dumps({"grades":["Irrelevant"] * 5})), NS(text=json.dumps(draft)),
               NS(text='{"verified":true}')]
        meta = NS(grounding_chunks=[NS(web=NS(uri="https://example.org", title="Report"))],
                  grounding_supports=[NS(segment=NS(text="Sales fell."), grounding_chunk_indices=[0])])
        online = NS(text="Sales fell.", candidates=[NS(grounding_metadata=meta)])
        verdict = NS(text='{"status":"disagrees","reason":"Sales fell.","source_ids":[0]}')
        self.models.generate_content.side_effect = doc + [online, verdict]
        data = dict(question="sales", block_type="figure")
        plain = self.web.post("/query", json=data).get_json()
        self.assertNotIn("online", plain)
        self.assertEqual(plain["key_points"], ["One", "Two", "Three"])
        self.assertEqual(plain["formulas"], ["x_i^2"])
        self.assertTrue(plain["pages"][0]["visual"])
        self.assertEqual(self.web.post("/query", json=dict(data, verify_online=True)).get_json(), plain)
        data = dict(data, verify_online=True, online_search_confirmed=True)
        checked = self.web.post("/query", json=data).get_json()
        self.assertEqual(checked["takeaway"], "Sales grew.")
        self.assertEqual(checked["online"]["status"], "disagrees")
        self.assertEqual(checked["sources"][0]["url"], "https://example.org")
        self.assertEqual(self.web.post("/query", json=data).get_json(), checked)
        self.assertEqual(self.models.generate_content.call_count, 6)

    def test_no_web_support_is_inconclusive(self):
        with patch.object(self.engine, "_documents", return_value={"answer":"Original"}):
            self.models.generate_content.return_value = NS(candidates=[])
            result = self.engine.query("Q", verify_online=True, online_search_confirmed=True)
            self.assertEqual(result["online"]["status"], "inconclusive")
            self.assertEqual(result["takeaway"], "Original")
            self.assertNotIn("sources", result)

    def test_provider_status_and_no_false_miss(self):
        self.upload()
        for code, error in [(503, ServerError), (429, ClientError)]:
            with self.subTest(code=code):
                self.models.generate_content.side_effect = error(code, {"error":{"message":"private"}})
                with self.assertLogs("app", level="WARNING"):
                    response = self.web.post("/query", json=dict(question="sales", internet=True))
                self.assertEqual(response.status_code, code)
                self.assertNotIn("private", response.get_json()["error"])
                self.assertFalse(self.engine.cache)
                self.assertFalse(self.models.generate_content.call_args.kwargs["config"].tools)

    def test_failed_web_step_resumes_without_regrading(self):
        self.upload()
        base = dict(answer=MISSING, citations=[])
        metadata = NS(grounding_chunks=[NS(web=NS(uri="https://example.org", title="Report"))])
        success = NS(text="Found", candidates=[NS(grounding_metadata=metadata)])
        self.models.generate_content.side_effect = [
            ClientError(429, {"error":{"message":"private"}}),
            ClientError(429, {"error":{"message":"private"}}), success]
        data = dict(question="sales", internet=True)
        with patch.object(self.engine, "_documents", return_value=base) as scan, \
                patch("rag_engine.DDGS") as search:
            search.return_value.text.return_value = []
            first = self.web.post("/query", json=data).get_json()
            self.assertEqual(first["answer"], MISSING)
            self.models.generate_content.assert_not_called()
            click = dict(data, online_search_confirmed=True)
            with self.assertLogs("app", level="WARNING"):
                error = self.web.post("/query", json=click)
            self.assertEqual(error.status_code, 503)
            self.assertIn("No sourced web results", error.get_json()["error"])
            self.assertNotIn("Retry-After", error.headers)
            self.assertEqual(len(self.engine.cache), 1)
            second = self.web.post("/query", json=click).get_json()
            self.assertEqual(second["web"]["answer"], "Found")
            self.assertEqual(second["answer"], MISSING)
            self.assertEqual(second, self.web.post("/query", json=click).get_json())
            self.assertEqual(first, self.web.post("/query", json=data).get_json())
            scan.assert_called_once()
            self.assertEqual(self.models.generate_content.call_count, 3)

    def test_document_miss_web_search_falls_back_to_duckduckgo(self):
        self.upload()
        base = dict(answer=MISSING, citations=[])
        results = [dict(title="Sales report", href="https://example.org/report",
                        body="The report says sales increased by 20 percent.")]
        self.models.generate_content.side_effect = [
            ClientError(429, {"error":{"message":"private"}}),
            ClientError(429, {"error":{"message":"private"}})]
        with patch.object(self.engine, "_documents", return_value=base), \
                patch("rag_engine.DDGS") as search:
            search.return_value.text.return_value = results
            response = self.web.post("/query", json=dict(question="sales increase",
                                        online_search_confirmed=True)).get_json()

        self.assertEqual(response["answer"], MISSING)
        self.assertIn("sales increased by 20 percent", response["web"]["answer"])
        self.assertEqual(response["web"]["sources"],
                         [dict(url="https://example.org/report", title="Sales report")])
        search.return_value.text.assert_called_once_with("sales increase", max_results=5)

    def test_quota_retry_delay(self):
        self.upload()
        details = {"@type":"type.googleapis.com/google.rpc.RetryInfo", "retryDelay":"1.2s"}
        with patch.object(self.engine, "_documents", return_value=dict(answer=MISSING)):
            for header, expected in [({}, "2"), ({"Retry-After": "15"}, "15")]:
                exc = ClientError(429, {"error":{"details":[details], "message":"private"}},
                                  httpx.Response(429, headers=header))
                self.models.generate_content.side_effect = exc
                with self.assertLogs("app", level="WARNING"):
                    response = self.web.post("/query", json=dict(question="Q", online_search_confirmed=True))
                self.assertEqual(response.status_code, 429)
                self.assertEqual(response.headers["Retry-After"], expected)
                self.assertNotIn("private", response.get_json()["error"])

    def test_verification_outage_preserves_document(self):
        self.upload()
        self.models.generate_content.side_effect = ServerError(503, {"error":{"message":"private"}})
        with patch.object(self.engine, "_documents", return_value=dict(answer="Original", verified=True)) as scan:
            data = dict(question="sales")
            original = self.web.post("/query", json=data).get_json()
            with self.assertLogs("app", level="WARNING"):
                error = self.web.post("/query", json=dict(data, verify_online=True, online_search_confirmed=True))
            self.assertEqual(error.status_code, 503)
            self.assertIn("overloaded", error.get_json()["error"])
            self.assertEqual(original, self.web.post("/query", json=data).get_json())
            scan.assert_called_once()
        self.upload("new.pdf")
        self.assertFalse(self.engine.cache)

    def test_stale_or_invalid_confirmation_cannot_search(self):
        self.upload()
        data = dict(question="Q", online_search_confirmed="true")
        self.assertEqual(self.web.post("/query", json=data).status_code, 400)
        old = self.engine.version
        self.upload("new.pdf")
        click = dict(question="Q", document_version=old, online_search_confirmed=True)
        self.assertEqual(self.web.post("/query", json=click).status_code, 409)
        self.models.generate_content.assert_not_called()

    def test_unsourced_answer_is_retryable(self):
        self.upload()
        self.models.generate_content.return_value = NS(text="Unsupported", candidates=[])
        with patch.object(self.engine, "_documents", return_value=dict(answer=MISSING)) as scan:
            for _ in range(2):
                response = self.web.post("/query", json=dict(question="Q", online_search_confirmed=True))
                self.assertEqual(response.status_code, 503)
                self.assertIn("sourced", response.get_json()["error"])
            scan.assert_called_once()
            self.assertEqual(self.models.generate_content.call_count, 4)
            self.assertIn("one or two sentences", self.models.generate_content.call_args.kwargs["config"].system_instruction)

    def test_sdk_retries_overload_once_but_never_quota(self):
        # Exercise real SDK retry logic using synthetic HTTP responses only.
        def fake_send(request, **kwargs):
            code = next(codes)
            body = ({"candidates":[{"content":{"parts":[{"text":"ok"}]}}]} if code == 200
                    else {"error":{"code":code, "message":"test"}})
            return httpx.Response(code, request=request, json=body)

        with patch.dict("os.environ", {"GEMINI_API_KEY":"fake"}), patch("time.sleep"):
            engine = Engine()
            with patch.object(httpx.Client, "send", side_effect=fake_send) as send:
                codes = iter([503, 200, 429, 503, 503])
                self.assertEqual(engine.generate("test", "test"), "ok")
                self.assertEqual(send.call_count, 2)
                with self.assertRaises(ClientError):
                    engine.generate("test", "test")
                self.assertEqual(send.call_count, 3)
                with self.assertRaises(ServerError):
                    engine.generate("test", "test")
                self.assertEqual(send.call_count, 5)
            if engine.client:
                engine.client.close()
