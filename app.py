import os
from io import BytesIO

import pymupdf
from threading import Lock

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from google.genai.errors import APIError
from httpx import HTTPError

from media_input import FORMATS, image_pdf
from parser import parse_pdf
from rag_engine import CapacityError, Engine, ServiceError, provider_error, retry_delay

load_dotenv()
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
engine = Engine()
lock = Lock()


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/health")
def health():
    with lock:
        documents = [dict(document_id=key, file=d["items"][0]["file"], chunks=len(d["items"]),
                          size=d["size"], type=d["type"])
                     for key, d in engine.documents.items()]
    files = {d["file"]: d["chunks"] for d in documents}
    return jsonify(status="ok", files=files, documents=documents,
                   configured=os.getenv("GEMINI_API_KEY") not in (None, "", "your_key_here"))


@app.post("/ingest")
def ingest():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        return jsonify(error="Choose a PDF or image."), 400
    name = upload.filename.replace("\\", "/").split("/")[-1]
    extension = name.rpartition(".")[2].lower()
    if extension not in (*FORMATS, "pdf"):
        return jsonify(error="Choose a PDF, PNG, JPEG or WebP file."), 400
    if len(name) > 200 or any(c in name for c in "[]\r\n"):
        return jsonify(error="Use a shorter filename without square brackets or line breaks."), 400
    with lock:
        try:
            raw = upload.read()
            size = len(raw)
            vision = extension != "pdf" or request.form.get("vision") == "true"
            if extension == "pdf":
                chunks = parse_pdf(BytesIO(raw), name, allow_empty=vision)
            else:
                raw = image_pdf(raw, extension)
                chunks = []
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if vision:
            chunks.extend(engine.diagrams(raw, name))
        if not chunks:
            return jsonify(error="No text or diagrams found."), 400
        key = engine.ingest(chunks, raw, size)
    return jsonify(file=name, chunks=len(chunks), document_id=key)


@app.delete("/documents/<key>")
def delete_document(key):
    with lock:
        if key not in engine.documents:
            return jsonify(error="Document no longer available."), 404
        engine.delete(key)
    return jsonify(deleted=key)


@app.get("/documents/<key>/pages/<int:number>")
def original(key, number):
    with lock:
        document = engine.documents.get(key)
        if document:
            with pymupdf.open(stream=document["raw"], filetype="pdf") as pdf:
                if 1 <= number <= len(pdf):
                    page = pdf[number-1]
                    limit = 320 if request.args.get("thumbnail") == "1" else 2400
                    scale = min(3, limit / max(page.rect.width, page.rect.height))
                    clip = page.rect
                    if "top" in request.args:
                        top = request.args.get("top", type=int)
                        bottom = request.args.get("bottom", type=int)
                        if top is None or bottom is None or not -100 <= top < bottom <= 100000:
                            return jsonify(error="Invalid page region."), 400
                        band = pymupdf.Rect(0, top, page.cropbox.width, bottom)
                        clip = clip & (band * page.rotation_matrix)
                        if clip.is_empty:
                            return jsonify(error="Empty page region."), 400
                    png = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip).tobytes()
                    return Response(png, mimetype="image/png", headers={"Cache-Control": "no-store"})
    return jsonify(error="Page unavailable."), 404


@app.post("/query")
def query():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object."), 400
    question = data.get("question")
    kind = data.get("block_type", "all")
    if not isinstance(question, str) or not question.strip() or len(question) > 2000:
        return jsonify(error="Enter a question of up to 2,000 characters."), 400
    if kind not in ("all", "text", "table", "figure"):
        return jsonify(error="Unknown content filter."), 400
    scope = data.get("document_id", "all")
    if "document_ids" in data:
        ids = data["document_ids"]
        if ("document_id" in data or not isinstance(ids, list) or not ids
                or not all(isinstance(k, str) and len(k) == 32 for k in ids)):
            return jsonify(error="Select one or more documents."), 400
        scope = tuple(dict.fromkeys(ids))
    detail = data.get("detail", "auto")
    if (not isinstance(scope, (str, tuple)) or detail not in ("auto", "short", "detailed")
            or any(type(data.get(k, False)) is not bool for k in (
                "internet", "explain", "verify_online", "online_search_confirmed"))):
        return jsonify(error="Invalid query options."), 400
    with lock:
        if ("document_version" in data and data["document_version"] != engine.version):
            return jsonify(error="Documents changed. Re-run the question before searching online."), 409
        keys = scope if isinstance(scope, tuple) else (scope,)
        if scope != "all" and any(k not in engine.documents for k in keys):
            return jsonify(error="Document no longer available."), 404
        if not engine.items:
            return jsonify(error="Upload a PDF or image first."), 400
        return jsonify(engine.query(question, kind, scope, data.get("internet", False),
                                    data.get("explain", False), detail, data.get("verify_online", False),
                                    data.get("online_search_confirmed", False)))


@app.post("/api/lookup-term")
def lookup_term():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object."), 400
    query = data.get("query")
    context = data.get("context", "")
    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        return jsonify(error="Enter a keyword or sentence of up to 2,000 characters."), 400
    if not isinstance(context, str) or len(context) > 4000:
        return jsonify(error="Lookup context must be text of up to 4,000 characters."), 400
    with lock:
        return jsonify(engine.lookup(query.strip(), context))


@app.errorhandler(Exception)
def handle_error(exc):
    if isinstance(exc, HTTPException):
        return jsonify(error=exc.description), exc.code or 500
    if isinstance(exc, (APIError, HTTPError, TimeoutError)):
        failure = provider_error(exc)
        app.logger.warning("Gemini request failed (%s, HTTP %s)", type(exc).__name__, failure.status)
        response = jsonify(error=str(failure))
        if isinstance(exc, APIError) and failure.status == 429:
            delay = retry_delay(exc)
            if delay:
                response.headers["Retry-After"] = str(delay)
        return response, failure.status
    if isinstance(exc, ServiceError):
        return jsonify(error=str(exc)), 503
    if isinstance(exc, CapacityError):
        return jsonify(error=str(exc)), 400
    app.logger.exception("Request failed (%s)", type(exc).__name__)
    return jsonify(error="Processing failed. Check your Gemini key, model and quota."), 502


if __name__ == "__main__":
    app.run()

