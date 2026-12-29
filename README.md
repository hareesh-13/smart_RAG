# Smart RAG

Run in Windows PowerShell from this folder. The virtual environment is already installed.

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
# Set GEMINI_API_KEY in .env before starting Flask.
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000. To override the generation model, set GEMINI_MODEL in .env. It defaults to gemini-2.5-flash. Grounded online searches fall back to gemini-2.5-flash-lite after a quota or model-compatibility error; override this with GEMINI_SEARCH_FALLBACK_MODEL. Embeddings use gemini-embedding-001 with 768 dimensions. Access to both models is required.

Upload PDFs or still PNG, JPEG and WebP images one at a time. Uploading the same filename replaces its index after successful processing. Restarting clears all files. This is a single-user app with one shared index per process. Keep it on localhost. Extracted content and questions are sent to Gemini. Original PDF bytes and indexes stay in process memory until replacement, deletion or restart. Verification is a second model assessment of claims against the retrieved passages.

The parser works on selectable text, ruled tables with a first-row header, and caption blocks starting with Figure or Fig. For scans, enable PDF Vision or run OCR first. Images always use Vision, with a 24-megapixel limit. Image uploads are normalized to a single page up to 2,400 pixels across. The combined in-memory file budget is 256 MiB. The UI accepts up to 11 MB and 150 pages per PDF. The index holds up to 2,000 chunks or 2 million characters. Processing is serialized to limit memory. Very complex PDFs can still exceed available memory.

## Workspace options

- Enable Vision **before** dropping a file to analyze pages with embedded images or vector graphics. Gemini receives a rendering of each such page, including surrounding text. This can increase latency and API usage. Diagram descriptions appear under Figures.
- Choose one or more documents in the composer or leave All uploaded documents selected. Delete asks for confirmation. The app rebuilds the in-memory index and clears cached answers on every successful upload or deletion.
- Every initial query and Re-run stays within the selected files. Text, Tables and Figures prioritize results. All remaining passages are checked too, which may require many Gemini calls for large documents.
- If the answer is missing, **Search online** submits the original question to Gemini with Google Search. A Web answer and source links appear under the document miss. A failed or unsourced search can be retried. **Verify online** on an answered card independently compares the document answer with grounded search passages. Both actions require a click and can consume search quota.
- If the configured model rejects grounded search or reaches its quota, the app retries the web request once with the configured search fallback model (gemini-2.5-flash-lite by default). If that request also fails, **Open in Google Search** sends the original question to Google in a new tab only when activated. No document contents are attached. **Check Gemini quota** opens Google AI Studio. If Gemini specifies a retry delay, the retry button counts down without making an automatic request.
- Re-run uses the original question, options and files. Adding a new file does not add it to older turns. Deleting or replacing a file removes affected cards. History lives in the current tab until refresh.
- Enable explanations or highlight text and click Explain selection to submit that text as a new document question.
- Use **Look up term or sentence** for a manual web lookup, or select text in an answer and choose **Search web in detail**. Results include a meaning, definition, explanation, applications and source links. If Gemini is quota-limited, the lookup falls back to DuckDuckGo search snippets; if Gemini cannot structure those results, the sourced snippets are shown directly. Queries are sent to Gemini and, on fallback, DuckDuckGo. Exact queries and their optional answer context are cached in memory.
- The last 128 results are cached in memory. Document and confirmed web responses use separate keys including the exact question, scope, document version, filter, depth and explanation settings. Uploads and deletions invalidate both. Re-run older cards after changes before requesting online results.
- Literal dollar-delimited math can be copied directly from PDF text through placeholders. Typeset equations use text positions, font sizes and horizontal rules to assist transcription. The model can still misread them. Compare the original notation strips and linked page renders for exact appearance. Copy on a display block copies its TeX body. Scanned or outlined math without readable glyphs may be missed.
- Local browser assets include KaTeX 0.16.22 and selected Lucide 0.468.0 icons. Licenses are in `static/vendor`. The theme follows the operating system.

## API

- GET /health reports key configuration and file counts, types, original byte sizes and document IDs without contacting Gemini.
- POST /ingest accepts multipart field `file` and optional `vision=true`.
- DELETE /documents/<document_id> removes the in-memory document. GET /documents/<document_id>/pages/<number> renders a page as PNG. Append `?thumbnail=1` for a small preview.
- POST /query accepts JSON such as `{"question":"How many units sold?","block_type":"table"}`. The optional filter accepts all, text, table or figure. Optional JSON fields include `document_id` (defaults to `all`), or a nonempty array `document_ids` in its place, boolean `explain`, and `detail` (auto, short or detailed). To search after a miss, repeat the same request with `online_search_confirmed: true` and the returned `document_version`. The original answer stays in `answer` and the web answer and links appear in `web.answer` and `web.sources`. For verification of an existing answer, also send `verify_online: true`. Legacy `internet` and `verify_online` flags alone never trigger web access. Cards use `takeaway`, `formulas`, `key_points`, `pages` and web `sources`. The optional `online` object contains a status and reason. The response also includes the answer, citations, matching rows and captions, retry query, per-attempt grades and verification flag.
- POST /api/lookup-term accepts `{"query":"term or sentence","context":"optional parent answer"}` and returns a grounded lookup with `meaning`, `definition`, `explanation`, `applications` and clickable `sources`. Exact trimmed queries are cached with a hash of the optional context.

Run offline tests with `.\.venv\Scripts\python.exe -m unittest -v`. To recreate the environment, run `python -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install --upgrade pip` and `.\.venv\Scripts\pip.exe install -r requirements.txt`.

## Free deployment

The repository includes `render.yaml` for a free Render Web Service. Push the project to GitHub, then create the service from the repository in the Render dashboard. Set `GEMINI_API_KEY` in Render's environment settings; do not commit it. Render restarts clear uploaded documents because the app stores files and indexes in memory.
