# Regulation Compliance Analyzer

Look at a [quick demo](https://drive.google.com/file/d/1SN4ysyI3xi0lOZ-7yenEiS5PG7l1Vlrj/view?usp=sharing)!

This project processes one SOP (`.docx`) and multiple scanned regulation PDFs using contextual RAG retrieval and LLM-based compliance judgement.
Primary UI is a **Next.js app** that calls a **FastAPI backend**.

## What it does

1. Uses **Google Document AI** to OCR each regulation PDF and stores OCR text.
2. Parses the SOP into top-level sections and creates chunked SOP statements:
   - paragraph chunks
   - list chunks grouped into 2-3 bullet items
3. Uses an LLM to contextualize each SOP chunk in the broader SOP document.
4. Builds regulation chunks and runs two retrieval methods per SOP chunk:
   - embedding similarity (RAG)
   - BM25 lexical ranking
5. Sends both retrieval sets to an LLM to assess whether the SOP chunk may violate regulations.
6. Displays findings in the Next.js app with job progress, logs, and evidence.

## Project layout

- `backend/main.py`: FastAPI server for OCR/query jobs + report APIs.
- `web/`: Next.js frontend.
- `run_pipeline.py`: CLI entrypoint to run the full analysis.
- `streamlit_app.py`: legacy local UI (optional).
- `src/regulation_task/`: modular pipeline code.
- `artifacts/`: generated JSON outputs.
- `data/SoP/original.docx`: input SOP.
- `data/Regulations/*.pdf`: input regulations.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set required environment variables in `.env`:

- `OPENAI_API_KEY`
- `OPENAI_MODEL` (optional, default `gpt-4.1`)
- `OPENAI_EMBEDDING_MODEL` (optional, default `text-embedding-3-small`)
- `GOOGLE_APPLICATION_CREDENTIALS`
- `GOOGLE_DOCUMENTAI_PROCESSOR_NAME`
  - or: `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_DOCUMENTAI_PROCESSOR_ID`
- `GOOGLE_DOCUMENTAI_API_ENDPOINT` (optional, defaults to `<location>-documentai.googleapis.com`)
- `GOOGLE_DOCUMENTAI_MAX_PAGES_PER_REQUEST` (optional, default `30`)
- `GOOGLE_DOCUMENTAI_IMAGELESS_MODE` (optional, default `true`)

## Run pipeline

```bash
python3 run_pipeline.py
```

Optional flags:

```bash
python3 run_pipeline.py \
  --sop-docx data/SoP/original.docx \
  --regulations-dir data/Regulations \
  --artifacts-dir artifacts
```

Generated files:

- `artifacts/ocr_documents.json`
- `artifacts/sop_sections.json`
- `artifacts/sop_chunks.json`
- `artifacts/regulation_chunks.json`
- `artifacts/regulation_embeddings.json`
- `artifacts/query_results.json`
- `artifacts/analysis_report.json`

## Run web app

```bash
uvicorn backend.main:app --reload --port 8000
```

In a second terminal:

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:3000`.
Set `NEXT_PUBLIC_API_BASE` if backend is not on `http://localhost:8000`.

The app has:
1. **Run OCR Extraction** button (Document AI OCR only).
2. **Run Embedding Queries** button (reuses stored OCR artifact; no OCR rerun).
3. Live user updates and progress bars for both jobs.
4. Report table with:
   - SoP statement
   - Whether it breaks regulation
   - Why it breaks (LLM rationale)
   - Evidence (source chunk id, document, page, score, retrieval method)

## Notes

- SOP parsing targets the first 6 top-level sections and chunks list-like content into 2-3 bullet groups.
- Regulation PDFs are automatically split into chunks for Document AI online page limits.
- OCR requests use imageless mode by default and auto-retry with smaller chunks on page-limit errors.
- `query_results.json` includes embedding matches, BM25 matches, contextual notes, and final LLM judgement per SOP chunk.
- API endpoints:
  - `POST /api/jobs/ocr/start`
  - `POST /api/jobs/query/start`
  - `GET /api/jobs/{job_id}`
  - `GET /api/report`
