AI Prescreening Prototype — Phase 1 & 2

Overview
- Phase 1: Resume + Job Description ingestion (PDF extraction + OCR fallback).
- Phase 2: Profile analysis using Groq (JSON-only response schema).

Requirements
- System (install separately):
  - poppler-utils (required by `pdf2image` to convert PDFs to images)
    - Windows: https://github.com/oschwartz10612/poppler-windows/releases
    - macOS: `brew install poppler`
    - Linux: `sudo apt-get install poppler-utils`
  - Tesseract OCR (required by `pytesseract`)
    - Windows: https://github.com/UB-Mannheim/tesseract/wiki
    - macOS: `brew install tesseract`
    - Linux: `sudo apt-get install tesseract-ocr`

- Python packages: listed in `requirements.txt` (install with pip)

Setup
1. Create a virtual environment (recommended):

   python -m venv .venv
   .venv\Scripts\activate   # Windows
   source .venv/bin/activate  # macOS / Linux

2. Install Python dependencies:

   pip install -r requirements.txt

3. Configure Groq API credentials:

   - Copy `.env.example` to `.env` and set your `GROQ_API_KEY`.

   Note: The app reads environment variables via `os.getenv()`. `load_dotenv()` is already
   called at the top of `app.py` so `.env` values will be loaded automatically.

   from dotenv import load_dotenv
   load_dotenv()

   Do NOT commit a real `.env` file with secrets.

Running the app

   streamlit run app.py

Using Phase 2 (Profile Analysis)
- Ensure `GROQ_API_KEY` is set in your environment (or in `.env` if you
  configured `python-dotenv` and loaded it).
- Paste a Job Description, upload a PDF resume, then click "Analyze Profile →".
- The app will call Groq and display a JSON-parsed analysis
  (skills matched, skills missing, claims to verify, overall summary).

Troubleshooting
- If resume extraction returns blank text, make sure `poppler` and
  `tesseract` are installed and available on PATH.
- If Groq fails to respond or parsing fails, the raw response will be shown
  in the Streamlit UI for debugging.
- If you don't have a Groq key yet, get one from the Groq developer portal.

Files of interest
- `app.py` — main Streamlit app (Phase 1 + Phase 2 hooks)
- `requirements.txt` — Python packages
- `.env.example` — example env variables (do not commit secrets)

Next steps
- Improve prompts and add safety/guardrails for Gemini responses.
- Implement Phase 2 scoring and structured matching logic.
