Probe — Adaptive AI Prescreening Bot
====================================

Live demo: [Add your Streamlit Cloud URL]

Probe is an AI prescreening bot that compares resumes against job descriptions, generates adaptive screening questions, conducts conversational candidate interviews, and supports candidate Q&A with RAG-powered role/company knowledge. It also produces a structured recruiter evaluation with fit scoring, evidence, and red flags.

## Key Features

- Adaptive question generation from JD/resume gap analysis
- OCR fallback for scanned resume PDFs
- RAG-powered company and role Q&A
- Structured fit scoring with evidence and red flags
- Job description vs resume gap analysis using Groq

## Tech Stack

- Streamlit
- Groq (Llama 3.3)
- ChromaDB + sentence-transformers
- pdfplumber + pytesseract for resume parsing

## Setup

```bash
git clone <repo-url>
cd "my projects/AI-powered-recruitment-lifecycle"
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS / Linux
pip install -r requirements.txt
```

Create a `.env` file with your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Run the app:

```bash
streamlit run app.py
```

## Project Structure

- `app.py` — main Streamlit application
- `data/` — knowledge base content used for RAG
- `utils/` — helper utilities such as text cleaning

## Known Limitations

- OCR accuracy can degrade on poor-quality scanned resumes
- RAG is currently limited to company FAQ and job description support
- Free-tier API usage may hit rate limits or response caps

## Credit

Built as part of the Product & AI Intern assignment for Embark Services Pvt. Ltd.
