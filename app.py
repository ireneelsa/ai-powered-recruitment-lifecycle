"""
AI Prescreening Prototype — Phase 1: Resume + JD Ingestion

System dependencies (install separately, not via pip):
  - poppler-utils: required by pdf2image for PDF → image conversion.
    Windows: https://github.com/oschwartz10612/poppler-windows/releases
    macOS:   brew install poppler
    Linux:   sudo apt-get install poppler-utils
  - Tesseract OCR: required by pytesseract.
    Windows: https://github.com/UB-Mannheim/tesseract/wiki
    macOS:   brew install tesseract
    Linux:   sudo apt-get install tesseract-ocr
"""

from io import BytesIO
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import pdfplumber
import pytesseract
import streamlit as st
from pdf2image import convert_from_bytes

from utils.text_cleaning import clean_text

load_dotenv()
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Try importing chromadb once to detect RAG availability early and avoid
# crashing the app when chromadb/opentelemetry/protobuf raise errors.
RAG_AVAILABLE = True
try:
    import chromadb  # type: ignore
except Exception as _e:
    RAG_AVAILABLE = False
    print(f"ChromaDB unavailable at startup: {_e}")

MIN_READABLE_TEXT_LENGTH = 50


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from a PDF using pdfplumber (works best on text-based PDFs)."""
    page_texts: list[str] = []
    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                page_texts.append(text.strip())
    return "\n\n".join(page_texts)


def is_near_empty(text: str, threshold: int = MIN_READABLE_TEXT_LENGTH) -> bool:
    """Return True when extracted text is too short to be usable."""
    return len(text.strip()) < threshold


def ocr_fallback(pdf_bytes: bytes) -> str:
    """
    Fallback for scanned/image PDFs: convert each page to an image, then OCR.

    Requires poppler-utils (pdf2image) and Tesseract (pytesseract) on the system PATH.
    """
    page_texts: list[str] = []
    images = convert_from_bytes(pdf_bytes)
    for image in images:
        text = pytesseract.image_to_string(image)
        if text:
            page_texts.append(text.strip())
    return "\n\n".join(page_texts)


def extract_resume_text(pdf_bytes: bytes) -> str:
    """Try pdfplumber first; fall back to OCR when the result is near-empty."""
    text = extract_text_from_pdf(pdf_bytes)
    if is_near_empty(text):
        text = ocr_fallback(pdf_bytes)
    return clean_text(text)


def clean_json_response(text: str) -> str:
    """Strip accidental markdown fences and whitespace from the model response."""
    cleaned = re.sub(r"```(?:json)?\s*", "", text).strip()
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE)
    return cleaned


KB_COLLECTION_NAME = "company_info"
KB_PATH = Path("chroma_db")
FAQ_PATH = Path("data/company_faq.md")


def load_faq_chunks() -> list[str]:
    """Load FAQ chunks from the markdown knowledge base file."""
    if not FAQ_PATH.exists():
        return []

    raw = FAQ_PATH.read_text(encoding="utf-8")
    chunks: list[str] = []
    for section in raw.split("## "):
        section = section.strip()
        if not section:
            continue
        lines = [line.strip() for line in section.splitlines() if line.strip()]
        if not lines:
            continue
        title = lines[0]
        body = "\n".join(lines[1:]).strip()
        chunk = f"{title}\n{body}" if body else title
        chunks.append(chunk)

    if not chunks:
        for paragraph in raw.split("\n\n"):
            paragraph = paragraph.strip()
            if paragraph:
                chunks.append(paragraph)

    return chunks


def build_knowledge_base(jd_text: str | None = None) -> None:
    """Build the local Chroma knowledge base from company FAQ and optional JD content."""
    if not RAG_AVAILABLE:
        return

    try:
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        print(f"Skipping KB build; dependency error: {e}")
        return

    KB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(KB_PATH))

    try:
        collection = client.get_collection(name=KB_COLLECTION_NAME)
    except Exception:
        collection = client.create_collection(name=KB_COLLECTION_NAME)

    if collection.count() == 0:
        chunks = load_faq_chunks()
        documents: list[str] = chunks.copy()
        ids: list[str] = [f"faq_{i}" for i in range(len(chunks))]
        metadatas: list[dict[str, str]] = [{"source": "company_faq"} for _ in chunks]

        if jd_text:
            ids.append("job_description")
            documents.append(jd_text)
            metadatas.append({"source": "job_description"})

        if not documents:
            return

        embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = embed_model.encode(documents, show_progress_bar=False, convert_to_numpy=True)
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return

    if jd_text:
        try:
            collection.delete(ids=["job_description"])
        except Exception:
            pass

        embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = embed_model.encode([jd_text], show_progress_bar=False, convert_to_numpy=True)
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()

        collection.add(
            ids=["job_description"],
            documents=[jd_text],
            metadatas=[{"source": "job_description"}],
            embeddings=embeddings,
        )


def query_knowledge_base(question: str, n_results: int = 2) -> list[str]:
    """Query the local Chroma knowledge base for relevant FAQ chunks."""
    if not RAG_AVAILABLE:
        return []

    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(KB_PATH))
        collection = client.get_collection(name=KB_COLLECTION_NAME)
        results = collection.query(query_texts=[question], n_results=n_results, include=["documents"])
    except Exception as e:
        print(f"ChromaDB query failed: {e}")
        return []

    docs = []
    if isinstance(results, dict):
        documents = results.get("documents", [])
        if documents:
            docs = documents[0] if isinstance(documents[0], list) else []
    return [doc for doc in docs if doc]


def answer_role_question(user_question: str) -> str | None:
    """Answer a candidate's question using the local knowledge base and Groq."""
    if not RAG_AVAILABLE:
        return None

    try:
        jd_text = st.session_state.get("jd_text")
        build_knowledge_base(jd_text)
        chunks = query_knowledge_base(user_question, n_results=2)
    except Exception as e:
        print(f"RAG answer failed: {e}")
        return None
    context = "\n\n".join(f"Context {i+1}:\n{chunk}" for i, chunk in enumerate(chunks))

    system_prompt = (
        "Answer the candidate's question using ONLY the provided context. "
        "If the answer isn't in the context, say you'll get a recruiter to follow up."
    )

    user_prompt = (
        f"{system_prompt}\n\n"
        f"Context:\n{context if context else 'No context available.'}\n\n"
        f"Question:\n{user_question}"
    )

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY must be configured in the environment.")
        return None

    try:
        from groq import Groq
    except ImportError:
        st.error("The groq package is required for Phase 5. Add `groq` to requirements.txt.")
        return None

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=500,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_text = None
    if hasattr(response, "choices") and response.choices:
        first_choice = response.choices[0]
        if hasattr(first_choice, "message"):
            raw_text = getattr(first_choice.message, "content", None)
        elif isinstance(first_choice, dict):
            raw_text = first_choice.get("message", {}).get("content")
    if raw_text is None:
        raw_text = str(response)

    cleaned = clean_json_response(raw_text)
    return cleaned


def analyze_profile(jd_text: str, resume_text: str) -> dict[str, Any] | None:
    """Call Groq to compare the resume against the JD and return parsed JSON."""
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        st.error("GROQ_API_KEY must be configured in the environment.")
        return None

    try:
        from groq import Groq
    except ImportError:
        st.error("The groq package is required for Phase 2. Add `groq` to requirements.txt.")
        return None

    system_prompt = (
        "You are a recruitment analyst comparing a candidate resume against a job description. "
        "Analyze the resume for skills, experience, and claims relative to the JD. "
        "Respond ONLY with valid JSON, no markdown fences, no preamble, and no explanations. "
        "Use exactly this schema:\n"
        '{\n'
        '  "skills_matched": ["...", "..."],\n'
        '  "skills_missing": ["...", "..."],\n'
        '  "claims_to_verify": [\n'
        '    {"claim": "...", "reason": "why this is vague/inflated/worth probing"}\n'
        '  ],\n'
        '  "overall_summary": "2-3 sentence summary of fit"\n'
        '}'
    )

    full_prompt = (
        f"Job Description:\n{jd_text}\n\n"
        f"Resume Text:\n{resume_text}"
    )

    # Note: Groq's free tier has per-minute rate limits; avoid rapid repeated calls during testing.
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=1000,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_prompt},
        ],
    )

    raw_text = None
    if hasattr(response, "choices") and response.choices:
        first_choice = response.choices[0]
        if hasattr(first_choice, "message"):
            raw_text = getattr(first_choice.message, "content", None)
        elif isinstance(first_choice, dict):
            raw_text = first_choice.get("message", {}).get("content")
    if raw_text is None:
        raw_text = str(response)

    cleaned = clean_json_response(raw_text)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        st.error("Could not parse Groq response as JSON. Raw response:")
        st.error(raw_text)
        return None

    return parsed


# --- Phase 3: Question Generator ---
def generate_questions(profile_analysis: dict[str, Any]) -> dict[str, Any] | None:
    """Call Groq to generate targeted screening questions from the profile analysis."""
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        st.error("GROQ_API_KEY must be configured in the environment.")
        return None

    try:
        from groq import Groq
    except ImportError:
        st.error("The groq package is required for Phase 3. Add `groq` to requirements.txt.")
        return None

    system_prompt = (
        "You are a recruitment screener generating targeted interview questions. "
        "Use the provided missing skills and claims to verify to produce concise, focused questions. "
        "Respond ONLY with valid JSON, no markdown fences, no preamble, and no explanations. "
        "Use exactly this schema:\n"
        '{\n'
        '  "questions": [\n'
        '    {"question": "...", "tests": "...", "good_answer_signal": "..."}\n'
        '  ]\n'
        '}'
    )

    skills_missing = profile_analysis.get("skills_missing", [])
    claims_to_verify = profile_analysis.get("claims_to_verify", [])

    user_prompt = (
        f"Skills missing:\n{json.dumps(skills_missing, indent=2)}\n\n"
        f"Claims to verify:\n{json.dumps(claims_to_verify, indent=2)}\n\n"
        "Generate 3-5 targeted interview questions total. Prioritize probing claims_to_verify, "
        "then cover 1-2 critical skills_missing if relevant. "
        "Do not include any extra explanatory text."
    )

    # Note: Groq's free tier has per-minute rate limits, so avoid repeated rapid calls during testing.
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=1000,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_text = None
    if hasattr(response, "choices") and response.choices:
        first_choice = response.choices[0]
        if hasattr(first_choice, "message"):
            raw_text = getattr(first_choice.message, "content", None)
        elif isinstance(first_choice, dict):
            raw_text = first_choice.get("message", {}).get("content")
    if raw_text is None:
        raw_text = str(response)

    cleaned = clean_json_response(raw_text)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        st.error("Could not parse Groq question response as JSON. Raw response:")
        st.error(raw_text)
        return None

    return parsed


def evaluate_candidate(transcript: list[dict[str, str]], profile_analysis: dict[str, Any]) -> dict[str, Any] | None:
    """Call Groq to evaluate candidate fit and return structured recruiter feedback."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY must be configured in the environment.")
        return None

    try:
        from groq import Groq
    except ImportError:
        st.error("The groq package is required for Phase 6. Add `groq` to requirements.txt.")
        return None

    if not transcript:
        st.error("No screening transcript available for evaluation.")
        return None

    transcript_text = []
    for idx, entry in enumerate(transcript, start=1):
        question = entry.get("question", "")
        answer = entry.get("answer", "")
        tests = entry.get("tests", "")
        good_signal = entry.get("good_answer_signal", "")
        transcript_text.append(
            f"Question {idx}: {question}\nAnswer: {answer}\nTests: {tests}\nGood answer signal: {good_signal}"
        )

    transcript_block = "\n\n".join(transcript_text)

    system_prompt = (
        "You are a recruiter evaluation analyst. Review the screening transcript and the profile analysis. "
        "Your response MUST be valid JSON only, with no markdown fences, no preamble, and no explanation. "
        "Use exactly this schema:\n"
        '{\n'
        '  "fit_score": 0,\n'
        '  "evidence_per_question": [\n'
        '    {"question": "...", "answer": "...", "evidence": "..."}\n'
        '  ],\n'
        '  "red_flags": ["..."],\n'
        '  "recommendation": "hire/hold/reject",\n'
        '  "recommendation_reasoning": "..."\n'
        '}'
    )

    user_prompt = (
        "Profile analysis:\n"
        f"{json.dumps(profile_analysis, indent=2)}\n\n"
        "Screening transcript:\n"
        f"{transcript_block}\n\n"
        "Based on the candidate's answers and the profile analysis, assign a fit score from 0 to 100, identify any red flags, and recommend one of: hire, hold, or reject. "
        "Provide concise reasoning linked to evidence from the transcript and profile analysis."
    )

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=800,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_text = None
    if hasattr(response, "choices") and response.choices:
        first_choice = response.choices[0]
        if hasattr(first_choice, "message"):
            raw_text = getattr(first_choice.message, "content", None)
        elif isinstance(first_choice, dict):
            raw_text = first_choice.get("message", {}).get("content")
    if raw_text is None:
        raw_text = str(response)

    cleaned = clean_json_response(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        st.error("Could not parse Groq evaluation response as JSON. Raw response:")
        st.error(raw_text)
        return None

    return parsed


def main() -> None:
    st.set_page_config(page_title="AI Prescreening", page_icon="📄", layout="wide")
    st.title("AI Prescreening Prototype")
    st.caption("Phase 1 — Resume & Job Description Ingestion")

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    jd_text = clean_text(
        st.text_area(
            "Job Description",
            height=200,
            placeholder="Paste the full job description here…",
            key="jd_input",
        )
    )

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF only)",
        type=["pdf"],
        help="Only PDF files are supported in Phase 1.",
    )

    resume_text = ""
    extraction_failed = False

    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()
        with st.spinner("Extracting text from resume…"):
            resume_text = extract_resume_text(pdf_bytes)
            resume_text = clean_text(resume_text)

        if is_near_empty(resume_text):
            st.error("Could not extract readable text from this resume")
            extraction_failed = True
        else:
            with st.expander("Show extracted resume text"):
                st.text(resume_text)

    # ------------------------------------------------------------------
    # JD confirmation & session state
    # ------------------------------------------------------------------
    if jd_text.strip():
        st.subheader("Job Description (confirmation)")
        st.text(jd_text)

    if jd_text.strip() and resume_text and not extraction_failed:
        st.session_state.jd_text = jd_text.strip()
        st.session_state.resume_text = resume_text
        if st.session_state.get("kb_last_jd_text") != st.session_state.jd_text:
            build_knowledge_base(st.session_state.jd_text)
            st.session_state.kb_last_jd_text = st.session_state.jd_text

    # ------------------------------------------------------------------
    # Phase 2: Analyze profile
    # ------------------------------------------------------------------
    if st.button("Analyze Profile →", type="primary"):
        if not jd_text.strip():
            st.warning("Please enter a Job Description before continuing.")
        elif uploaded_file is None:
            st.warning("Please upload a resume PDF before continuing.")
        elif extraction_failed or is_near_empty(resume_text):
            st.error("Could not extract readable text from this resume")
        else:
            with st.spinner("Analyzing profile with Groq…"):
                analysis = analyze_profile(jd_text.strip(), resume_text)

            if analysis is not None:
                st.session_state.profile_analysis = analysis
                st.success("Profile analysis completed.")

    if st.session_state.get("profile_analysis"):
        analysis = st.session_state.profile_analysis
        st.subheader("Profile Analysis")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Skills Matched**")
            matched = analysis.get("skills_matched", [])
            if matched:
                for skill in matched:
                    st.success(f"{skill}")
            else:
                st.info("No matched skills were identified.")

        with col2:
            st.markdown("**Skills Missing**")
            missing = analysis.get("skills_missing", [])
            if missing:
                for skill in missing:
                    st.warning(f"{skill}")
            else:
                st.info("No missing skills were identified.")

        st.markdown("**Claims to Verify**")
        claims = analysis.get("claims_to_verify", [])
        if claims:
            for claim_item in claims:
                claim = claim_item.get("claim", "")
                reason = claim_item.get("reason", "")
                st.info(f"**Claim:** {claim}\n\n**Reason:** {reason}")
        else:
            st.info("No claims requiring verification were identified.")

        summary = analysis.get("overall_summary", "")
        if summary:
            st.markdown("**Overall Summary**")
            st.write(summary)

        if st.button("Generate Questions →", type="primary"):
            with st.spinner("Generating screening questions with Groq…"):
                questions = generate_questions(analysis)

            if questions is not None:
                st.session_state.screening_questions = questions
                st.session_state.chat_started = False
                st.session_state.current_q_index = 0
                st.session_state.transcript = []
                st.session_state.final_evaluation = None
                st.success("Screening questions generated.")

    if st.session_state.get("screening_questions"):
        screening_questions = st.session_state.screening_questions
        questions = screening_questions.get("questions", [])
        with st.expander("Generated Screening Questions"):
            if questions:
                for idx, question_item in enumerate(questions, start=1):
                    question_text = question_item.get("question", "")
                    st.write(f"{idx}. {question_text}")
            else:
                st.info("No questions were generated.")

        if "chat_started" not in st.session_state:
            st.session_state.chat_started = False
        if "current_q_index" not in st.session_state:
            st.session_state.current_q_index = 0
        if "transcript" not in st.session_state:
            st.session_state.transcript = []

        # --- Phase 4: Conversational Screening ---
        if not st.session_state.chat_started:
            if st.button("Start Screening Chat →", type="primary"):
                st.session_state.chat_started = True
                st.session_state.current_q_index = 0
                st.session_state.transcript = []
                st.session_state.final_evaluation = None
                st.rerun()
        else:
            st.subheader("Screening Chat")

            for item in st.session_state.transcript:
                with st.chat_message("assistant"):
                    st.write(item.get("question", ""))
                with st.chat_message("user"):
                    st.write(item.get("answer", ""))

            if st.session_state.current_q_index < len(questions):
                current_item = questions[st.session_state.current_q_index]
                with st.chat_message("assistant"):
                    st.write(current_item.get("question", ""))

                user_answer = st.chat_input("Your answer")
                if user_answer:
                    st.session_state.transcript.append(
                        {
                            "question": current_item.get("question", ""),
                            "answer": user_answer,
                            "tests": current_item.get("tests", ""),
                            "good_answer_signal": current_item.get("good_answer_signal", ""),
                        }
                    )
                    st.session_state.current_q_index += 1
                    st.rerun()
            else:
                st.success("Screening complete! Ready for evaluation.")
                if st.button("Next: Final Evaluation →", type="primary"):
                    with st.spinner("Evaluating candidate for recruiter review…"):
                        final_eval = evaluate_candidate(
                            st.session_state.transcript,
                            st.session_state.profile_analysis,
                        )
                    if final_eval is not None:
                        st.session_state.final_evaluation = final_eval
                        st.success("Final evaluation completed.")
                        st.rerun()

            if st.session_state.get("final_evaluation"):
                evaluation = st.session_state.final_evaluation
                st.subheader("Recruiter Evaluation Dashboard")
                score = evaluation.get("fit_score")
                recommendation = evaluation.get("recommendation", "N/A")
                reasoning = evaluation.get("recommendation_reasoning", "No reasoning provided.")
                red_flags = evaluation.get("red_flags", [])
                evidence_list = evaluation.get("evidence_per_question", [])

                col1, col2 = st.columns([1, 2])
                with col1:
                    st.metric("Fit Score", score if isinstance(score, int) else "N/A")
                    st.markdown(f"**Recommendation:** {recommendation.capitalize() if isinstance(recommendation, str) else 'N/A'}")
                with col2:
                    st.markdown("**Recommendation Reasoning**")
                    st.write(reasoning)

                if red_flags:
                    st.markdown("**Red Flags**")
                    for flag in red_flags:
                        st.warning(flag)
                else:
                    st.info("No red flags identified.")

                if evidence_list:
                    st.markdown("**Evidence by Question**")
                    for item in evidence_list:
                        question = item.get("question", "")
                        answer = item.get("answer", "")
                        evidence = item.get("evidence", "")
                        st.markdown(f"**Q:** {question}")
                        st.write(f"**A:** {answer}")
                        st.write(f"**Evidence:** {evidence}")
                        st.write("---")

        # --- Phase 5: RAG Side-Channel ---
        if RAG_AVAILABLE:
            with st.expander("Have a question about the role? Ask here"):
                rag_question = st.text_input("Ask about the role or company", key="rag_question")
                if st.button("Submit question", key="rag_submit"):
                    if rag_question.strip():
                        answer = answer_role_question(rag_question.strip())
                        if answer:
                            st.info(answer)
                        else:
                            st.info("No answer available from the knowledge base at this time.")
                    else:
                        st.warning("Please enter a question before submitting.")


if __name__ == "__main__":
    main()
