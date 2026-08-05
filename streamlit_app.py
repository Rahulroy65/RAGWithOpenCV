import os
import re
import tempfile
from io import BytesIO

import cv2
import numpy as np
import streamlit as st
from openai import OpenAI
from PIL import Image
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(page_title="Life Insurance RAG Assistant", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    .violet-header {
        background: linear-gradient(120deg, #5B21B6, #7C3AED, #A855F7);
        color: white; padding: 1.5rem 1.8rem; border-radius: 16px;
        box-shadow: 0 8px 24px rgba(91, 33, 182, .25); margin-bottom: 1.2rem;
    }
    .violet-header h1 {margin: 0; font-size: 2.1rem;}
    .violet-header p {margin: .45rem 0 0; opacity: .95;}
    .info-card {border: 1px solid #DDD6FE; border-left: 5px solid #7C3AED;
        background: #F5F3FF; padding: .85rem 1rem; border-radius: 10px; color: #2E1065;}
    div.stButton > button {background: #7C3AED; color: white; border: 0;}
    div.stButton > button:hover {background: #6D28D9; color: white;}
</style>
<div class="violet-header">
  <h1>🛡️ Life Insurance Policy Assistant</h1>
  <p>OpenCV document enhancement + retrieval-augmented generation (RAG)</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-card"><b>Demo use case:</b> Upload policy documents or use the sample policy,
then ask about eligibility, exclusions, grace periods, claims, beneficiaries, or riders.
Answers are grounded in the most relevant policy passages.</div>
""", unsafe_allow_html=True)

SAMPLE_DOCUMENT = """DEMO SECURELIFE TERM POLICY — SAMPLE ONLY

Section 1 — Coverage. The policy provides a death benefit of $500,000 for a 20-year term,
subject to premiums being paid and all policy provisions. Coverage begins on the effective date shown in the schedule.

Section 2 — Premium Grace Period. A grace period of 31 calendar days is allowed after a premium due date.
Coverage remains active during this period. If the insured dies during the grace period, the unpaid premium may be deducted from the benefit.

Section 3 — Beneficiaries. The owner may change a revocable beneficiary by submitting a signed request.
The change becomes effective when recorded by the insurer, subject to payments already made before recording.

Section 4 — Contestability. Except for nonpayment of premium, the insurer may contest material misstatements
in the application during the first two years from the policy effective date, as permitted by applicable law.

Section 5 — Suicide Exclusion. If the insured dies by suicide within two years of the effective date,
the benefit is limited to a refund of premiums paid, subject to state law. After that period, the regular death benefit applies.

Section 6 — Claim Submission. A claimant should notify the insurer, submit a completed claim form,
a certified death certificate, and proof of identity. The insurer may request additional information reasonably needed to review the claim.

Section 7 — Accelerated Death Benefit Rider. If included in the schedule, this rider may allow early payment
of part of the death benefit after certification of a qualifying terminal illness with a life expectancy of 12 months or less.
An accelerated payment reduces the remaining death benefit.

Section 8 — Exclusions. No benefit is payable for a loss caused by fraud in the application where legally contestable.
Other limitations or exclusions apply only if stated in the policy or an attached rider.

This fictional text is for a software demonstration and is not insurance, legal, medical, or financial advice.
"""


def preprocess_image(image_bytes):
    """Enhance noisy or blurred scans with OpenCV for more reliable OCR."""
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    enlarged = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    contrast = clahe.apply(enlarged)
    blurred = cv2.GaussianBlur(contrast, (0, 0), 2.0)
    sharpened = cv2.addWeighted(contrast, 2.2, blurred, -1.2, 0)
    denoised = cv2.fastNlMeansDenoising(sharpened, None, 10, 7, 21)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 41, 13
    )
    return image, binary


def ocr_image(binary_image):
    try:
        import pytesseract
        results = []
        for config in ("--oem 3 --psm 6", "--oem 3 --psm 4", "--oem 3 --psm 3"):
            text = pytesseract.image_to_string(binary_image, config=config)
            if text.strip():
                results.append(text)
        return max(results, key=len) if results else ""
    except Exception as exc:
        st.warning(f"OCR is unavailable ({exc}). Install the Tesseract system package, then restart the app.")
        return ""


def extract_uploaded_file(uploaded):
    raw = uploaded.getvalue()
    suffix = uploaded.name.lower().rsplit(".", 1)[-1]
    previews = []
    if suffix == "txt":
        return raw.decode("utf-8", errors="ignore"), previews
    if suffix == "pdf":
        reader = PdfReader(BytesIO(raw))
        pages = []
        for index, page in enumerate(reader.pages, start=1):
            pages.append(f"[Page {index}]\n{page.extract_text() or ''}")
        return "\n\n".join(pages), previews
    original, processed = preprocess_image(raw)
    previews.append((uploaded.name, original, processed))
    extracted_text = ocr_image(processed)
    if extracted_text.strip():
        with st.expander(f"OCR extracted text - {uploaded.name}"):
            st.text(extracted_text)
    return extracted_text, previews


def chunk_text(text, source, chunk_size=900, overlap=150):
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    chunks = []
    start = 0
    number = 1
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            boundary = clean.rfind(". ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        body = clean[start:end].strip()
        if body:
            chunks.append({"id": f"{source} · chunk {number}", "text": body})
            number += 1
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def retrieve(question, chunks, vectorizer, matrix, top_k=4):
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix)[0]
    best = scores.argsort()[::-1][:min(top_k, len(chunks))]
    return [(chunks[i], float(scores[i])) for i in best]


def generate_answer(client, question, retrieved):
    context = "\n\n".join(
        f"SOURCE: {item['id']}\nPASSAGE: {item['text']}" for item, _ in retrieved
    )
    prompt = f"""You are a careful life-insurance policy assistant for a demonstration.
Answer only from the supplied passages. If the passages do not contain the answer, say so clearly.
Do not invent coverage, eligibility, claim outcomes, or legal conclusions.
Cite supporting sources inline using square brackets exactly as labeled, for example [sample_policy.txt · chunk 2].
End with: 'Demo only—confirm details in the issued policy or with a licensed professional.'

PASSAGES
{context}

QUESTION
{question}
"""
    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return response.choices[0].message.content


with st.sidebar:
    st.header("Configuration")
    try:
        deployed_key = st.secrets.get("OPENROUTER_API_KEY", "")
    except Exception:
        deployed_key = ""
    entered_key = st.text_input(
        "OpenRouter API key", type="password", placeholder="sk-or-v1-...",
        help="Create a key at https://openrouter.ai/keys. It is kept only in this app session."
    )
    api_key = entered_key or deployed_key or os.getenv("OPENROUTER_API_KEY", "")
    top_k = st.slider("Retrieved passages", 2, 6, 4)
    st.caption("The key is used only for hosted answer generation. Do not place it directly in notebook code.")
    st.divider()
    st.markdown("**Pipeline**")
    st.markdown("1. Upload policy\n2. OpenCV cleanup + OCR\n3. Chunk + embed\n4. Retrieve passages\n5. Grounded LLM answer")

tab1, tab2, tab3 = st.tabs(["1 · Documents", "2 · Ask questions", "3 · How it works"])

with tab1:
    use_sample = st.checkbox("Include fictional sample life-insurance policy", value=True)
    uploaded_files = st.file_uploader(
        "Upload policy documents", type=["pdf", "png", "jpg", "jpeg", "txt"], accept_multiple_files=True
    )
    if st.button("Process documents", use_container_width=True):
        documents = []
        all_previews = []
        if use_sample:
            documents.append(("sample_policy.txt", SAMPLE_DOCUMENT))
        for uploaded in uploaded_files:
            with st.spinner(f"Processing {uploaded.name}..."):
                text, previews = extract_uploaded_file(uploaded)
                documents.append((uploaded.name, text))
                all_previews.extend(previews)
        chunks = []
        for source, text in documents:
            chunks.extend(chunk_text(text, source))
        if not chunks:
            st.error("No text was extracted. Try a text-based PDF, TXT file, or install Tesseract for scanned images.")
        else:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            matrix = vectorizer.fit_transform([c["text"] for c in chunks])
            st.session_state.update(
                chunks=chunks, vectorizer=vectorizer, matrix=matrix, previews=all_previews
            )
            st.success(f"Ready: {len(documents)} document(s), {len(chunks)} searchable passages.")
    if st.session_state.get("previews"):
        st.subheader("OpenCV preprocessing preview")
        for name, original, processed in st.session_state.previews:
            st.caption(name)
            col1, col2 = st.columns(2)
            col1.image(original, caption="Original scan", use_container_width=True)
            col2.image(processed, caption="Enhanced for OCR", use_container_width=True, clamp=True)

with tab2:
    ready = all(key in st.session_state for key in ("chunks", "vectorizer", "matrix"))
    if not ready:
        st.info("Process at least one document in the Documents tab first.")
    question = st.text_input("Ask a policy question", placeholder="What is the premium grace period?")
    examples = [
        "What is the premium grace period?",
        "What documents are required for a claim?",
        "How does the accelerated death benefit affect the remaining benefit?",
    ]
    st.caption("Try: " + " · ".join(examples))
    if st.button("Retrieve and answer", disabled=not ready, use_container_width=True):
        if not question.strip():
            st.warning("Enter a question.")
        elif not api_key:
            st.error("Enter your OpenRouter API key in the sidebar.")
        else:
            try:
                client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
                with st.spinner("Retrieving policy clauses and generating a grounded answer..."):
                    found = retrieve(
                        question, st.session_state.chunks, st.session_state.vectorizer,
                        st.session_state.matrix, top_k
                    )
                    answer = generate_answer(client, question, found)
                st.subheader("Answer")
                st.write(answer)
                with st.expander("Retrieved evidence", expanded=True):
                    for item, score in found:
                        st.markdown(f"**{item['id']}** — similarity `{score:.3f}`")
                        st.write(item["text"])
            except Exception as exc:
                st.error(f"Request failed: {exc}")

with tab3:
    st.markdown("""
### RAG workflow

1. **Ingest:** The app reads selectable text from PDF/TXT files.
2. **Computer vision:** For uploaded scans, OpenCV converts the page to grayscale, removes noise,
   and applies adaptive thresholding. Tesseract OCR converts the enhanced scan into text.
3. **Chunk:** Extracted text is split into overlapping passages so clauses remain searchable.
4. **Retrieve:** Lightweight TF-IDF vectors represent the passages and question;
   cosine similarity selects the closest passages without an embedding API or model download.
5. **Generate:** The LLM receives only those passages, is instructed not to guess, and cites its evidence.

### Production improvements

- Encrypt documents, redact sensitive personal information, and enforce retention controls.
- Use page-aware OCR, document classification, access control, audit logs, and human review.
- Evaluate retrieval recall, citation correctness, hallucination rate, latency, and cost.
- Treat the issued policy and applicable law—not this assistant—as authoritative.
""")
