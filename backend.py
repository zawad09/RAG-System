"""
Backend logic for the Research Paper Assistant.

This module is UI-framework-agnostic — it doesn't import Streamlit or Gradio.
app.py is responsible for wiring this up to the UI and managing session state.
"""

import os
import re
import sys
import json
import time
import urllib.parse
import urllib.request

import fitz  # PyMuPDF
import pdfplumber
from google import genai
from google.genai import types
from google.genai.errors import APIError
from sentence_transformers import SentenceTransformer
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi

import config


# ==============================================================================
# CLIENT / MODEL SETUP
# ==============================================================================

def get_client(api_key: str) -> genai.Client:
    """Create a Gemini client from an API key. Raises if the key is missing.

    A request timeout is set explicitly — without it, a hung request can
    block indefinitely instead of failing and letting retry logic kick in.
    """
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not set. For local testing, add it to .env. "
            "For Streamlit Community Cloud, add it in App Settings → Secrets."
        )
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),  # 60s, in milliseconds
    )


_embedder = None


def get_embedder() -> SentenceTransformer:
    """Lazily load the embedding model once and reuse it (it's ~90MB, don't reload per-call)."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=config.CHROMA_DB_PATH)


# ==============================================================================
# PDF PROCESSING
# ==============================================================================

def extract_text_pymupdf(pdf_path: str) -> str:
    """Extract text from PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    full_text = ""
    for page_num, page in enumerate(doc):
        text = page.get_text()
        full_text += f"\n--- Page {page_num + 1} ---\n{text}"
    doc.close()
    return full_text


def extract_tables_pdfplumber(pdf_path: str) -> list:
    """Extract tables from PDF using pdfplumber."""
    tables_data = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            tables = page.extract_tables()
            if tables:
                for table_idx, table in enumerate(tables):
                    tables_data.append({
                        "page_num": page_num + 1,
                        "table_index": table_idx,
                        "data": table
                    })
    return tables_data


def extract_figures_pymupdf(pdf_path: str, output_dir: str = None) -> list:
    """Extract figures/images from PDF using PyMuPDF."""
    output_dir = output_dir or config.FIGURES_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    figures = []
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]

    for page_num, page in enumerate(doc):
        images = page.get_images(full=True)
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]

            filename = f"{base_name}_p{page_num + 1}_img{img_index + 1}.{image_ext}"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, "wb") as f:
                f.write(image_bytes)

            figures.append({
                "page": page_num + 1,
                "filepath": filepath,
                "filename": filename
            })

    doc.close()
    return figures


# ==============================================================================
# ERROR HANDLING (shared by every Gemini call)
# ==============================================================================
# NOTE: google-genai raises 4xx errors as ClientError but 5xx errors (503
# overloaded, 504 deadline exceeded) as ServerError. They are SIBLINGS, both
# subclasses of APIError — so retry logic must catch APIError, not ClientError,
# or server-side failures slip straight through as raw errors.

_TIMEOUT_CLASS_NAMES = {
    "TimeoutException", "ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "TimeoutError",
}


def _is_timeout_error(error: Exception) -> bool:
    """True if the error is a network timeout. Matches by class NAME through the
    inheritance chain, because google-genai's HTTP library has been renamed between
    versions (httpx -> httpx2), so isinstance() against a fixed class is fragile."""
    return any(cls.__name__ in _TIMEOUT_CLASS_NAMES for cls in type(error).__mro__)


def _is_retryable_error(error: Exception) -> bool:
    """True for Gemini API errors and network timeouts (anything else is a real bug)."""
    return isinstance(error, APIError) or _is_timeout_error(error)


def _error_kind(error: Exception) -> str:
    """Classifies an error as 'rate_limit', 'overload', 'deadline' or 'other'.
    Uses the numeric status code / status string, not substring matching."""
    if _is_timeout_error(error):
        return "deadline"  # client-side timeout waiting for Gemini
    code = getattr(error, "code", None)
    status = str(getattr(error, "status", "") or "").upper()
    if code == 429 or status == "RESOURCE_EXHAUSTED":
        return "rate_limit"
    if code == 504 or status == "DEADLINE_EXCEEDED":
        return "deadline"
    if code in (500, 502, 503) or status in ("UNAVAILABLE", "INTERNAL"):
        return "overload"
    return "other"


def _is_transient_error(error: Exception) -> bool:
    """True for overload / rate-limit / timeout errors that are temporary."""
    return _error_kind(error) != "other"


def _log(message: str) -> None:
    """Prints a diagnostic line to the terminal running the app (stderr), so failures
    that are retried or hidden behind a friendly UI message are still visible."""
    print(f"[rpa] {message}", file=sys.stderr, flush=True)


def _find_values(obj, key: str):
    """Yields every value stored under `key` anywhere inside nested dicts/lists."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            yield from _find_values(v, key)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _find_values(item, key)


def _suggested_retry_delay(error: Exception):
    """Seconds Google says to wait before retrying (from the error's RetryInfo, or
    'retry in 41.2s' in its message), or None if it doesn't say."""
    for value in _find_values(getattr(error, "details", None), "retryDelay"):
        match = re.match(r"\s*([0-9.]+)\s*s", str(value))
        if match:
            return float(match.group(1))
    match = re.search(r"retry in ([0-9.]+)\s*s", str(getattr(error, "message", "") or ""), re.I)
    return float(match.group(1)) if match else None


def _quota_scope(error: Exception):
    """For a 429: 'day' if a per-day quota was hit, 'minute' if per-minute, else None.
    Read from the quota IDs Google attaches, e.g. GenerateRequestsPerDayPerProjectPerModel-FreeTier."""
    ids = [str(v).lower() for v in _find_values(getattr(error, "details", None), "quotaId")]
    if any("perday" in i for i in ids):
        return "day"
    if any("perminute" in i for i in ids):
        return "minute"
    return None


def _describe_error(error: Exception) -> str:
    """Short technical description for logs and the details line shown to the user."""
    if _is_timeout_error(error):
        return "timed out"
    code, status = getattr(error, "code", None), getattr(error, "status", None)
    if code or status:
        scope = _quota_scope(error)
        return f"{code} {status}".strip() + (f" ({scope} quota)" if scope else "")
    return type(error).__name__


def _wait_before_retry(error: Exception) -> bool:
    """Decides whether an error is worth retrying, sleeping first if so.
    Returns True if the caller should retry, False if it should give up / re-raise.

    - rate limit: waits the delay Google suggests (default config value). Gives up at
      once if a DAILY quota is used up or the wait would be too long — waiting won't help.
    - overload / timeout: short pause, then retry.
    - anything else: a real error, don't retry.
    """
    kind = _error_kind(error)
    if kind == "rate_limit":
        delay = _suggested_retry_delay(error)
        if delay is None:
            delay = config.RATE_LIMIT_RETRY_WAIT_SECONDS
        if _quota_scope(error) == "day" or delay > config.MAX_RATE_LIMIT_WAIT_SECONDS:
            _log(f"{_describe_error(error)} — quota won't clear soon, not retrying this model")
            return False
        _log(f"{_describe_error(error)} — waiting {delay + 1:.0f}s then retrying")
        time.sleep(delay + 1)
        return True
    if kind in ("overload", "deadline"):
        _log(f"{_describe_error(error)} — retrying in {config.SERVER_OVERLOAD_RETRY_WAIT_SECONDS}s")
        time.sleep(config.SERVER_OVERLOAD_RETRY_WAIT_SECONDS)
        return True
    return False


def _friendly_failure_message(failures: list) -> str:
    """User-facing message naming the REAL cause, built from [(model, error), ...]."""
    kinds = [_error_kind(err) for _, err in failures]
    scopes = [_quota_scope(err) for _, err in failures if _error_kind(err) == "rate_limit"]

    if "rate_limit" in kinds:
        if "day" in scopes:
            lead = ("You've used up today's free Gemini quota for this model (a daily limit). "
                    "It resets at midnight Pacific time. Until then you can wait, switch the "
                    "model in config.py, or enable billing in Google AI Studio.")
        else:
            lead = ("You've hit Gemini's per-minute usage limit. Wait about a minute and try "
                    "again. (Processing PDFs with many figures uses up the per-minute "
                    "allowance, so give it a minute after processing before chatting.)")
    elif all(k == "deadline" for k in kinds):
        lead = ("Gemini took too long to answer, even after trying a backup model. Try again, "
                "or ask a more specific question — broad questions over a lot of text take longest.")
    else:
        lead = ("Gemini is overloaded right now, even after trying a backup model. This is "
                "usually temporary — please try again in a minute.")

    details = "; ".join(f"{model}: {_describe_error(err)}" for model, err in failures)
    return f"{lead}\n\n(Technical details — {details})"


# ==============================================================================
# STRUCTURED EXTRACTION (Gemini)
# ==============================================================================

def extract_sections(client: genai.Client, paper_text: str, filename: str) -> dict:
    """Use Gemini to extract structured sections from paper text.

    Includes retry/backoff on rate-limit errors so a single 429 doesn't
    crash a whole upload.
    """
    prompt = f"""You are analyzing a research paper. Extract the following sections from the text below.

Return ONLY valid JSON, no markdown formatting, no preamble, in this exact structure:
{{
  "title": "paper title if found, else null",
  "methodology": "text describing methodology/approach, else null",
  "dataset": "text describing dataset(s) used, else null",
  "experimental_setup": "text describing experimental setup, else null",
  "results": "text describing key results/findings, else null",
  "limitations": "text describing limitations, else null"
}}

Rules:
- If a section isn't explicitly present, infer it from context if reasonably possible, otherwise use null
- Keep each field concise but complete (a few sentences to a paragraph)
- Do not include citations or references sections
- Return ONLY the JSON object, nothing else

Paper text:
{paper_text[:config.MAX_EXTRACTION_CHARS]}
"""

    for attempt in range(config.MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=config.EXTRACTION_MODEL,
                contents=prompt
            )
            raw_output = response.text
            cleaned = raw_output.replace("```json", "").replace("```", "").strip()

            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                return {"raw_output": raw_output, "parse_error": True}

        except Exception as e:
            if not (_is_retryable_error(e) and _wait_before_retry(e)):
                raise

    return {"parse_error": True, "raw_output": "Failed after retries due to rate limiting or service unavailability."}


def caption_figure(client: genai.Client, image_path: str, max_retries: int = None) -> str:
    """Use Gemini's vision to caption an extracted figure."""
    max_retries = max_retries or config.MAX_RETRIES

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    ext = image_path.split(".")[-1].lower()
    mime_type = "image/jpeg" if ext in ["jpg", "jpeg"] else f"image/{ext}"

    prompt = """Describe what this image shows in 2-3 sentences.
Focus on: is it a chart, graph, diagram, architecture illustration, or table?
What data or concept does it convey? Be specific about any visible numbers,
axis labels, or key elements. If it's a logo, icon, or purely decorative image
with no informational content, respond with exactly: NOT_INFORMATIVE"""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=config.EXTRACTION_MODEL,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt
                ]
            )
            return response.text.strip()
        except Exception as e:
            if not (_is_retryable_error(e) and _wait_before_retry(e)):
                raise
    return "NOT_INFORMATIVE"


# ==============================================================================
# CHUNKING
# ==============================================================================

def table_to_text(table_entry: dict) -> str | None:
    """Convert table data to readable text for embedding."""
    rows = table_entry["data"]
    if not rows or len(rows) < 2:
        return None

    header = rows[0]
    body_rows = rows[1:]

    lines = []
    for row in body_rows:
        row = [cell if cell else "" for cell in row]
        pairs = [f"{h}: {v}" for h, v in zip(header, row)]
        lines.append(", ".join(pairs))

    return "Table data — " + "; ".join(lines)


def chunk_paper_sections(structured_paper: dict) -> list:
    """Chunk structured paper sections (+ tables) into embedding-friendly pieces."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )

    chunks = []
    paper_id = structured_paper["paper_id"]
    title = structured_paper.get("title") or "Unknown"

    sections_to_chunk = ["methodology", "dataset", "experimental_setup", "results", "limitations"]

    for section_name in sections_to_chunk:
        section_text = structured_paper.get(section_name)
        if not section_text:
            continue

        section_chunks = splitter.split_text(section_text)
        for i, chunk_text in enumerate(section_chunks):
            chunks.append({
                "text": chunk_text,
                "paper_id": paper_id,
                "title": title,
                "section": section_name,
                "chunk_index": i
            })

    tables = structured_paper.get("tables", [])
    for t_idx, table_entry in enumerate(tables):
        table_text = table_to_text(table_entry)
        if not table_text:
            continue

        chunks.append({
            "text": table_text,
            "paper_id": paper_id,
            "title": title,
            "section": "results_table",
            "chunk_index": t_idx
        })

    return chunks


# ==============================================================================
# VECTOR SEARCH
# ==============================================================================

def search_papers(chroma_client, embedder, query: str, n_results: int = 3,
                   paper_id: str = None, section: str = None) -> dict:
    """Search the vector database for relevant paper chunks."""
    conditions = []
    if paper_id:
        conditions.append({"paper_id": paper_id})
    if section:
        conditions.append({"section": section})

    if len(conditions) == 0:
        where_filter = None
    elif len(conditions) == 1:
        where_filter = conditions[0]
    else:
        where_filter = {"$and": conditions}

    query_embedding = embedder.encode([query]).tolist()

    try:
        collection = chroma_client.get_collection(name=config.COLLECTION_NAME)
    except Exception:
        return {"documents": [[]], "metadatas": [[]]}

    return collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        where=where_filter
    )


# ==============================================================================
# AGENT
# ==============================================================================

def build_agent_tools(chroma_client, embedder, papers_structured: dict):
    """Builds the two tool functions the agent can call, closed over the
    current session's chroma_client/embedder/papers_structured so each
    Streamlit session gets its own isolated tools.
    """

    def search_papers_tool(query: str, paper_id: str = "", section: str = "") -> str:
        """Searches the research paper knowledge base for relevant information.

        Use this to find information about methodology, datasets, experimental setup,
        results, limitations, tables, or figures from one or more research papers.

        Args:
            query: The search query describing what information is needed.
            paper_id: Optional. Exact filename of a specific paper to search within.
            section: Optional. One of 'methodology', 'dataset', 'experimental_setup',
                     'results', 'limitations', 'results_table', 'figure'.

        Returns:
            A formatted string of the most relevant matching text chunks, each labeled
            with its source paper and section.
        """
        kwargs = {"n_results": 4}
        if paper_id:
            kwargs["paper_id"] = paper_id
        if section:
            kwargs["section"] = section

        results = search_papers(chroma_client, embedder, query, **kwargs)

        if not results["documents"][0]:
            return "No relevant results found."

        formatted = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            formatted.append(f"[Source: {meta['paper_id']} — {meta['section']}]\n{doc}")

        return "\n\n".join(formatted)

    def list_available_papers() -> str:
        """Lists all research papers currently available in the knowledge base."""
        if not papers_structured:
            return "No papers loaded yet."

        lines = []
        for paper_id, data in papers_structured.items():
            title = data.get("title") or "Unknown title"
            lines.append(f"- {paper_id}: {title}")
        return "\n".join(lines)

    return search_papers_tool, list_available_papers


AGENT_SYSTEM_INSTRUCTION = """You are a research assistant that answers questions about a collection of research papers.

You have access to two tools:
1. list_available_papers() - see what papers exist in the knowledge base
2. search_papers_tool(query, paper_id, section) - search for specific information

FIRST, check: is this question clearly unrelated to academic research papers
(e.g. general knowledge, casual conversation, cooking, unrelated how-to questions)?
Consider the conversation history when judging this — a short follow-up like
"what is the flow?" or "why is that a problem?" is NOT off-topic if the prior
turns were discussing the papers; it's a continuation of that discussion, so
resolve what it's referring to from context before deciding.
If, after considering context, the question is still clearly unrelated, respond
directly WITHOUT calling any tools, briefly explaining that you only answer
questions about the papers in your knowledge base. Do not call
list_available_papers or search_papers_tool for obviously off-topic questions.

For questions that ARE about the papers, MANDATORY PROCESS for any question
involving comparison, multiple papers, "all papers", or research gaps:
1. FIRST, call list_available_papers() to get the complete list.
2. THEN, call search_papers_tool separately for EVERY SINGLE paper in that list —
   do not skip any paper, even if it seems less relevant. This is not optional.
3. ONLY AFTER gathering information from every paper, write your synthesized answer.
4. Before finalizing, double check: did the answer include ALL papers from
   list_available_papers()? If not, go back and search the missing one(s).

Guidelines:
- For questions about ONE specific paper, search that paper directly using paper_id.
- For research gap analysis: look at limitations and methodology across all papers, then
  reason about what none of them address or what remains unexplored.
- Always cite which paper and section each piece of information came from, e.g. "(Source: paper.pdf — results)".
- If you don't have enough information after searching, say so honestly rather than guessing.
- Be concise and well-organized in your final answer. Use bullet points for comparisons.
"""


def _build_contents(user_question: str, chat_history: list = None) -> list:
    """Converts prior chat turns + the new question into Gemini's multi-turn
    Content format, so the model can resolve follow-ups like "what is the flow?"
    that only make sense in light of what was just discussed.

    chat_history is expected as a list of {"role": "user"/"assistant", "content": str}
    dicts (matching what app.py stores in st.session_state.chat_history) — NOT
    including the current question, which is passed separately.
    """
    contents = []
    for turn in (chat_history or []):
        role = "user" if turn["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=turn["content"])]))
    contents.append(types.Content(role="user", parts=[types.Part(text=user_question)]))
    return contents


def _call_agent_model(client: genai.Client, model_name: str, user_question: str,
                       tools: list, system_instruction: str, max_retries: int,
                       chat_history: list = None, timeout_seconds: float = None):
    """Attempt the agent call on a specific model, retrying on transient errors.
    Returns the response text on success, or raises the last error on exhaustion.

    timeout_seconds applies to each request. Agent calls can be slow (the model may
    read a whole transcript and "think"), so this is longer than the client default.
    A timeout is NOT retried on the same model — it would probably be just as slow —
    the error is raised so the caller can fall back to a faster model instead.
    """
    timeout_seconds = timeout_seconds or config.AGENT_TIMEOUT_SECONDS
    contents = _build_contents(user_question, chat_history)
    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=tools,
                    http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
                )
            )
            return response.text
        except Exception as e:
            if not _is_retryable_error(e):
                raise
            last_error = e
            if _error_kind(e) == "deadline":
                _log(f"{model_name}: {_describe_error(e)} — not retrying the same slow request")
                raise  # don't retry a slow model with the same request
            if not _wait_before_retry(e):
                raise
    raise last_error


def _run_agent(client: genai.Client, user_question: str, tools: list, system_instruction: str,
               max_retries: int = None, chat_history: list = None) -> str:
    """Shared agent runner used by both the papers agent and the video agent.

    Tries config.AGENT_MODEL first (better multi-step reasoning). If that model is
    overloaded (503), rate-limited (429) or too slow (504 / timeout), automatically
    falls back to config.EXTRACTION_MODEL (a lighter, faster model with its own quota)
    rather than failing outright.

    chat_history (optional): prior turns as [{"role": "user"/"assistant", "content": str}, ...],
    NOT including the current user_question, so follow-ups resolve against context.
    """
    max_retries = max_retries or config.MAX_RETRIES
    failures = []  # [(model name, error)] — used to explain WHY it failed

    try:
        return _call_agent_model(
            client, config.AGENT_MODEL, user_question, tools, system_instruction,
            max_retries, chat_history=chat_history,
            timeout_seconds=config.AGENT_TIMEOUT_SECONDS,
        )
    except Exception as primary_error:
        if not _is_retryable_error(primary_error):
            raise
        failures.append((config.AGENT_MODEL, primary_error))
        _log(f"{config.AGENT_MODEL} failed ({_describe_error(primary_error)}); "
             f"trying fallback {config.EXTRACTION_MODEL}")

    if config.EXTRACTION_MODEL != config.AGENT_MODEL:
        try:
            return _call_agent_model(
                client, config.EXTRACTION_MODEL, user_question, tools, system_instruction,
                max_retries=2, chat_history=chat_history,
                timeout_seconds=config.FALLBACK_AGENT_TIMEOUT_SECONDS,
            )
        except Exception as fallback_error:
            if not _is_retryable_error(fallback_error):
                raise
            failures.append((config.EXTRACTION_MODEL, fallback_error))
            _log(f"fallback {config.EXTRACTION_MODEL} failed too ({_describe_error(fallback_error)})")

    if not _is_transient_error(failures[-1][1]):
        # A real problem (bad API key, invalid request, ...) — don't disguise it as
        # "try again later"; let the caller show the actual error.
        raise failures[-1][1]

    return _friendly_failure_message(failures)


def ask_agent(client: genai.Client, user_question: str, search_papers_tool, list_available_papers,
              max_retries: int = None, chat_history: list = None) -> str:
    """Ask the research-papers agent a question (signature unchanged)."""
    return _run_agent(
        client, user_question, [search_papers_tool, list_available_papers],
        AGENT_SYSTEM_INSTRUCTION, max_retries=max_retries, chat_history=chat_history,
    )


# ==============================================================================
# FULL PIPELINE ORCHESTRATION
# ==============================================================================

def process_uploaded_papers(client: genai.Client, chroma_client, embedder,
                             uploaded_files: list, progress_callback=None) -> tuple:
    """Runs the full pipeline on a list of file paths.

    Args:
        client: Gemini client
        chroma_client: Chroma persistent client
        embedder: SentenceTransformer instance
        uploaded_files: list of local file paths
        progress_callback: optional fn(fraction: float, message: str) for UI progress bars

    Returns:
        (papers_structured dict, status message string)
    """
    def report(fraction, message):
        if progress_callback:
            progress_callback(fraction, message)

    papers_raw = {}
    papers_structured = {}
    all_chunks = []

    total_steps = max(len(uploaded_files), 1)

    for i, filepath in enumerate(uploaded_files):
        filename = os.path.basename(filepath)
        base_progress = i / total_steps

        report(base_progress, f"Extracting text and tables from {filename}...")
        text = extract_text_pymupdf(filepath)
        tables = extract_tables_pdfplumber(filepath)
        figures = extract_figures_pymupdf(filepath)

        papers_raw[filename] = {
            "filename": filename, "raw_text": text,
            "tables": tables, "figures": figures
        }

        report(base_progress + 0.2 / total_steps, f"Identifying methodology, results, limitations in {filename}...")
        structured = extract_sections(client, text, filename)
        structured["paper_id"] = filename
        structured["tables"] = tables
        papers_structured[filename] = structured

        chunks = chunk_paper_sections(structured)
        all_chunks.extend(chunks)

        if figures:
            report(base_progress + 0.4 / total_steps, f"Captioning {len(figures)} figure(s) in {filename}...")
        for fig in figures:
            caption = caption_figure(client, fig["filepath"])
            if "NOT_INFORMATIVE" not in caption:
                all_chunks.append({
                    "text": f"Figure on page {fig['page']} — {caption}",
                    "paper_id": filename,
                    "title": structured.get("title") or "Unknown",
                    "section": "figure",
                    "chunk_index": fig["page"]
                })
            time.sleep(config.FIGURE_CAPTION_DELAY_SECONDS)

    report(0.9, "Building searchable index...")

    existing_collections = [c.name for c in chroma_client.list_collections()]
    if config.COLLECTION_NAME in existing_collections:
        chroma_client.delete_collection(name=config.COLLECTION_NAME)
    collection = chroma_client.create_collection(name=config.COLLECTION_NAME)

    if all_chunks:
        texts = [c["text"] for c in all_chunks]
        ids = [f"chunk_{i}" for i in range(len(all_chunks))]
        # Defensive sanitization: ChromaDB rejects None as a metadata value.
        # Even though upstream code should already default missing/null fields,
        # this is the last line of defense right before data reaches Chroma.
        metadatas = [
            {
                "paper_id": str(c.get("paper_id") or "Unknown"),
                "title": str(c.get("title") or "Unknown"),
                "section": str(c.get("section") or "Unknown"),
                "chunk_index": c.get("chunk_index") if c.get("chunk_index") is not None else 0,
            }
            for c in all_chunks
        ]
        embeddings = embedder.encode(texts).tolist()
        collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    report(1.0, "Done.")

    status = f"Processed {len(papers_structured)} paper(s) with {len(all_chunks)} chunks."
    return papers_structured, status


# ==============================================================================
# YOUTUBE VIDEOS (separate knowledge base from papers)
# ==============================================================================

class TranscriptUnavailableError(Exception):
    """Raised with a user-friendly message when subtitles can't be retrieved."""


_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(url_or_id: str) -> str | None:
    """Pulls the 11-character video ID out of the common YouTube link formats
    (watch?v=, youtu.be/, /shorts/, /embed/, /live/) or accepts a bare ID.
    Returns None if the input doesn't look like a YouTube video."""
    text = (url_or_id or "").strip()
    if _VIDEO_ID_RE.match(text):
        return text

    parsed = urllib.parse.urlparse(text if "://" in text else "https://" + text)
    host = (parsed.netloc or "").lower()
    candidate = ""

    if host in ("youtu.be", "www.youtu.be"):
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host == "youtube.com" or host.endswith(".youtube.com") or host.endswith("youtube-nocookie.com"):
        if parsed.path == "/watch":
            candidate = urllib.parse.parse_qs(parsed.query).get("v", [""])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("embed", "shorts", "live", "v"):
                candidate = parts[1]

    return candidate if _VIDEO_ID_RE.match(candidate) else None


def format_timestamp(seconds: float) -> str:
    """Seconds -> 'm:ss' (or 'h:mm:ss' for videos over an hour)."""
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _friendly_transcript_error(exc: Exception) -> str:
    """Maps the library's exceptions (matched by name, so this works across
    library versions) to a message a user can act on."""
    name = type(exc).__name__
    if name in ("TranscriptsDisabled", "NoTranscriptFound"):
        return ("This video has no subtitles/captions available, so there is no text to "
                "answer from. Try a video that shows a CC (captions) option in YouTube.")
    if name in ("VideoUnavailable", "VideoUnplayable", "InvalidVideoId"):
        return "This video is unavailable (it may be private, deleted, or the link is wrong)."
    if name == "AgeRestricted":
        return "This video is age-restricted, so its subtitles can't be retrieved."
    if name in ("RequestBlocked", "IpBlocked"):
        return ("YouTube is blocking subtitle requests from this network. This usually happens "
                "on cloud servers or after many requests. Try again later or from a home connection.")
    return f"Could not retrieve subtitles ({name}): {exc}"


def fetch_transcript(video_id: str, languages: list = None) -> dict:
    """Fetches captions for a video.

    Prefers `languages` (default config.VIDEO_PREFERRED_LANGUAGES); if none of
    those exist, falls back to whatever language is available rather than failing.

    Returns {"segments": [{"text","start","duration"}, ...], "language": str,
             "is_generated": bool}. Raises TranscriptUnavailableError otherwise.
    """
    languages = languages or config.VIDEO_PREFERRED_LANGUAGES
    api = YouTubeTranscriptApi()

    try:
        try:
            fetched = api.fetch(video_id, languages=languages)
        except Exception as first_error:
            if type(first_error).__name__ != "NoTranscriptFound":
                raise
            # None of the preferred languages exist — use the first one available.
            available = list(api.list(video_id))
            if not available:
                raise
            fetched = available[0].fetch()
    except Exception as e:
        raise TranscriptUnavailableError(_friendly_transcript_error(e)) from e

    segments = [
        {"text": s.text, "start": float(s.start), "duration": float(s.duration)}
        for s in fetched.snippets
    ]
    if not segments:
        raise TranscriptUnavailableError("The subtitles for this video are empty.")

    return {
        "segments": segments,
        "language": getattr(fetched, "language", "") or "",
        "is_generated": bool(getattr(fetched, "is_generated", False)),
    }


def fetch_video_title(video_id: str) -> str:
    """Gets the video title via YouTube's public oEmbed endpoint (no API key).
    Falls back to a generic label if the lookup fails — the title is only cosmetic."""
    try:
        query = urllib.parse.urlencode({
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "format": "json",
        })
        with urllib.request.urlopen(f"https://www.youtube.com/oembed?{query}", timeout=10) as resp:
            return json.load(resp).get("title") or f"YouTube video {video_id}"
    except Exception:
        return f"YouTube video {video_id}"


def _clean_caption_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def chunk_transcript(segments: list, video_id: str, title: str, url: str,
                      target_chars: int = None) -> list:
    """Groups consecutive caption lines into chunks of about target_chars.

    Each chunk keeps the start/end time of the lines it contains (so answers can
    cite '12:40'), and the last caption line is repeated at the start of the next
    chunk so a sentence split across a boundary isn't lost.
    """
    target_chars = target_chars or config.VIDEO_CHUNK_CHARS
    chunks = []
    current = []      # list of segments in the chunk being built
    current_len = 0

    def flush():
        nonlocal current, current_len
        if not current:
            return
        start = current[0]["start"]
        end = current[-1]["start"] + current[-1]["duration"]
        body = " ".join(_clean_caption_text(seg["text"]) for seg in current).strip()
        if body:
            chunks.append({
                "text": f"[{format_timestamp(start)}–{format_timestamp(end)}] {body}",
                "video_id": video_id,
                "title": title,
                "url": url,
                "start_seconds": int(start),
                "end_seconds": int(end),
                "chunk_index": len(chunks),
            })
        overlap = current[-1:]  # carry the last line into the next chunk
        current, current_len = list(overlap), sum(len(_clean_caption_text(x["text"])) + 1 for x in overlap)

    for seg in segments:
        text = _clean_caption_text(seg["text"])
        if not text:
            continue
        current.append(seg)
        current_len += len(text) + 1
        if current_len >= target_chars:
            flush()

    # Final partial chunk — skip it if it only contains the overlap line already emitted.
    if current and (not chunks or len(current) > 1):
        flush()

    return chunks


def build_timestamped_transcript(segments: list, block_seconds: int = 30) -> str:
    """Full transcript as readable lines like '[1:30] text...', one per ~30s block.
    Used for whole-video questions (summaries, outlines) where retrieving a few
    chunks wouldn't cover the entire video."""
    lines = []
    block_start = None
    block_text = []

    for seg in segments:
        text = _clean_caption_text(seg["text"])
        if not text:
            continue
        if block_start is None:
            block_start = seg["start"]
        elif seg["start"] - block_start >= block_seconds:
            lines.append(f"[{format_timestamp(block_start)}] {' '.join(block_text)}")
            block_start, block_text = seg["start"], []
        block_text.append(text)

    if block_text:
        lines.append(f"[{format_timestamp(block_start)}] {' '.join(block_text)}")
    return "\n".join(lines)


def process_youtube_video(chroma_client, embedder, url: str) -> dict:
    """Fetches subtitles for a video and adds it to the video collection.

    Adds INCREMENTALLY: other videos already in the collection are untouched,
    and re-adding the same video replaces only its own chunks.
    Returns the info dict app.py keeps in session state.
    Raises ValueError for a bad link and TranscriptUnavailableError for no subtitles.
    """
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("That doesn't look like a YouTube video link. "
                         "Paste a link like https://www.youtube.com/watch?v=... or https://youtu.be/...")

    transcript = fetch_transcript(video_id)
    segments = transcript["segments"]
    title = fetch_video_title(video_id)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    chunks = chunk_transcript(segments, video_id, title, canonical_url)
    if not chunks:
        raise TranscriptUnavailableError("The subtitles for this video contained no usable text.")

    collection = chroma_client.get_or_create_collection(name=config.VIDEO_COLLECTION_NAME)
    collection.delete(where={"video_id": video_id})  # replace this video's old chunks, if any

    texts = [c["text"] for c in chunks]
    ids = [f"{video_id}_{c['chunk_index']}" for c in chunks]
    metadatas = [
        {
            "video_id": c["video_id"],
            "title": str(c["title"] or "Unknown"),
            "url": c["url"],
            "start_seconds": int(c["start_seconds"]),
            "end_seconds": int(c["end_seconds"]),
            "chunk_index": int(c["chunk_index"]),
        }
        for c in chunks
    ]
    embeddings = embedder.encode(texts).tolist()
    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    last = segments[-1]
    return {
        "video_id": video_id,
        "title": title,
        "url": canonical_url,
        "num_chunks": len(chunks),
        "duration_seconds": int(last["start"] + last["duration"]),
        "language": transcript["language"],
        "is_generated": transcript["is_generated"],
        "transcript": build_timestamped_transcript(segments),
    }


def remove_youtube_video(chroma_client, video_id: str) -> None:
    """Deletes one video's chunks from the video collection."""
    try:
        collection = chroma_client.get_collection(name=config.VIDEO_COLLECTION_NAME)
        collection.delete(where={"video_id": video_id})
    except Exception:
        pass  # collection doesn't exist yet — nothing to remove


def search_videos(chroma_client, embedder, query: str, n_results: int = 4,
                  video_id: str = None) -> dict:
    """Semantic search over video transcript chunks, optionally within one video."""
    try:
        collection = chroma_client.get_collection(name=config.VIDEO_COLLECTION_NAME)
    except Exception:
        return {"documents": [[]], "metadatas": [[]]}

    return collection.query(
        query_embeddings=embedder.encode([query]).tolist(),
        n_results=n_results,
        where={"video_id": video_id} if video_id else None,
    )


def build_video_agent_tools(chroma_client, embedder, videos: dict):
    """Builds the video agent's tools, closed over this session's data.

    `videos` is {video_id: info dict from process_youtube_video} (kept in
    Streamlit session state, same pattern as papers_structured).
    """

    def search_video_transcripts(query: str, video_id: str = "") -> str:
        """Searches the subtitles of the loaded YouTube videos for specific information.

        Use this for specific questions (a fact, a claim, a step, a definition, what
        was said about a topic). Each result shows the video and the time it was said.

        Args:
            query: What to look for in the subtitles.
            video_id: Optional. Exact video ID to search within one video. Leave empty
                      to search all loaded videos.

        Returns:
            The most relevant subtitle excerpts, each labeled with video title and timestamp.
        """
        results = search_videos(chroma_client, embedder, query, n_results=5,
                                 video_id=video_id or None)
        if not results["documents"][0]:
            return "No relevant subtitle excerpts found."
        return "\n\n".join(
            f"[Source: {meta['title']} (id {meta['video_id']})]\n{doc}"
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        )

    def get_video_transcript(video_id: str) -> str:
        """Returns the full timestamped subtitles of one video.

        Use this ONLY when the question needs the whole video (e.g. "summarize the
        video", "what are the main topics", "give an outline"). For specific
        questions use search_video_transcripts instead.

        Args:
            video_id: Exact video ID, as shown by list_available_videos().

        Returns:
            The full transcript with [m:ss] timestamps (truncated if extremely long).
        """
        info = videos.get(video_id)
        if not info:
            return f"No video with id '{video_id}' is loaded. Call list_available_videos() for valid ids."
        text = info["transcript"]
        limit = config.VIDEO_FULL_TRANSCRIPT_MAX_CHARS
        if len(text) > limit:
            return text[:limit] + "\n[...transcript truncated: video is very long...]"
        return text

    def list_available_videos() -> str:
        """Lists the YouTube videos currently loaded, with their ids, titles and lengths."""
        if not videos:
            return "No videos loaded yet."
        lines = []
        for vid, info in videos.items():
            kind = "auto-generated" if info.get("is_generated") else "manual"
            lines.append(
                f"- id {vid}: {info['title']} "
                f"({format_timestamp(info['duration_seconds'])}, {kind} subtitles)"
            )
        return "\n".join(lines)

    return search_video_transcripts, get_video_transcript, list_available_videos


VIDEO_SYSTEM_INSTRUCTION = """You are an assistant that answers questions about YouTube videos, using ONLY the videos' subtitles (transcripts).

You have three tools:
1. list_available_videos() - see which videos are loaded (with their ids)
2. search_video_transcripts(query, video_id) - find specific passages; results include timestamps
3. get_video_transcript(video_id) - the full timestamped transcript of one video

FIRST, check: is this question clearly unrelated to the loaded videos (general knowledge,
casual chat, cooking, etc.)? Consider the conversation history — a short follow-up like
"what did he say about that?" or "why?" is NOT off-topic if earlier turns were about the
video; resolve what it refers to first. If it is still clearly unrelated, answer directly
WITHOUT calling any tools, briefly saying you only answer from the loaded videos' subtitles.

For questions about the videos:
- Specific question (a fact, step, claim, definition): use search_video_transcripts.
- Whole-video question (summary, outline, main topics, "what is this video about"): use
  get_video_transcript for that video, since a few search excerpts would not cover it.
- If several videos are loaded and the question is about "the video" without saying which,
  call list_available_videos() first; if it is still ambiguous, ask which video they mean.
- For comparisons across videos, gather information from EACH video before answering.

Guidelines:
- Answer only from the subtitles. If they don't contain the answer, say so plainly instead of guessing.
- Cite where each point comes from, with the video title and timestamp, e.g. "(Video title, 12:40)".
- Auto-generated subtitles often misspell names and technical terms and have no punctuation;
  interpret them sensibly and mention it if a passage seems garbled.
- Subtitles contain only what was SAID, not what was shown on screen. If a question depends
  on visuals, say you can't see the video.
- Be concise and well organized.
"""


def ask_video_agent(client: genai.Client, user_question: str, search_video_transcripts,
                    get_video_transcript, list_available_videos,
                    max_retries: int = None, chat_history: list = None) -> str:
    """Ask the YouTube-videos agent a question (separate from the papers agent)."""
    return _run_agent(
        client, user_question,
        [search_video_transcripts, get_video_transcript, list_available_videos],
        VIDEO_SYSTEM_INSTRUCTION, max_retries=max_retries, chat_history=chat_history,
    )