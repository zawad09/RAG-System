# Research Paper Assistant

An agentic RAG app for reading research papers. Upload PDFs and ask questions across them — comparisons, research gaps, results from tables, what a figure shows — and get answers with citations. A second mode answers questions from a YouTube video's subtitles.

<!-- Add a screenshot here: ![App screenshot](docs/screenshot.png) -->

## Features

**Research papers mode**
- Extracts **text, tables and figures** from PDFs (PyMuPDF, pdfplumber).
- Uses Gemini to structure each paper into **methodology, dataset, experimental setup, results and limitations**.
- Captions figures with Gemini vision (logos and decorative images are filtered out), and turns tables into searchable text, so numbers that live in tables can be found.
- Stores everything in a local **ChromaDB** vector database with metadata (paper, section), using free local embeddings (`all-MiniLM-L6-v2`).
- An **agent** decides when to search, which paper or section to look in, and searches each paper separately for comparisons. Answers cite the paper and section.
- Remembers the conversation, so follow-ups like "what is the flow?" make sense.

**YouTube mode** (kept completely separate from papers)
- Paste a link; the app fetches the video's subtitles and splits them into timestamped chunks.
- Answers cite the video and timestamp. For "summarize this video" questions the agent reads the full transcript instead of a few search hits.
- Own vector collection, own chat history and own agent, so the two modes never mix.

**Reliability**
- Retries with backoff, and automatic fallback to a lighter model when the main one is overloaded, rate-limited or too slow.
- Waits the delay Google suggests on rate limits, and says whether the per-minute or daily quota was hit.
- Failures are printed to the terminal (lines starting with `[rpa]`) instead of being hidden.

## How it works

```
PDF ─► text / tables / figures ─► Gemini: structure + caption ─► chunks + metadata
                                                                      │
                                              local embeddings ─► ChromaDB
                                                                      │
question ─► agent (Gemini + tools) ─► search_papers / list_papers ─► cited answer

YouTube link ─► subtitles ─► timestamped chunks ─► ChromaDB (separate collection) ─► video agent
```

## Tech stack

Python · Streamlit · Google Gemini (`google-genai`) · ChromaDB · sentence-transformers · PyMuPDF · pdfplumber · youtube-transcript-api · LangChain text splitters

## Getting started

You need Python 3.10+ and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/api-keys).

```bash
git clone https://github.com/zawad09/RAG-System.git
cd RAG-System

python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)

pip install -r requirements.txt

copy .env.example .env         # macOS/Linux: cp .env.example .env
# open .env and paste your key:  GOOGLE_API_KEY=your_key_here

streamlit run app.py
```

The first run downloads the embedding model (~90 MB).

**Using it:** pick a source in the sidebar. For papers, upload PDFs and click **Process papers**. For video, paste a YouTube link and click **Add video**. Then ask questions.

## Project structure

```
app.py                  Streamlit UI (sidebar, chat, session state)
backend.py              PDF processing, extraction, chunking, search, agents, error handling
config.py               Models, timeouts, chunk sizes, UI text
requirements.txt
.env.example            Template for your API key (the real .env is git-ignored)
.streamlit/config.toml  Theme
Research_Paper_Assistant_Clean.ipynb   Original Colab prototype of the pipeline
tests/                  Offline tests (no API key needed)
```

Models and limits are set in `config.py`: a lighter model for extraction and captioning, a stronger one for the agent, with the lighter one as fallback.

## Tests

The tests run offline. They stub the network and the embedding model, but use the real Gemini SDK, Streamlit and ChromaDB.

```bash
python tests/test_diagnostics.py
python tests/test_retry_and_timeouts.py
python tests/test_agent_tool_loop.py
python tests/smoke_app.py
```

## Limitations

This is a working prototype, not a production system.

- **Free-tier limits.** Gemini's free tier limits requests per minute and per day. A comparison across papers takes several requests, and captioning many figures uses up the per-minute allowance, so you may need to wait a minute after processing.
- **Papers are not kept between sessions.** The list of loaded papers and videos lives in the session, so you re-upload after restarting. (Chroma data stays on disk, but the app needs the session list.)
- **Only the first ~15,000 characters of each paper** are sent for section extraction, so details late in a long paper can be missed.
- **Table and figure quality varies.** Tables with math notation can extract badly. Figures are searched through text captions, not by visual similarity.
- **YouTube needs subtitles.** Videos without captions can't be used, answers reflect only what was *said* (not what was shown), and YouTube often blocks subtitle requests from cloud servers, so this works best run locally.
- **No authentication, monitoring or multi-user support.**

## Author

Built by [zawad09](https://github.com/zawad09), with AI assistance for planning, coding and debugging.
