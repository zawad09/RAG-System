"""
Research Paper Assistant — Streamlit app (clean/native version).

Run locally with:  streamlit run app.py

Two separate modes, switched from the sidebar:
  • Research papers  — upload PDFs, ask questions answered from the papers
  • YouTube videos   — paste a link, ask questions answered from the subtitles

The modes never mix: each has its own vector collection, its own agent, and its
own chat history.

Design principle: let the theme in .streamlit/config.toml do the styling.
No custom CSS overrides of internal component internals — if native
Streamlit components don't do something, we work around it with layout,
not CSS hacks.
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

import backend
import config

load_dotenv()

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# SESSION STATE
# ==============================================================================

def init_session_state():
    defaults = {
        # --- research papers mode ---
        "papers_structured": {},
        "chat_history": [],           # list of {"role": "user"/"assistant", "content": str}
        "processed_signature": None,  # tuple of (filename, size) pairs, to skip reprocessing
        # --- YouTube videos mode ---
        "videos": {},                 # {video_id: info dict from backend.process_youtube_video}
        "video_chat_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ==============================================================================
# BACKEND SINGLETONS (cached across reruns within a session)
# ==============================================================================

@st.cache_resource(show_spinner=False)
def get_gemini_client():
    api_key = os.environ.get("GOOGLE_API_KEY")
    return backend.get_client(api_key)


@st.cache_resource(show_spinner=False)
def get_embedder_cached():
    return backend.get_embedder()


@st.cache_resource(show_spinner=False)
def get_chroma_client_cached():
    return backend.get_chroma_client()


try:
    gemini_client = get_gemini_client()
except ValueError as e:
    st.error(str(e))
    st.stop()

embedder = get_embedder_cached()
chroma_client = get_chroma_client_cached()


# ==============================================================================
# HELPERS
# ==============================================================================

def files_signature(files):
    if not files:
        return None
    return tuple(sorted((f.name, f.size) for f in files))


def short(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ==============================================================================
# SIDEBAR — native components only
# ==============================================================================

process_clicked = False
uploaded_files = None

with st.sidebar:
    st.title(f"📄 {config.APP_TITLE}")
    st.caption(config.APP_TAGLINE)

    mode = st.radio(
        "Source",
        [config.MODE_PAPERS, config.MODE_VIDEOS],
        key="mode",
        horizontal=False,
    )
    st.divider()

    # ---------------------------------------------------------------- papers
    if mode == config.MODE_PAPERS:
        st.subheader("Library")
        uploaded_files = st.file_uploader(
            "Add PDF papers",
            type=["pdf"],
            accept_multiple_files=True,
        )

        st.subheader("Process")
        process_clicked = st.button(
            "▶  Process papers",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )
        status_box = st.empty()
        if not st.session_state.papers_structured:
            status_box.caption("Upload papers to begin.")

        st.divider()
        st.subheader("The assistant extracts")
        for item in config.EXTRACT_FEATURES:
            st.markdown(f"- {item}")

    # ---------------------------------------------------------------- videos
    else:
        st.subheader("Add a video")
        with st.form("add_video_form", clear_on_submit=False, border=False):
            video_url = st.text_input(
                "YouTube link",
                placeholder=config.VIDEO_URL_PLACEHOLDER,
                label_visibility="collapsed",
            )
            add_clicked = st.form_submit_button(
                "＋  Add video", type="primary", use_container_width=True
            )
        video_status = st.empty()

        if add_clicked:
            if not video_url.strip():
                video_status.warning("Paste a YouTube link first.")
            else:
                try:
                    with st.spinner("Fetching subtitles..."):
                        info = backend.process_youtube_video(chroma_client, embedder, video_url)
                    already = info["video_id"] in st.session_state.videos
                    st.session_state.videos[info["video_id"]] = info
                    video_status.success(
                        f"{'Updated' if already else 'Added'}: {short(info['title'], 50)}. "
                        "You can now ask questions."
                    )
                except (ValueError, backend.TranscriptUnavailableError) as e:
                    video_status.error(str(e))
                except Exception as e:
                    video_status.error(f"Something went wrong while adding the video: {e}")

        st.subheader("Loaded videos")
        if not st.session_state.videos:
            st.caption("No videos yet. Paste a link above to begin.")
        for vid, info in list(st.session_state.videos.items()):
            text_col, remove_col = st.columns([5, 1])
            with text_col:
                st.markdown(f"[{short(info['title'], 45)}]({info['url']})")
                kind = "auto-generated" if info.get("is_generated") else "manual"
                lang = f"{info['language']} · " if info.get("language") else ""
                st.caption(
                    f"{backend.format_timestamp(info['duration_seconds'])} · {lang}{kind} subtitles"
                )
            with remove_col:
                if st.button("✕", key=f"remove_{vid}", help="Remove this video"):
                    backend.remove_youtube_video(chroma_client, vid)
                    del st.session_state.videos[vid]
                    st.rerun()

        st.divider()
        st.caption(
            "Answers use only the subtitles, so they reflect what is *said* in the video. "
            "Videos without captions can't be used."
        )


# ==============================================================================
# PAPER PROCESSING
# ==============================================================================

if process_clicked and uploaded_files:
    signature = files_signature(uploaded_files)

    if signature == st.session_state.processed_signature:
        status_box.caption("These papers are already processed.")
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            saved_paths = []
            for f in uploaded_files:
                path = os.path.join(tmpdir, f.name)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                saved_paths.append(path)

            progress_bar = st.sidebar.progress(0, text="Starting...")

            def on_progress(fraction, message):
                progress_bar.progress(min(fraction, 1.0), text=message)

            try:
                papers_structured, status = backend.process_uploaded_papers(
                    gemini_client, chroma_client, embedder, saved_paths,
                    progress_callback=on_progress,
                )
                st.session_state.papers_structured = papers_structured
                st.session_state.processed_signature = signature
                progress_bar.empty()
                st.sidebar.success(f"{status} You can now ask questions.")
            except Exception as e:
                progress_bar.empty()
                st.sidebar.error(f"Error processing files: {e}")


# ==============================================================================
# MAIN WORKSPACE — native components only
# ==============================================================================

if mode == config.MODE_PAPERS:
    history_key = "chat_history"
    ready = bool(st.session_state.papers_structured)
    header, subtitle = f"💬 {config.WORKSPACE_TITLE}", config.WORKSPACE_SUBTITLE
    empty_subtitle = config.EMPTY_STATE_SUBTITLE
    not_ready_hint = "Upload and process papers in the sidebar before asking questions."
    input_placeholder = "Ask about your papers..."
else:
    history_key = "video_chat_history"
    ready = bool(st.session_state.videos)
    header, subtitle = f"🎬 {config.VIDEO_WORKSPACE_TITLE}", config.VIDEO_WORKSPACE_SUBTITLE
    empty_subtitle = config.VIDEO_EMPTY_STATE_SUBTITLE
    not_ready_hint = "Add a YouTube video in the sidebar before asking questions."
    input_placeholder = "Ask about your video..."

history = st.session_state[history_key]

st.header(header)
st.caption(subtitle)

chat_container = st.container(height=620, border=True)

with chat_container:
    if not history:
        st.info(f"**{config.EMPTY_STATE_TITLE}**\n\n{empty_subtitle}")
    else:
        for msg in history:
            if msg["role"] == "user":
                spacer, bubble = st.columns([1, 3])
                with bubble:
                    with st.chat_message("user"):
                        st.markdown(msg["content"])
            else:
                bubble, spacer = st.columns([3, 1])
                with bubble:
                    with st.chat_message("assistant"):
                        st.markdown(msg["content"])

if not ready:
    st.caption(not_ready_hint)

user_message = st.chat_input(input_placeholder, disabled=not ready)

if user_message:
    # History up to (but not including) the message just asked — that one
    # gets passed separately as the current question.
    prior_history = list(history)
    history.append({"role": "user", "content": user_message})

    with st.spinner("Thinking..."):
        try:
            if mode == config.MODE_PAPERS:
                search_papers_tool, list_available_papers = backend.build_agent_tools(
                    chroma_client, embedder, st.session_state.papers_structured
                )
                answer = backend.ask_agent(
                    gemini_client, user_message, search_papers_tool, list_available_papers,
                    chat_history=prior_history,
                )
            else:
                search_t, transcript_t, list_t = backend.build_video_agent_tools(
                    chroma_client, embedder, st.session_state.videos
                )
                answer = backend.ask_video_agent(
                    gemini_client, user_message, search_t, transcript_t, list_t,
                    chat_history=prior_history,
                )
        except Exception as e:
            answer = f"Error: {e}"

    history.append({"role": "assistant", "content": answer})
    st.rerun()

st.caption(config.FOOTER_TEXT)
