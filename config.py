"""
Configuration constants for the Research Paper Assistant.
Keeping these separate from backend.py and app.py makes them easy to
tweak without touching logic or UI code.
"""

# ==============================================================================
# MODELS
# ==============================================================================

# Lightweight model for cheap, high-volume calls: section extraction, figure captioning
EXTRACTION_MODEL = "gemini-3.1-flash-lite"

# Stronger model for the agent — multi-step tool use and cross-paper reasoning
# benefit from more capability than flash-lite reliably provides. Falls back to
# EXTRACTION_MODEL automatically if this one is overloaded (see backend.ask_agent).
AGENT_MODEL = "gemini-3.6-flash"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ==============================================================================
# RATE LIMITING
# ==============================================================================

FIGURE_CAPTION_DELAY_SECONDS = 4  # stays safely under free-tier 15 req/min
RATE_LIMIT_RETRY_WAIT_SECONDS = 12  # short backoff — user is waiting live in chat
SERVER_OVERLOAD_RETRY_WAIT_SECONDS = 6
MAX_RETRIES = 2  # 2 tries per model is enough given we now fall back to a 2nd model

# Per-request time limits for the chat agent (seconds). The agent can be slow: it may
# read a whole video transcript and reason over it. If the main model exceeds its limit
# we switch to the faster fallback model rather than waiting again.
# If Gemini says "retry in N seconds" we wait that long — but never longer than this.
# (A daily quota would ask for hours; waiting for that is pointless, so we give up instead.)
MAX_RATE_LIMIT_WAIT_SECONDS = 60

AGENT_TIMEOUT_SECONDS = 120
FALLBACK_AGENT_TIMEOUT_SECONDS = 60


# ==============================================================================
# CHUNKING
# ==============================================================================

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# YouTube transcripts are one long stream of short caption lines, so they are
# grouped by size (not by section like papers). Each chunk keeps its start time.
VIDEO_CHUNK_CHARS = 900
VIDEO_PREFERRED_LANGUAGES = ["en"]  # falls back to any available language
VIDEO_FULL_TRANSCRIPT_MAX_CHARS = 120_000  # cap for "summarize the whole video" requests
MAX_EXTRACTION_CHARS = 15000  # truncation limit for structured extraction prompt


# ==============================================================================
# PATHS
# ==============================================================================

CHROMA_DB_PATH = "./chroma_db"
FIGURES_OUTPUT_DIR = "extracted_figures"
COLLECTION_NAME = "research_papers"
VIDEO_COLLECTION_NAME = "youtube_videos"  # separate from papers on purpose


# ==============================================================================
# UI TEXT
# ==============================================================================

APP_TITLE = "Research Paper Assistant"
APP_TAGLINE = "Turn dense papers into searchable knowledge, then explore the ideas in conversation."

WORKSPACE_TITLE = "Ask about your papers"
WORKSPACE_SUBTITLE = "Compare findings, unpack methods, or find limitations across the documents in your library."

EMPTY_STATE_TITLE = "Start a conversation"
EMPTY_STATE_SUBTITLE = "Ask a question about your papers to get started."

FOOTER_TEXT = "Powered by advanced AI to help you research smarter."

# --- Source modes (papers and YouTube videos are kept completely separate) ---
MODE_PAPERS = "📄 Research papers"
MODE_VIDEOS = "▶️ YouTube videos"

VIDEO_WORKSPACE_TITLE = "Ask about your videos"
VIDEO_WORKSPACE_SUBTITLE = (
    "Answers come only from the video's subtitles — what was said, not what was shown on screen."
)
VIDEO_EMPTY_STATE_SUBTITLE = "Ask a question about your video to get started."
VIDEO_URL_PLACEHOLDER = "https://www.youtube.com/watch?v=..."

EXTRACT_FEATURES = [
    "Text and tables",
    "Methods and results",
    "Figures and captions",
    "Searchable embeddings",
]

CHAT_EXAMPLES = [
    "Summarize the methodology of each paper.",
    "Compare the datasets used across all papers.",
    "What research gaps exist based on the limitations mentioned?",
    "What were the key results?",
]


# ==============================================================================
# COLORS (kept in sync with .streamlit/config.toml)
# ==============================================================================

COLOR_BG_PAGE = "#F7F7F5"
COLOR_BG_CARD = "#FFFFFF"
COLOR_TEXT_PRIMARY = "#171A1A"
COLOR_TEXT_SECONDARY = "#5F696E"
COLOR_TEXT_MUTED = "#8C9498"
COLOR_BORDER = "#E5E7E5"
COLOR_ACCENT = "#176B63"
COLOR_ACCENT_HOVER = "#105950"

COLOR_BG_PAGE_DARK = "#1A1A1A"
COLOR_BG_CARD_DARK = "#242424"
COLOR_TEXT_PRIMARY_DARK = "#F5F5F5"
COLOR_TEXT_SECONDARY_DARK = "#999999"
COLOR_BORDER_DARK = "#383838"
COLOR_ACCENT_DARK = "#2D9B8C"