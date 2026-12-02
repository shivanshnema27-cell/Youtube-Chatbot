import os
import re
from urllib.parse import urlparse, parse_qs

import streamlit as st
from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_cloudflare.embeddings import CloudflareWorkersAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ---------------------------- Page configuration ----------------------------
st.set_page_config(
    page_title="TubeMind | YouTube RAG",
    page_icon="▶️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------- Styling ----------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #080d18;
        --panel: #101827;
        --panel2: #151f31;
        --text: #edf3ff;
        --muted: #93a4bd;
        --line: rgba(148, 163, 184, .16);
        --cyan: #55e6d0;
        --blue: #7895ff;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(57, 119, 255, .16), transparent 35%),
            radial-gradient(ellipse at 90% 8%, rgba(46, 221, 194, .11), transparent 30%),
            var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: rgba(13, 21, 35, .96);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div { padding-top: 1.6rem; }
    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -.04em;
        color: var(--text);
    }
    .hero {
        padding: 1.7rem 1.8rem;
        border: 1px solid rgba(120, 149, 255, .25);
        border-radius: 24px;
        background: linear-gradient(120deg, rgba(33, 53, 91, .82), rgba(15, 32, 47, .78));
        box-shadow: 0 18px 60px rgba(0,0,0,.22);
        margin-bottom: 1.3rem;
    }
    .eyebrow {
        color: var(--cyan);
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 700;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.08;
        font-weight: 700;
        margin: .45rem 0 .55rem;
        color: #f6f8ff;
    }
    .hero-copy { color: #b8c7dd; font-size: 1rem; max-width: 720px; }
    .pill {
        display: inline-block;
        border: 1px solid rgba(85,230,208,.3);
        color: var(--cyan);
        background: rgba(85,230,208,.08);
        padding: .35rem .7rem;
        border-radius: 999px;
        font-size: .75rem;
        margin: .2rem .25rem .1rem 0;
    }
    .metric-card {
        background: linear-gradient(145deg, rgba(21,31,49,.95), rgba(13,22,36,.95));
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1rem 1.1rem;
        min-height: 105px;
    }
    .metric-label { color: var(--muted); font-size: .78rem; }
    .metric-value { color: var(--text); font: 700 1.55rem 'Space Grotesk'; margin-top: .25rem; }
    .section-label {
        color: #c9d6e9;
        font-size: .8rem;
        font-weight: 700;
        letter-spacing: .1em;
        text-transform: uppercase;
        margin: .6rem 0 .7rem;
    }
    .stTextInput input, .stTextArea textarea {
        background: #0d1726 !important;
        color: var(--text) !important;
        border: 1px solid rgba(148,163,184,.25) !important;
        border-radius: 12px !important;
    }
    .stButton > button, .stFormSubmitButton > button {
        border: 0;
        border-radius: 12px;
        font-weight: 700;
        color: #07131b;
        background: linear-gradient(100deg, var(--cyan), #91f2d9);
        padding: .65rem 1rem;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 25px rgba(85,230,208,.18);
        color: #07131b;
    }
    .stChatMessage {
        background: rgba(17, 27, 43, .82);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: .8rem 1rem;
    }
    [data-testid="stExpander"] {
        background: rgba(16,24,39,.72);
        border: 1px solid var(--line);
        border-radius: 14px;
    }
    .hint { color: var(--muted); font-size: .84rem; }
    .status-ok { color: var(--cyan); font-weight: 700; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------- Helper logic --------------------------------
def get_secret(name: str, default: str = "") -> str:
    """Read Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return value or os.getenv(name, default)


def extract_video_id(value: str) -> str:
    value = value.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    parsed = urlparse(value)
    host = parsed.netloc.lower().replace("www.", "")
    if host == "youtu.be":
        candidate = parsed.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "m.youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        else:
            parts = parsed.path.strip("/").split("/")
            candidate = parts[1] if len(parts) > 1 and parts[0] in {"embed", "shorts", "live"} else ""
    else:
        candidate = ""

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ValueError("Enter a valid YouTube URL or 11-character video ID.")
    return candidate


def get_transcript(video_id: str, languages: list[str]) -> str:
    api = YouTubeTranscriptApi()
    transcript = api.fetch(video_id=video_id, languages=languages)
    rows = transcript.to_raw_data()
    text = " ".join(
        row.get("text", "").replace("\n", " ").strip()
        for row in rows
        if row.get("text", "").strip()
    )
    if not text:
        raise ValueError("The transcript was empty.")
    return text


@st.cache_resource(show_spinner=False)
def build_rag_resources(transcript_text: str, account_id: str, cf_token: str, groq_key: str, model_name: str, chunk_size: int, chunk_overlap: int):
    # Include the credentials in the cache key so changed credentials rebuild resources.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    documents = splitter.create_documents([transcript_text])

    embeddings = CloudflareWorkersAIEmbeddings(
        account_id=account_id,
        api_token=cf_token,
        model_name="@cf/baai/bge-small-en-v1.5",
    )
    vector_store = FAISS.from_documents(documents, embeddings)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    llm = ChatGroq(
        model=model_name,
        groq_api_key=groq_key,
        temperature=0.2,
    )
    prompt = PromptTemplate(
        template=(
            "You are TubeMind, a precise assistant that answers questions about a YouTube video.\n"
            "Answer ONLY using the transcript context below. Do not invent facts.\n"
            "If the context does not contain the answer, say: "
            "\"I couldn't find that in this video's transcript.\"\n"
            "Be clear and helpful. Use bullets when they improve readability.\n\n"
            "TRANSCRIPT CONTEXT:\n{context}\n\n"
            "QUESTION: {question}\n\n"
            "ANSWER:"
        ),
        input_variables=["context", "question"],
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    )
    chain = parallel_chain | prompt | llm | StrOutputParser()
    return chain, retriever, len(documents)


def reset_chat():
    st.session_state.messages = []


# ------------------------------- Session state -------------------------------
for key, default in {
    "messages": [],
    "ready": False,
    "video_id": None,
    "transcript": None,
    "retriever": None,
    "chain": None,
    "chunk_count": 0,
    "video_title_note": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------------------------- Sidebar -----------------------------------
with st.sidebar:
    st.markdown("## ▶️ TubeMind")
    st.caption("Ask questions. Get answers grounded in video transcripts.")
    st.markdown("---")
    st.markdown('<div class="section-label">01 · Video source</div>', unsafe_allow_html=True)
    video_input = st.text_input(
        "YouTube URL or video ID",
        placeholder="https://youtube.com/watch?v=...",
        help="Paste a standard YouTube link, Shorts link, youtu.be link, or the 11-character video ID.",
    )

    caption_languages = {
        "English": "en",
        "Hindi": "hi",
        "Spanish": "es",
        "French": "fr",
        "German": "de",
        "Portuguese": "pt",
        "Arabic": "ar",
        "Bengali": "bn",
        "Tamil": "ta",
        "Telugu": "te",
        "Urdu": "ur",
        "Japanese": "ja",
        "Korean": "ko",
        "Chinese": "zh",
        "Indonesian": "id",
        "Russian": "ru",
    }
    selected_caption_language = st.selectbox(
        "Choose your caption language",
        options=list(caption_languages.keys()),
        index=0,
        help="The video must have captions available in the selected language.",
    )
    caption_language_code = caption_languages[selected_caption_language]

    st.markdown('<div class="section-label">02 · Retrieval settings</div>', unsafe_allow_html=True)
    chunk_size = st.slider("Chunk size", min_value=400, max_value=1800, value=1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", min_value=0, max_value=400, value=200, step=50)
    st.markdown('<div class="section-label">03 · Model</div>', unsafe_allow_html=True)
    groq_model = st.selectbox(
        "Groq chat model",
        ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"],
        index=0,
    )
    st.markdown("---")
    cf_configured = bool(get_secret("CF_ACCOUNT_ID") and get_secret("CF_AI_API_TOKEN"))
    groq_configured = bool(get_secret("GROQ_API_KEY"))
    st.markdown("**Connection status**")
    st.markdown(
        f'<span class="{"status-ok" if cf_configured else "hint"}">● Cloudflare {"configured" if cf_configured else "credentials missing"}</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<span class="{"status-ok" if groq_configured else "hint"}">● Groq {"configured" if groq_configured else "API key missing"}</span>',
        unsafe_allow_html=True,
    )
    st.caption("Credentials are read from your .env file or Streamlit secrets.")
    if st.button("＋  New conversation", use_container_width=True):
        reset_chat()
        st.rerun()

# ----------------------------------- Header -----------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Your video, now searchable</div>
        <div class="hero-title">Turn hours of video into<br>answers in seconds.</div>
        <div class="hero-copy">
            Drop in a YouTube video, build a transcript-powered knowledge base,
            and chat with the content. Every answer is grounded in retrieved transcript context.
        </div>
        <div style="margin-top:1rem">
            <span class="pill">YouTube Transcript</span>
            <span class="pill">Cloudflare BGE Embeddings</span>
            <span class="pill">FAISS Retrieval</span>
            <span class="pill">Groq LLM</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------- Ingest ------------------------------------
left, right = st.columns([1.55, 1], gap="large")
with left:
    st.markdown("### Build your video knowledge base")
    st.write("Paste a YouTube link in the sidebar, then prepare the transcript for semantic search.")
    ingest_clicked = st.button("⚡  Fetch transcript & build knowledge base", type="primary", use_container_width=True)

with right:
    st.markdown("### How it works")
    st.markdown(
        '<div class="hint">① Fetch captions &nbsp; → &nbsp; ② Split into chunks<br>'
        '③ Create embeddings &nbsp; → &nbsp; ④ Retrieve relevant context<br>'
        '⑤ Generate a grounded answer</div>',
        unsafe_allow_html=True,
    )

if ingest_clicked:
    try:
        if not video_input.strip():
            st.error("Add a YouTube URL or video ID in the sidebar first.")
            st.stop()

        cf_account_id = get_secret("CF_ACCOUNT_ID")
        cf_api_token = get_secret("CF_AI_API_TOKEN")
        groq_api_key = get_secret("GROQ_API_KEY")

        missing = []
        if not cf_account_id:
            missing.append("CF_ACCOUNT_ID")
        if not cf_api_token:
            missing.append("CF_AI_API_TOKEN")
        if not groq_api_key:
            missing.append("GROQ_API_KEY")
        if missing:
            st.error("Missing credentials: " + ", ".join(missing) + ". Add them to your .env file.")
            st.stop()

        with st.status("Preparing your video knowledge base…", expanded=True) as status:
            st.write("Validating YouTube link…")
            current_video_id = extract_video_id(video_input)
            st.write(f"Fetching {selected_caption_language} transcript…")
            transcript_text = get_transcript(current_video_id, [caption_language_code])
            st.write(f"Transcript received · {len(transcript_text):,} characters")
            st.write("Splitting transcript and creating Cloudflare embeddings…")
            chain, retriever, chunk_count = build_rag_resources(
                transcript_text,
                cf_account_id,
                cf_api_token,
                groq_api_key,
                groq_model,
                chunk_size,
                min(chunk_overlap, chunk_size - 1),
            )
            st.session_state.video_id = current_video_id
            st.session_state.transcript = transcript_text
            st.session_state.chain = chain
            st.session_state.retriever = retriever
            st.session_state.chunk_count = chunk_count
            st.session_state.ready = True
            st.session_state.messages = []
            status.update(label="Your video is ready to chat with!", state="complete", expanded=False)
        st.success("Knowledge base built successfully.")
    except (TranscriptsDisabled, NoTranscriptFound):
        st.error(f"No {selected_caption_language} transcript was found for this video. Try another caption language or a video with captions enabled.")
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Something went wrong while preparing the video: {exc}")

# --------------------------------- Dashboard ----------------------------------
if st.session_state.ready:
    st.markdown("### Knowledge base overview")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Transcript length</div>'
            f'<div class="metric-value">{len(st.session_state.transcript):,}</div>'
            '<div class="metric-label">characters</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Indexed chunks</div>'
            f'<div class="metric-value">{st.session_state.chunk_count}</div>'
            '<div class="metric-label">searchable segments</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Embedding model</div>'
            '<div class="metric-value" style="font-size:1.08rem">BGE Small</div>'
            '<div class="metric-label">Cloudflare Workers AI</div></div>',
            unsafe_allow_html=True,
        )
    st.caption(f"Active video ID: `{st.session_state.video_id}`")

    st.markdown("---")
    st.markdown("### Chat with your video")
    st.caption("Ask about key ideas, explanations, examples, steps, or specific details from the transcript.")

    # Render existing conversation.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("View retrieved transcript context"):
                    for index, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Passage {index}**")
                        st.write(source)

    user_question = st.chat_input("Ask a question about this video…")
    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript and composing an answer…"):
                try:
                    answer = st.session_state.chain.invoke(user_question)
                    docs = st.session_state.retriever.invoke(user_question)
                    source_texts = [doc.page_content for doc in docs]
                    st.markdown(answer)
                    with st.expander("View retrieved transcript context"):
                        for index, source in enumerate(source_texts, 1):
                            st.markdown(f"**Passage {index}**")
                            st.write(source)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": source_texts}
                    )
                except Exception as exc:
                    error_text = f"Could not generate an answer: {exc}"
                    st.error(error_text)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_text}
                    )
else:
    st.markdown("---")
    st.markdown("### Your workspace is waiting")
    st.info("Add a YouTube video in the sidebar and build the knowledge base to start asking questions.")
    sample_questions = [
        "Summarize the main points of this video",
        "Explain the most important concept",
        "What examples does the speaker give?",
    ]
    cols = st.columns(3)
    for col, question in zip(cols, sample_questions):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">TRY ASKING</div>'
                f'<div style="color:#edf3ff;font-weight:600;margin-top:.5rem">{question}</div></div>',
                unsafe_allow_html=True,
            )

st.markdown(
    '<div style="text-align:center;color:#71829b;font-size:.75rem;padding:2rem 0 1rem">'
    'TUBEMIND · Transcript-grounded answers · Built with Streamlit, LangChain & FAISS'
    '</div>',
    unsafe_allow_html=True,
)
