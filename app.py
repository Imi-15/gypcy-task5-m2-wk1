import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Lato:wght@300;400;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Lato', sans-serif;
    }

    .stApp {
        background-color: #0a0a0a;
        background-image:
            radial-gradient(ellipse at 10% 20%, rgba(220,38,38,0.12) 0%, transparent 50%),
            radial-gradient(ellipse at 90% 80%, rgba(220,38,38,0.08) 0%, transparent 50%);
    }

    .hero {
        text-align: center;
        padding: 3rem 0 2rem 0;
        border-bottom: 1px solid rgba(220,38,38,0.25);
        margin-bottom: 2rem;
    }
    .hero h1 {
        font-family: 'Bebas Neue', cursive;
        font-size: 5rem;
        letter-spacing: 0.12em;
        color: #dc2626;
        margin: 0;
        line-height: 1;
        text-shadow: 0 0 40px rgba(220,38,38,0.4);
    }
    .hero .tagline {
        color: #6b7280;
        font-size: 0.95rem;
        letter-spacing: 0.25em;
        text-transform: uppercase;
        margin-top: 0.5rem;
    }

    /* Stats bar */
    .stats-bar {
        display: flex;
        justify-content: center;
        gap: 3rem;
        padding: 1rem 0 2rem 0;
    }
    .stat-item { text-align: center; }
    .stat-value {
        font-family: 'Bebas Neue', cursive;
        font-size: 2rem;
        color: #dc2626;
        line-height: 1;
    }
    .stat-label {
        font-size: 0.7rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #4b5563;
        margin-top: 2px;
    }

    /* Search area */
    .stSelectbox > div > div {
        background: #111 !important;
        border: 1px solid #2a2a2a !important;
        border-radius: 4px !important;
        color: #e5e7eb !important;
    }
    .stSelectbox label {
        color: #6b7280 !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
    }

    /* Recommendation cards */
    .rec-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 12px;
        margin-top: 1.5rem;
    }
    .rec-card {
        background: #111;
        border: 1px solid #1f1f1f;
        border-radius: 6px;
        padding: 1.2rem 1rem;
        text-align: center;
        transition: border-color 0.2s, transform 0.2s;
        position: relative;
        overflow: hidden;
    }
    .rec-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, #dc2626, transparent);
        opacity: 0;
        transition: opacity 0.2s;
    }
    .rec-card:hover { border-color: #dc2626; transform: translateY(-3px); }
    .rec-card:hover::before { opacity: 1; }
    .rec-card .rank {
        font-family: 'Bebas Neue', cursive;
        font-size: 2.5rem;
        color: #1f1f1f;
        line-height: 1;
        margin-bottom: 0.5rem;
    }
    .rec-card .movie-title {
        font-size: 0.9rem;
        font-weight: 700;
        color: #e5e7eb;
        line-height: 1.3;
    }
    .rec-card .match-label {
        font-size: 0.65rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #dc2626;
        margin-top: 0.6rem;
    }

    /* Section title */
    .section-title {
        font-family: 'Bebas Neue', cursive;
        font-size: 1.4rem;
        letter-spacing: 0.15em;
        color: #374151;
        margin-bottom: 0.3rem;
    }
    .section-title span { color: #dc2626; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0d0d0d;
        border-right: 1px solid #1a1a1a;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li { color: #6b7280; font-size: 0.88rem; }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #111;
        border: 1px dashed #2a2a2a;
        border-radius: 6px;
    }

    /* Button */
    .stButton > button {
        background: #dc2626;
        color: white;
        border: none;
        border-radius: 4px;
        font-family: 'Bebas Neue', cursive;
        font-size: 1.1rem;
        letter-spacing: 0.12em;
        padding: 0.6rem 2.5rem;
        width: 100%;
        transition: background 0.2s;
    }
    .stButton > button:hover { background: #b91c1c; }

    /* DataFrame */
    [data-testid="stDataFrame"] { background: #111; }

    /* Info / warning */
    .stAlert { background: #111 !important; border: 1px solid #1f1f1f !important; }

    div[data-testid="stMarkdownContainer"] p { color: #9ca3af; }

    /* Spinner text */
    .stSpinner > div { color: #dc2626 !important; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: #0a0a0a; }
    ::-webkit-scrollbar-thumb { background: #dc2626; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# ── NLTK Downloads ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def download_nltk():
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)

download_nltk()


# ── Text preprocessing ────────────────────────────────────────────────────────
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess_tags(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = text.split()
    tokens = [ps.stem(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)


# ── Load & process dataset ────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_and_process(file_bytes: bytes) -> tuple[pd.DataFrame, any]:
    """Load CSV, build tags, fit TF-IDF, compute similarity matrix."""
    import io
    df = pd.read_csv(io.BytesIO(file_bytes))

    # Column aliasing — handle common naming variations
    if "genre" not in df.columns and "genre_ids" in df.columns:
        df.rename(columns={"genre_ids": "genre"}, inplace=True)
    if "overview" not in df.columns and "description" in df.columns:
        df.rename(columns={"description": "overview"}, inplace=True)

    for col in ["title", "genre", "overview"]:
        if col in df.columns:
            df[col] = df[col].fillna("")
        else:
            df[col] = ""

    df["tags"] = df["genre"] + " " + df["overview"]
    df["tags"] = df["tags"].apply(preprocess_tags)

    tfidf = TfidfVectorizer(max_features=5000)
    vector = tfidf.fit_transform(df["tags"]).toarray()
    similarity = cosine_similarity(vector)

    return df, similarity


def recommend(movie: str, df: pd.DataFrame, similarity) -> list[str]:
    """Return top-5 similar movies (excluding the queried movie itself)."""
    matches = df[df["title"].str.lower() == movie.lower()].index
    if len(matches) == 0:
        return []
    idx = matches[0]
    distances = similarity[idx]
    ranked = sorted(enumerate(distances), key=lambda x: x[1], reverse=True)[1:6]
    return [df.iloc[i].title for i, _ in ranked]


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>CineMatch</h1>
    <div class="tagline">Content-Based Movie Recommendation Engine</div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎬 About")
    st.markdown("""
Uses **TF-IDF vectorisation** + **cosine similarity** on combined genre and overview tags to find the 5 most content-similar movies.

**Steps:**
1. Upload your `top_rated_movies.csv`
2. Pick a movie from the dropdown
3. Hit **Find Matches**

**Required CSV columns:**
- `title`
- `genre` (or `genre_ids`)
- `overview` (or `description`)
""")
    st.markdown("---")
    st.markdown("### 📂 Dataset")
    uploaded_file = st.file_uploader(
        "Upload top_rated_movies.csv",
        type=["csv"],
        label_visibility="collapsed",
    )
    if uploaded_file:
        st.success(f"✅ {uploaded_file.name}")

# ── Main content ──────────────────────────────────────────────────────────────
if not uploaded_file:
    st.markdown("""
    <div style="text-align:center; padding: 5rem 0; color: #374151;">
        <div style="font-family:'Bebas Neue',cursive; font-size:3rem; letter-spacing:0.1em;">
            Upload your CSV to begin
        </div>
        <div style="font-size:0.9rem; margin-top:0.5rem; letter-spacing:0.1em; text-transform:uppercase;">
            Use the sidebar →
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Loading and processing dataset..."):
    try:
        file_bytes = uploaded_file.read()
        movies_df, similarity = load_and_process(file_bytes)
    except Exception as e:
        st.error(f"❌ Failed to load dataset: {e}")
        st.stop()

# ── Stats bar ─────────────────────────────────────────────────────────────────
n_movies = len(movies_df)
has_genre = (movies_df["genre"] != "").sum()
has_overview = (movies_df["overview"] != "").sum()

st.markdown(f"""
<div class="stats-bar">
    <div class="stat-item">
        <div class="stat-value">{n_movies:,}</div>
        <div class="stat-label">Movies Loaded</div>
    </div>
    <div class="stat-item">
        <div class="stat-value">{has_genre:,}</div>
        <div class="stat-label">With Genre</div>
    </div>
    <div class="stat-item">
        <div class="stat-value">{has_overview:,}</div>
        <div class="stat-label">With Overview</div>
    </div>
    <div class="stat-item">
        <div class="stat-value">5K</div>
        <div class="stat-label">TF-IDF Features</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Movie picker ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">SELECT A <span>MOVIE</span></div>', unsafe_allow_html=True)

movie_titles = sorted(movies_df["title"].unique().tolist())
selected_movie = st.selectbox(
    "Movie",
    options=[""] + movie_titles,
    format_func=lambda x: "— Choose a title —" if x == "" else x,
    label_visibility="collapsed",
)

# Manual search fallback
st.caption("Or type a title manually if it's not in the list:")
manual_input = st.text_input(
    "Manual title",
    placeholder="e.g. The Godfather",
    label_visibility="collapsed",
)

query_title = manual_input.strip() if manual_input.strip() else selected_movie

_, btn_col, _ = st.columns([2, 1, 2])
with btn_col:
    find_btn = st.button("🎯  Find Matches", use_container_width=True)

# ── Recommendations ───────────────────────────────────────────────────────────
if find_btn:
    if not query_title:
        st.warning("Please select or type a movie title first.")
    else:
        with st.spinner(f'Finding movies similar to "{query_title}"...'):
            recs = recommend(query_title, movies_df, similarity)

        st.markdown("---")
        if not recs:
            st.error(f'❌ **"{query_title}"** was not found in the dataset. Check the title and try again.')
        else:
            st.markdown(
                f'<div class="section-title">BECAUSE YOU LIKED <span>"{query_title.upper()}"</span></div>',
                unsafe_allow_html=True,
            )

            cards_html = '<div class="rec-grid">'
            for rank, title in enumerate(recs, 1):
                cards_html += f"""
                <div class="rec-card">
                    <div class="rank">0{rank}</div>
                    <div class="movie-title">{title}</div>
                    <div class="match-label">● Similar Match</div>
                </div>"""
            cards_html += "</div>"
            st.markdown(cards_html, unsafe_allow_html=True)

# ── Dataset preview ───────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("🗂  Preview dataset (title + processed tags)"):
    st.dataframe(
        movies_df[["title", "tags"]].head(20),
        use_container_width=True,
        hide_index=True,
    )
