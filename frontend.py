# frontend.py
# Run with: streamlit run frontend.py
# Place in the same folder as data.txt

import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f0f0f; color: #f0ead8; }
    [data-testid="stSidebar"] { background-color: #1a1a17; border-right: 1px solid #2a2a22; }
    h1, h2, h3 { color: #c9a84c !important; font-family: Georgia, serif; }
    h1 { letter-spacing: 0.06em; }

    .movie-card {
        background: #1a1a17; border: 1px solid #2e2e26;
        border-radius: 4px; padding: 1rem 1.1rem; margin-bottom: 0.75rem;
    }
    .movie-card:hover { border-color: #c9a84c; }
    .movie-title  { color: #f0ead8; font-size: 1.05rem; font-weight: 700; font-family: Georgia, serif; margin-bottom: 0.25rem; }
    .movie-meta   { color: #6a6455; font-size: 0.78rem; margin-bottom: 0.4rem; }
    .movie-reason { color: #c9a84c; font-size: 0.82rem; font-style: italic; border-left: 2px solid #c9a84c; padding-left: 0.6rem; margin-top: 0.5rem; }
    .score-badge  { background: rgba(201,168,76,0.12); color: #c9a84c; padding: 0.1rem 0.5rem; border-radius: 2px; font-size: 0.72rem; margin-right: 0.4rem; }
    .genre-tag    { background: #232320; color: #6a6455; padding: 0.1rem 0.45rem; border-radius: 2px; font-size: 0.7rem; margin-right: 0.3rem; }
    .rank-badge   { background: #c9a84c; color: #0f0f0f; padding: 0.15rem 0.55rem; border-radius: 2px; font-size: 0.78rem; font-weight: 700; margin-right: 0.5rem; }

    .bubble-user { background:#232320; border:1px solid #2e2e26; border-radius:4px; padding:0.5rem 0.85rem; margin:0.4rem 0; font-size:0.88rem; }
    .bubble-ai   { border-left:2px solid #c9a84c; padding:0.4rem 0.75rem; margin:0.4rem 0; font-size:0.88rem; color:#d9d0b8; }

    .stTextInput > div > div > input {
        background: #1a1a17 !important; color: #f0ead8 !important;
        border: 1px solid #2e2e26 !important; border-radius: 0 !important;
    }
    .stButton > button {
        background: #c9a84c !important; color: #0f0f0f !important;
        border: none !important; border-radius: 0 !important;
        font-weight: 700 !important; letter-spacing: 0.08em !important;
        width: 100% !important;
    }
    .stButton > button:hover { background: #e8c96a !important; }
    .stSelectbox > div > div { background: #1a1a17 !important; color: #f0ead8 !important; border-color: #2e2e26 !important; }
    .stSlider > div { color: #c9a84c !important; }
    hr { border-color: #2e2e26; }
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Load & cache everything ────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    with open("data.txt", "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    movies, contexts = [], []
    for line in lines:
        parts = line.split("|")
        if len(parts) >= 3:
            movies.append({
                "name":   parts[0].strip(),
                "genres": [g.strip().lower() for g in parts[1].split(",")],
                "desc":   parts[2].strip(),
                "rating": parts[3].strip() if len(parts) > 3 else "N/A",
                "cast":   parts[4].strip() if len(parts) > 4 else "N/A",
                "year":   parts[5].strip() if len(parts) > 5 else "N/A",
            })
            contexts.append(line.strip())

    emb_model  = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = emb_model.encode(contexts, convert_to_numpy=True)
    dim        = embeddings.shape[1]
    index      = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    llm       = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

    return movies, contexts, emb_model, embeddings, index, tokenizer, llm


# ── Retrieval — always returns max TOP_K results ───────────────────────────────
TOP_K = 5

def retrieve(query, movies, embeddings, index, emb_model,
             genre_filter=None, year_min=None, year_max=None, rating_min=None):

    query_lower = query.lower()

    # Step 1: keyword / genre match
    filtered = [(i, m) for i, m in enumerate(movies)
                if query_lower in m["genres"] or query_lower in m["desc"].lower()]

    # Step 2: pad with semantic FAISS results if needed
    if len(filtered) < TOP_K:
        q_emb  = emb_model.encode([query], convert_to_numpy=True)
        _, ids = index.search(q_emb, len(movies))
        seen   = {i for i, _ in filtered}
        for idx in ids[0]:
            if idx not in seen:
                filtered.append((int(idx), movies[int(idx)]))
                seen.add(idx)

    # Step 3: apply sidebar filters
    def passes(m):
        if genre_filter and genre_filter.lower() not in m["genres"]:
            return False
        try:
            if year_min and int(m["year"]) < year_min: return False
            if year_max and int(m["year"]) > year_max: return False
        except ValueError:
            pass
        try:
            if rating_min and float(m["rating"]) < rating_min: return False
        except ValueError:
            pass
        return True

    filtered = [(i, m) for i, m in filtered if passes(m)]

    # Step 4: cosine re-rank
    q_emb  = emb_model.encode([query], convert_to_numpy=True)
    q_norm = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    scored = []
    for i, m in filtered:
        m_emb  = embeddings[i].reshape(1, -1)
        m_norm = m_emb / np.linalg.norm(m_emb, axis=1, keepdims=True)
        scored.append((float(np.dot(q_norm, m_norm.T)[0][0]), m))

    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:TOP_K]   # hard cap — never more than 5


def summarize(movie, query, tokenizer, llm):
    prompt = (
        f"Recommend this movie based on the user query '{query}'.\n"
        f"Movie: {movie['name']}\nDescription: {movie['desc']}\n"
        f"Give a short reason why it fits the query."
    )
    inputs  = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = llm.generate(**inputs, max_new_tokens=60)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# ── Session state ──────────────────────────────────────────────────────────────
for key, val in [("chat", []), ("results", []), ("detail_movie", None)]:
    if key not in st.session_state:
        st.session_state[key] = val


# ── Load models ────────────────────────────────────────────────────────────────
with st.spinner("Loading models… (first run takes a moment)"):
    movies, contexts, emb_model, embeddings, faiss_index, tokenizer, llm = load_all()

all_years     = [int(m["year"]) for m in movies if m["year"].isdigit()]
min_y, max_y  = (min(all_years), max(all_years)) if all_years else (1900, 2025)
genre_options = ["Any"] + sorted({g for m in movies for g in m["genres"]})


# ── Shared search runner ───────────────────────────────────────────────────────
def run_search(query, genre_sel, year_range, rating_min):
    gf = None if genre_sel == "Any" else genre_sel
    new_results, seen = [], set()

    with st.spinner(f"Finding top {TOP_K} films for '{query}'…"):
        hits = retrieve(
            query, movies, embeddings, faiss_index, emb_model,
            gf, year_range[0], year_range[1],
            rating_min if rating_min > 0 else None,
        )
        for score, movie in hits:
            if movie["name"] not in seen:
                reason = summarize(movie, query, tokenizer, llm)
                new_results.append({**movie, "score": round(score, 3), "reason": reason})
                seen.add(movie["name"])

    st.session_state.results      = new_results
    st.session_state.detail_movie = None

    if new_results:
        names = ", ".join(r["name"] for r in new_results)
        reply = f"Top <strong>{len(new_results)}</strong> picks for '<em>{query}</em>': {names}."
    else:
        reply = "No films matched those filters — try loosening genre, year range, or rating."

    st.session_state.chat.append({"role": "user", "text": query})
    st.session_state.chat.append({"role": "ai",   "text": reply})


# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Filters")
    st.markdown("---")

    sb_genre  = st.selectbox("Genre", genre_options, key="sb_genre")
    sb_years  = st.slider("Release year", min_y, max_y, (min_y, max_y), key="sb_years")
    sb_rating = st.slider("Min IMDb rating", 0.0, 10.0, 0.0, 0.1, key="sb_rating")

    st.markdown("---")
    st.markdown("**Search manually using  filters**")
    sb_keyword = st.text_input(
        "Keyword (optional)",
        placeholder="Leave blank to use genre only",
        key="sb_keyword",
    )

    # ── THE SEARCH BUTTON ─────────────────────────────────────────────────────
    if st.button("🔍  Search", key="sidebar_search"):
        query = sb_keyword.strip() or (sb_genre if sb_genre != "Any" else "")
        if query:
            run_search(query, sb_genre, sb_years, sb_rating)
            st.rerun()
        else:
            st.warning("Pick a genre or enter a keyword first.")

    st.markdown("---")
    if st.button("🗑️  Clear history", key="clear_btn"):
        st.session_state.chat         = []
        st.session_state.results      = []
        st.session_state.detail_movie = None
        st.rerun()

    st.markdown("---")
    st.caption(f"📽️  {len(movies)} movies in database")
    st.caption(f"🎯  Always shows top {TOP_K} results")


# ── HEADER ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:1.5rem 0 0.5rem;'>
  <h1 style='font-size:2.4rem; letter-spacing:0.08em;'>🎬 CINÉMA NOIR</h1>
  <p style='color:#6a6455; font-style:italic; font-size:0.88rem; letter-spacing:0.18em;'>
    AI Movie Recommender &nbsp;·&nbsp; RAG + FLAN-T5 &nbsp;·&nbsp; Top 5 picks only
  </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

col_chat, col_results = st.columns([1, 1], gap="large")


# ── LEFT COL: Chat + text search ──────────────────────────────────────────────
with col_chat:
    st.markdown("### 💬 Ask the CINÉMA NOIR")

    # chat history
    for msg in st.session_state.chat:
        cls = "bubble-user" if msg["role"] == "user" else "bubble-ai"
        who = "🎭 <strong>You:</strong> " if msg["role"] == "user" else "🎬 "
        st.markdown(f'<div class="{cls}">{who}{msg["text"]}</div>', unsafe_allow_html=True)

    # text input form
    with st.form("chat_form", clear_on_submit=True):
        chat_query = st.text_input(
            "query", label_visibility="collapsed",
            placeholder="e.g. psychological thriller, 90s crime, feel-good comedy…"
        )
        chat_submit = st.form_submit_button("Search ↵")

    if chat_submit and chat_query.strip():
        run_search(chat_query.strip(), sb_genre, sb_years, sb_rating)
        st.rerun()

    # detail picker
    if st.session_state.results:
        st.markdown("---")
        names_list = ["— Select a movie for full details —"] + [r["name"] for r in st.session_state.results]
        chosen = st.selectbox("🔍 Get full info on:", names_list)
        if chosen != "— Select a movie for full details —":
            st.session_state.detail_movie = next(
                (r for r in st.session_state.results if r["name"] == chosen), None
            )


# ── RIGHT COL: Top-5 results ───────────────────────────────────────────────────
with col_results:
    st.markdown(f"### 🎞️  Recommendations")

    if not st.session_state.results:
        st.markdown(
            '<p style="color:#6a6455;font-style:italic;text-align:center;padding:3rem 0;">'
            '"The best films are yet to be discovered."'
            '</p>', unsafe_allow_html=True
        )
    else:
        for rank, r in enumerate(st.session_state.results, start=1):
            pct    = int(r["score"] * 100)
            genres = " ".join(f'<span class="genre-tag">{g}</span>' for g in r["genres"])
            st.markdown(f"""
            <div class="movie-card">
              <div class="movie-title">
                <span class="rank-badge">#{rank}</span>{r["name"]}
              </div>
              <div class="movie-meta">
                <span class="score-badge">★ {r["rating"]}</span>
                <span class="score-badge">{r["year"]}</span>
                <span class="score-badge">{pct}% match</span>
              </div>
              <div style="margin-bottom:0.35rem">{genres}</div>
              <div style="color:#6a6455;font-size:0.78rem;margin-bottom:0.3rem;">{r["cast"]}</div>
              <div class="movie-reason">{r["reason"]}</div>
            </div>
            """, unsafe_allow_html=True)


# ── DETAIL PANEL ───────────────────────────────────────────────────────────────
if st.session_state.detail_movie:
    d = st.session_state.detail_movie
    st.markdown("---")
    st.markdown(f"### 📋 {d['name']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Year",   d["year"])
    c2.metric("Rating", d["rating"])
    c3.metric("Match",  f"{int(d['score']*100)}%")
    c4.metric("Genres", len(d["genres"]))
    st.markdown(f"**Cast:** {d['cast']}")
    st.markdown(f"**Genres:** {', '.join(d['genres'])}")
    st.info(f"📖 {d['desc']}")
    st.success(f"🎬 Why this film? {d['reason']}")