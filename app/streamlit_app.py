import html
import sqlite3
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import encode_batch, load_encoder
from src.indexing import open_index, set_search_params
from src.paths import ART, FIGURES, RESULTS, corpus_db
from src.retrieval import faiss_search, filter_hits
from src.textutil import clean_user_query, cover_img_html

SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='160' height='230'>"
    "<rect width='160' height='230' rx='8' fill='#281c1f'/>"
    "<rect x='18' y='28' width='124' height='174' rx='3' fill='none' stroke='#c4a574' stroke-width='2'/>"
    "</svg>"
)
PLACEHOLDER = "data:image/svg+xml;utf8," + quote(SVG)

EXAMPLES = [
    "Dark academia, secret societies and morally grey characters.",
    "Cozy fantasy set in a small magical village.",
    "A psychological thriller with an unreliable narrator.",
    "A tragic love story set during winter.",
    "Gothic fiction with a mysterious mansion and family secrets.",
    "A fantasy novel inspired by Slavic mythology.",
]


def placeholder_ok():
    return "onerror" in cover_img_html("http://example.test/x.jpg", PLACEHOLDER)


@st.cache_resource
def load_model():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_encoder(device, fp16=False)


@st.cache_resource
def load_search_index(path, ef_search):
    index = open_index(path)
    if ef_search and hasattr(index, "hnsw"):
        set_search_params(index, "efSearch", ef_search)
    return index


@st.cache_resource
def load_works():
    path = ART / "work_ids.npy"
    if not path.exists():
        return None
    return np.load(path)


def connect():
    con = sqlite3.connect(corpus_db(), check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def corpus_count(con):
    try:
        return int(con.execute("SELECT count(*) FROM books").fetchone()[0])
    except sqlite3.Error:
        return 0


def available_indexes():
    folder = ART / "indexes"
    found = []
    if not folder.exists():
        return found
    for path in sorted(folder.glob("*.faiss")):
        found.append(path)
    return found


def lookup(con, row_ids):
    if not row_ids:
        return []
    marks = ",".join("?" for _ in row_ids)
    rows = con.execute(
        f"""
        SELECT row_id, book_id, work_id, title, author_names, tags, description,
               average_rating, ratings_count, image_url, url
        FROM books WHERE row_id IN ({marks})
        """,
        [int(r) for r in row_ids],
    ).fetchall()
    by_id = {int(row["row_id"]): row for row in rows}
    return [by_id[r] for r in row_ids if r in by_id]


def card(row, score):
    raw_tags = row["tags"] or ""
    pieces = raw_tags.split("|") if "|" in raw_tags else raw_tags.split(",")
    tags = [tag.replace("-", " ").strip() for tag in pieces if tag.strip()][:6]
    desc = (row["description"] or "").strip()
    if len(desc) > 320:
        desc = desc[:320].rsplit(" ", 1)[0] + "…"
    cover = cover_img_html(row["image_url"], PLACEHOLDER)
    bits = [
        "<div class='book-card'>",
        cover,
        "<div class='book-body'>",
        f"<h3>{html.escape(row['title'] or '')}</h3>",
        f"<p class='by'>{html.escape(row['author_names'] or 'Unknown author')}</p>",
    ]
    if tags:
        chips = "".join(f"<span>{html.escape(tag)}</span>" for tag in tags)
        bits.append(f"<p class='tags'>{chips}</p>")
    bits.append(f"<p class='desc'>{html.escape(desc)}</p>")
    rating = row["average_rating"] or 0
    bits.append(
        f"<p class='meta'>Goodreads {rating:.2f} · {int(row['ratings_count'] or 0):,} ratings"
        f"<br>Cosine similarity {score:.3f}</p>"
    )
    if row["url"]:
        bits.append(f"<a href='{html.escape(row['url'], quote=True)}' target='_blank'>Goodreads</a>")
    bits.append("</div></div>")
    return "".join(bits)


def search_vectors(index, vector, k, works, exclude_row=None, exclude_work=None):
    hits = faiss_search(index, vector, k + 25)
    return filter_hits(
        hits,
        k,
        exclude_rows={exclude_row} if exclude_row is not None else None,
        work_of_row=works,
        exclude_works={exclude_work} if exclude_work else None,
    )


def title_hits(con, text):
    words = [part for part in clean_user_query(text).lower().split() if len(part) > 1][:8]
    if not words:
        return []
    query = " AND ".join(f"title : {word}" for word in words if word.isalnum())
    if not query:
        return []
    try:
        return con.execute(
            """
            SELECT books_fts.rowid - 1 AS row_id, books.title, books.author_names AS author_name
            FROM books_fts JOIN books ON books.row_id = books_fts.rowid - 1
            WHERE books_fts MATCH ?
            LIMIT 8
            """,
            (query,),
        ).fetchall()
    except sqlite3.Error:
        return []


def inject_css():
    st.markdown(
        """
        <style>
        .stApp {background: #1a1416; color: #f4efe6;}
        h1, h2, h3 {font-family: Georgia, 'Iowan Old Style', serif; font-weight: 500;}
        .slogan {color: #c4a574; font-size: 1.15rem; margin-top: -0.6rem; margin-bottom: 1.2rem;}
        .book-card {display: flex; gap: 16px; background: #261c1f; border: 1px solid #3a2c2f;
                    border-radius: 16px; padding: 16px; min-height: 230px; margin-bottom: 14px;}
        .cover {width: 96px; height: 140px; object-fit: cover; border-radius: 6px; background: #281c1f;}
        .book-body h3 {margin: 0 0 4px 0; font-size: 1.15rem; color: #f7f1e6;}
        .by {color: #c4a574; margin: 0 0 8px 0;}
        .tags span {display: inline-block; margin: 0 6px 6px 0; padding: 2px 8px;
                    border-radius: 999px; background: #3a2a28; color: #f0e2cc; font-size: 0.82rem;}
        .desc {color: #e7dfd4; font-size: 0.92rem;}
        .meta {color: #b7aa9e; font-size: 0.85rem;}
        a {color: #e6d3b3;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="BookMood", page_icon="📖", layout="wide")
    inject_css()
    st.title("BookMood")
    st.markdown("<p class='slogan'>Find your next book by vibe, not just by title.</p>", unsafe_allow_html=True)
    db = corpus_db()
    indexes = available_indexes()
    if not db.exists() or not indexes:
        st.error("The search index is not built yet. From the project root, prepare the corpus, encode it, and run scripts/build_indexes.py.")
        st.stop()
    con = connect()
    n_books = corpus_count(con)
    if n_books < 500_000:
        st.warning(f"The open catalog has {n_books:,} books. The course target is at least 500,000.")
    default = next((p for p in indexes if p.name.startswith("hnsw")), indexes[0])
    names = [p.name for p in indexes]
    tab_discover, tab_similar, tab_lab = st.tabs(["Discover", "Similar Books", "Research Lab"])

    with tab_discover:
        if "discover_query" not in st.session_state:
            st.session_state["discover_query"] = ""
        cols = st.columns(3)
        for i, example in enumerate(EXAMPLES):
            if cols[i % 3].button(example, key=f"ex{i}"):
                st.session_state["discover_query"] = example
        query = st.text_area(
            "Describe the book you want",
            height=110,
            key="discover_query",
            placeholder="An atmospheric detective story set in an isolated hotel.",
        )
        k = st.slider("Results", 5, 20, 10)
        choice = st.selectbox("Index", names, index=names.index(default.name))
        if st.button("Discover Books", type="primary"):
            text = clean_user_query(query)
            if not text:
                st.info("Enter a description first.")
            else:
                index = load_search_index(str(ART / "indexes" / choice), 128 if "hnsw" in choice else 0)
                model = load_model()
                vector = encode_batch(model, [text], 1)[0]
                hits = search_vectors(index, vector, k, load_works())
                rows = lookup(con, [row for row, _ in hits])
                scores = {row: score for row, score in hits}
                if not rows:
                    st.write("No matches.")
                grid = st.columns(2)
                for i, row in enumerate(rows):
                    with grid[i % 2]:
                        st.markdown(card(row, scores[int(row["row_id"])]), unsafe_allow_html=True)

    with tab_similar:
        title = st.text_input("Find a book by title")
        picked = None
        if title.strip():
            options = title_hits(con, title)
            if not options:
                st.info("No title match in the catalog.")
            else:
                labels = [f"{row['title']} — {row['author_name']}" for row in options]
                selected = st.selectbox("Choose a book", labels)
                picked = options[labels.index(selected)]
        k2 = st.slider("Similar books", 5, 20, 10, key="simk")
        if st.button("Find similar books") and picked is not None:
            index = load_search_index(str(default), 128 if "hnsw" in default.name else 0)
            vector = np.asarray(index.reconstruct(int(picked["row_id"])), dtype=np.float32)
            origin = con.execute("SELECT work_id FROM books WHERE row_id=?", (int(picked["row_id"]),)).fetchone()
            hits = search_vectors(index, vector, k2, load_works(), exclude_row=int(picked["row_id"]), exclude_work=origin["work_id"])
            rows = lookup(con, [row for row, _ in hits])
            scores = {row: score for row, score in hits}
            grid = st.columns(2)
            for i, row in enumerate(rows):
                with grid[i % 2]:
                    st.markdown(card(row, scores[int(row["row_id"])]), unsafe_allow_html=True)

    with tab_lab:
        st.write(f"Catalog size: **{n_books:,}** books. Model: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).")
        st.write("Indexes: " + ", ".join(names))
        csv_path = RESULTS / "experiments.csv"
        if csv_path.exists():
            import pandas as pd
            frame = pd.read_csv(csv_path)
            st.dataframe(frame, use_container_width=True)
        else:
            st.info("Experiment table is not written yet.")
        if FIGURES.exists():
            for image in sorted(FIGURES.glob("*.png")):
                st.image(str(image), caption=image.name)
        st.caption("Cosine similarity is a score in the embedding space, not a probability that a book is relevant.")


main()
