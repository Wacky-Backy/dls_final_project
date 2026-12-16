import html
import sqlite3
import sys
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import MODEL_NAME
from src.embeddings import encode_batch, format_query, load_encoder
from src.indexing import open_index, set_search_params
from src.optimization import load_pca, project
from src.paths import ART, FIGURES, RESULTS, corpus_db
from src.retrieval import blend_with_rating, faiss_search, filter_hits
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
def load_model(model_name=MODEL_NAME):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = model_name
    if "bge" in str(model_name):
        local = ROOT / "models" / "bge-small-en-v1.5"
        source = str(local) if local.exists() else model_name
    return load_encoder(device, fp16=False, model_name=source)


@st.cache_resource
def load_search_index(path, ef_search):
    index = open_index(path)
    if ef_search and hasattr(index, "hnsw"):
        set_search_params(index, "efSearch", ef_search)
    if "IVF" in type(index).__name__:
        set_search_params(index, "nprobe", 64)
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
        if path.name.startswith("scale_"):
            continue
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
        f"<p class='by'>{html.escape(row['author_names'] or 'Автор неизвестен')}</p>",
    ]
    if tags:
        chips = "".join(f"<span>{html.escape(tag)}</span>" for tag in tags)
        bits.append(f"<p class='tags'>{chips}</p>")
    bits.append(f"<p class='desc'>{html.escape(desc)}</p>")
    rating = row["average_rating"] or 0
    bits.append(
        f"<p class='meta'>Goodreads {rating:.2f} · {int(row['ratings_count'] or 0):,} оценок"
        f"<br>Косинусная близость {score:.3f}</p>"
    )
    if row["url"]:
        bits.append(f"<a href='{html.escape(row['url'], quote=True)}' target='_blank'>Goodreads</a>")
    bits.append("</div></div>")
    return "".join(bits)


@st.cache_resource
def load_pca_bundle():
    path = ART / "pca_384.npz"
    if not path.exists():
        return None
    return load_pca(path)


def vector_for_index(text, index, index_name):
    if "bge" in index_name:
        model = load_model("BAAI/bge-small-en-v1.5")
        text = format_query(text, "BAAI/bge-small-en-v1.5")
    else:
        model = load_model()
    started = time.perf_counter()
    vector = encode_batch(model, [text], 1)[0]
    encode_ms = (time.perf_counter() - started) * 1000
    dim = int(index.d)
    project_ms = 0.0
    if vector.shape[-1] != dim:
        bundle = load_pca_bundle()
        if bundle is None or bundle["components"].shape[0] < dim:
            raise RuntimeError(f"для индекса размерности {dim} нет PCA")
        t0 = time.perf_counter()
        vector = project(vector.reshape(1, -1), bundle["mean"], bundle["components"][:dim])[0]
        project_ms = (time.perf_counter() - t0) * 1000
    return vector, encode_ms, project_ms


def search_vectors(index, vector, k, works, exclude_row=None, exclude_work=None):
    pool = min(max(int(k) * 8, 80), 120)
    hits = faiss_search(index, vector, pool + 25)
    return filter_hits(
        hits,
        pool,
        exclude_rows={exclude_row} if exclude_row is not None else None,
        work_of_row=works,
        exclude_works={exclude_work} if exclude_work else None,
    )


def with_rating(con, hits, k):
    rows = lookup(con, [row for row, _ in hits])
    by_id = {int(row["row_id"]): row for row in rows}

    def rating_of(row):
        rec = by_id.get(row)
        if rec is None or rec["average_rating"] is None:
            return None, 0
        return rec["average_rating"], rec["ratings_count"]

    return blend_with_rating(hits, rating_of)[: int(k)]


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
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background: #1a1416; color: #f7f1e6;
        }
        h1, h2, h3 {font-family: Georgia, 'Iowan Old Style', serif; font-weight: 500; color: #f7f1e6;}
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        [data-baseweb="tab"] {color: #f7f1e6;}
        [data-baseweb="tab"][aria-selected="true"] {color: #e6d3b3;}
        .stTextArea textarea, .stTextInput input, [data-baseweb="select"] > div {
            background-color: #2a2224; color: #f7f1e6; border-color: #6e5648;
        }
        .stTextArea textarea::placeholder, .stTextInput input::placeholder {color: #cbbba8;}
        [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
            background-color: #2a2224; color: #f7f1e6;
        }
        [data-baseweb="popover"] li, [role="option"] {color: #f7f1e6; background-color: #2a2224;}
        [role="option"]:hover, [data-baseweb="popover"] li:hover {background-color: #3a2c2f;}
        .stSlider [data-testid="stTickBarMin"], .stSlider [data-testid="stTickBarMax"] {color: #f7f1e6;}
        button[data-testid="stBaseButton-secondary"], .stButton button {
            background-color: #3a2c2f; color: #f7f1e6; border: 1px solid #6e5648;
        }
        button[data-testid="stBaseButton-primary"] {
            background-color: #c4a574; color: #1a1416; border: 1px solid #c4a574;
        }
        code {color: #f7f1e6; background: #3a2c2f;}
        .slogan {color: #e6d3b3; font-size: 1.15rem; margin-top: -0.6rem; margin-bottom: 1.2rem;}
        .book-card {display: flex; gap: 16px; background: #261c1f; border: 1px solid #4a383c;
                    border-radius: 16px; padding: 16px; min-height: 230px; margin-bottom: 14px;}
        .cover {width: 96px; height: 140px; object-fit: cover; border-radius: 6px; background: #3a2c2f;}
        .book-body h3 {margin: 0 0 4px 0; font-size: 1.15rem; color: #f7f1e6;}
        .by {color: #e6d3b3; margin: 0 0 8px 0;}
        .tags span {display: inline-block; margin: 0 6px 6px 0; padding: 2px 8px;
                    border-radius: 999px; background: #4a383c; color: #f7f1e6; font-size: 0.82rem;}
        .desc {color: #f4efe6; font-size: 0.92rem;}
        .meta {color: #e6d3b3; font-size: 0.85rem;}
        a {color: #e6d3b3;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="BookMood", page_icon="📖", layout="wide")
    inject_css()
    st.title("BookMood")
    st.markdown("<p class='slogan'>Найди следующую книгу по настроению, а не только по названию.</p>", unsafe_allow_html=True)
    db = corpus_db()
    indexes = available_indexes()
    if not db.exists() or not indexes:
        st.error("Поисковый индекс ещё не собран. Из корня проекта подготовьте корпус, посчитайте эмбеддинги и запустите scripts/build_indexes.py.")
        st.stop()
    con = connect()
    n_books = corpus_count(con)
    if n_books < 500_000:
        st.warning(f"В открытом каталоге {n_books:,} книг. По заданию их должно быть не меньше 500 000.")
    default = next((p for p in indexes if p.name.startswith("hnsw")), indexes[0])
    names = [p.name for p in indexes]
    choice = st.selectbox("Индекс", names, index=names.index(default.name))
    tab_discover, tab_similar, tab_lab = st.tabs(["Подбор", "Похожие книги", "Лаборатория"])

    with tab_discover:
        if "discover_query" not in st.session_state:
            st.session_state["discover_query"] = ""
        cols = st.columns(3)
        for i, example in enumerate(EXAMPLES):
            if cols[i % 3].button(example, key=f"ex{i}"):
                st.session_state["discover_query"] = example
        query = st.text_area(
            "Опишите книгу, которую хотите",
            height=110,
            key="discover_query",
            placeholder="An atmospheric detective story set in an isolated hotel.",
        )
        k = st.slider("Сколько книг", 5, 20, 10)
        if st.button("Найти книги", type="primary"):
            text = clean_user_query(query)
            if not text:
                st.info("Сначала напишите описание.")
            else:
                index = load_search_index(str(ART / "indexes" / choice), 128 if "hnsw" in choice else 0)
                vector, encode_ms, project_ms = vector_for_index(text, index, choice)
                t0 = time.perf_counter()
                hits = with_rating(con, search_vectors(index, vector, k, load_works()), k)
                search_ms = (time.perf_counter() - t0) * 1000
                rows = lookup(con, [row for row, _ in hits])
                scores = {row: score for row, score in hits}
                st.caption(
                    f"Кодирование {encode_ms:.1f} мс"
                    + (f", PCA {project_ms:.1f} мс" if project_ms else "")
                    + f", поиск по индексу {search_ms:.1f} мс. "
                    "Поиск по индексу — не всё время ответа. "
                    "Порядок задаёт близость текста. Высокая оценка при большом числе отзывов поднимает книгу с меньшим сходством."
                )
                if not rows:
                    st.write("Ничего не нашлось.")
                grid = st.columns(2)
                for i, row in enumerate(rows):
                    with grid[i % 2]:
                        st.markdown(card(row, scores[int(row["row_id"])]), unsafe_allow_html=True)

    with tab_similar:
        title = st.text_input("Найти книгу по названию")
        picked = None
        if title.strip():
            options = title_hits(con, title)
            if not options:
                st.info("В каталоге нет такого названия.")
            else:
                labels = [f"{row['title']} — {row['author_name']}" for row in options]
                selected = st.selectbox("Выберите книгу", labels)
                picked = options[labels.index(selected)]
        k2 = st.slider("Похожие книги", 5, 20, 10, key="simk")
        if st.button("Найти похожие") and picked is not None:
            index = load_search_index(str(ART / "indexes" / choice), 128 if "hnsw" in choice else 0)
            try:
                vector = np.asarray(index.reconstruct(int(picked["row_id"])), dtype=np.float32)
            except Exception:
                st.error("Этот индекс не отдаёт исходный вектор книги. Для похожих книг выберите точный индекс или HNSW.")
                vector = None
            t0 = time.perf_counter() if vector is not None else None
            origin = con.execute("SELECT work_id FROM books WHERE row_id=?", (int(picked["row_id"]),)).fetchone()
            if vector is None:
                hits = []
                search_ms = 0.0
            else:
                hits = with_rating(
                    con,
                    search_vectors(index, vector, k2, load_works(), exclude_row=int(picked["row_id"]), exclude_work=origin["work_id"]),
                    k2,
                )
                search_ms = (time.perf_counter() - t0) * 1000
            st.caption(
                f"Поиск по индексу {search_ms:.1f} мс. Вектор взят из индекса, без повторного кодирования текста. "
                "Порядок задаёт близость текста. Высокая оценка при большом числе отзывов поднимает книгу с меньшим сходством."
            )
            rows = lookup(con, [row for row, _ in hits])
            scores = {row: score for row, score in hits}
            grid = st.columns(2)
            for i, row in enumerate(rows):
                with grid[i % 2]:
                    st.markdown(card(row, scores[int(row["row_id"])]), unsafe_allow_html=True)

    with tab_lab:
        st.write(
            f"Размер каталога: **{n_books:,}** книг. "
            f"Запрос к индексам MiniLM кодирует `{MODEL_NAME}`. "
            "Индекс с `bge` в имени кодирует `BAAI/bge-small-en-v1.5` с префиксом запроса."
        )
        st.write("Индексы: " + ", ".join(names))
        csv_path = RESULTS / "experiments.csv"
        if csv_path.exists():
            import pandas as pd
            frame = pd.read_csv(csv_path)
            st.dataframe(frame, use_container_width=True)
        else:
            st.info("Таблица экспериментов ещё не записана.")
        if FIGURES.exists():
            for image in sorted(FIGURES.glob("*.png")):
                st.image(str(image), caption=image.name)
        st.caption("Косинусная близость — это оценка в пространстве эмбеддингов, а не вероятность, что книга релевантна.")


if __name__ == "__main__":
    main()
