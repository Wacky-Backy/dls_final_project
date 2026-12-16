import numpy as np

from src.evaluation import ann_recall_at_k, mrr_at_k, ndcg_at_k, recall_at_k
from src.optimization import fit_pca, load_pca, project, save_pca
from src.retrieval import blend_with_rating, exact_ip_topk, filter_hits, l2_normalize
from src.textutil import (
    assign_tier,
    build_text,
    clean_user_query,
    cover_img_html,
    looks_english,
    topical_shelves,
)


def test_l2_normalize_and_cosine():
    raw = np.array([[3.0, 0.0], [0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    normed = l2_normalize(raw)
    assert abs(np.linalg.norm(normed[0]) - 1) < 1e-5
    assert np.allclose(normed[1], 0)
    assert abs(float(normed[0] @ normed[2]) - (2 ** -0.5)) < 1e-5


def test_exact_topk_hand_example():
    docs = l2_normalize(np.array([
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32))
    query = l2_normalize(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    hits = exact_ip_topk(docs, query, 2)
    assert [row for row, _ in hits] == [0, 1]
    assert hits[0][1] > hits[1][1]


def test_more_reviews_beat_a_small_cosine_lead():
    def info(row):
        return {
            0: (3.75, 30),
            1: (3.99, 165),
            2: (4.50, 2),
        }[row]

    ranked = blend_with_rating([(0, 0.708), (1, 0.686), (2, 0.660)], info)
    assert [row for row, _ in ranked] == [1, 0, 2]
    assert [score for _, score in ranked] == [0.686, 0.708, 0.660]


def test_rating_cannot_rescue_a_weak_match():
    def info(row):
        return {0: (3.8, 400), 1: (4.9, 5000), 2: (0.0, 0)}[row]

    far = blend_with_rating([(0, 0.70), (1, 0.45)], info)
    assert [row for row, _ in far] == [0, 1]
    same_stars = blend_with_rating([(0, 0.60), (1, 0.56)], lambda row: {0: (4.6, 8), 1: (4.6, 800)}[row])
    assert [row for row, _ in same_stars] == [1, 0]
    unrated = blend_with_rating([(2, 0.55), (0, 0.58)], lambda row: {2: (0.0, 0), 0: (2.4, 1500)}[row])
    assert [row for row, _ in unrated] == [2, 0]


def test_exclude_self_and_same_work():
    hits = [(0, 0.99), (1, 0.8), (2, 0.7), (3, 0.4)]
    works = ["w0", "w0", "w2", "w3"]
    kept = filter_hits(hits, 2, exclude_rows={0}, work_of_row=works, exclude_works={"w0"})
    assert [row for row, _ in kept] == [2, 3]


def test_metrics_hand_values():
    assert recall_at_k(["a", "b"], ["a", "c", "d"], 10) == 0.5
    assert mrr_at_k(["b"], ["a", "b", "c"], 10) == 0.5
    assert mrr_at_k(["z"], ["a", "b"], 10) == 0.0
    score = ndcg_at_k({"a": 1, "c": 1}, ["a", "b", "c", "d"], 4)
    ideal = 1 + 1 / np.log2(3)
    assert abs(score - (1.5 / ideal)) < 1e-6
    assert abs(ann_recall_at_k([1, 2, 3], [1, 4, 3], 3) - (2 / 3)) < 1e-9


def test_tags_and_text_budget():
    shelves = [
        {"name": "to-read", "count": "100"},
        {"name": "read-2019", "count": "8"},
        {"name": "dark-academia", "count": "12"},
        {"name": "gothic", "count": "4"},
    ]
    tags = topical_shelves(shelves, limit=8)
    assert tags == ["dark-academia", "gothic"]
    text = build_text("Title", "word " * 5000, tags, kind="b", max_chars=1000)
    assert text.startswith("Title")
    assert "Themes: dark academia, gothic" in text[:200]
    assert len(text) <= 1000
    assert assign_tier("eng", 250, 2, True) == 1
    assert assign_tier("fre", 250, 4, True) == 0
    assert looks_english("The dark academy hides a secret and a teacher with a past.")
    assert clean_user_query("  ") == ""


def test_cover_placeholder():
    html = cover_img_html("", "assets/placeholder.svg")
    assert "placeholder.svg" in html
    assert "onerror" not in html
    html = cover_img_html("http://example.test/a.jpg", "assets/placeholder.svg")
    assert "onerror" in html
    assert "example.test" in html


def test_pca_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    docs = rng.normal(size=(40, 8)).astype(np.float32)
    bundle = fit_pca(docs, n_components=4, seed=0)
    save_pca(tmp_path / "pca.npz", bundle)
    loaded = load_pca(tmp_path / "pca.npz")
    projected = project(docs[:5], loaded["mean"], loaded["components"])
    assert projected.shape == (5, 4)
    norms = np.linalg.norm(projected, axis=1)
    assert np.allclose(norms, 1, atol=1e-4)
    again = project(docs[:1], loaded["mean"], loaded["components"])
    assert abs(float(projected[0] @ again[0]) - 1) < 1e-4


def test_faiss_matches_numpy():
    faiss = pytest_faiss()
    if faiss is None:
        return
    rng = np.random.default_rng(1)
    docs = l2_normalize(rng.normal(size=(30, 8)).astype(np.float32))
    query = l2_normalize(rng.normal(size=(8,)).astype(np.float32))
    index = faiss.IndexFlatIP(8)
    index.add(np.ascontiguousarray(docs))
    scores, ids = index.search(query.reshape(1, -1), 5)
    numpy_hits = exact_ip_topk(docs, query, 5)
    assert list(ids[0]) == [row for row, _ in numpy_hits]
    assert np.allclose(scores[0], [score for _, score in numpy_hits], atol=1e-5)


def test_parse_track_b_grade():
    from scripts.import_annotations import parse_grade, precision_at_k

    assert parse_grade("") is None
    assert parse_grade("U") is None
    assert parse_grade("undetermined") is None
    assert parse_grade("2") == 2
    assert precision_at_k({"a": 3, "b": 1, "c": 2, "d": 0, "e": 2}, ["a", "b", "c", "d", "e"], 5) == 0.6


def test_weighted_kappa_and_m01_rule():
    from scripts.human_llm_agreement import human_grade_for_agreement, quadratic_weighted_kappa

    assert quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert quadratic_weighted_kappa([0, 0, 0, 0], [0, 0, 0, 0]) is None
    kappa = quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 3, 2])
    assert abs(kappa - 0.8) < 1e-12
    m01 = human_grade_for_agreement({"query_id": "M01", "candidate_id": "1", "relevance": ""})
    assert m01["used"] == 0 and m01["stored"] == "" and m01["m01_included_by_instruction"]
    undecided = human_grade_for_agreement({"query_id": "M05", "candidate_id": "1", "relevance": "U"})
    assert undecided["numeric"] is False and undecided["used"] == "U"


def test_agreement_keeps_u_out_of_kappa():
    from scripts.human_llm_agreement import build_report

    human = [
        {"query_id": "M01", "candidate_id": "1", "relevance": "", "annotation_comment": "x"},
        {"query_id": "M05", "candidate_id": "2", "relevance": "U", "annotation_comment": "y"},
        {"query_id": "M08", "candidate_id": "3", "relevance": "0", "annotation_comment": "z"},
    ]
    grades = {("M01", "1"): 0, ("M05", "2"): 1, ("M08", "3"): "U"}
    report = build_report(human, grades, {key: "" for key in grades})
    assert report["n_listed"] == 3
    assert report["n_numeric"] == 1
    assert report["n_u_separate"] == 2
    assert report["numeric_pairs"][0]["human_used"] == 0
    assert report["exact_agreement"] == 1.0


def test_saved_faiss_roundtrip(tmp_path):
    faiss = pytest_faiss()
    if faiss is None:
        return
    rng = np.random.default_rng(2)
    docs = l2_normalize(rng.normal(size=(12, 8)).astype(np.float32))
    path = tmp_path / "flat.faiss"
    index = faiss.IndexFlatIP(8)
    index.add(np.ascontiguousarray(docs))
    faiss.write_index(index, str(path))
    loaded = faiss.read_index(str(path))
    assert loaded.ntotal == 12
    assert loaded.d == 8
    rec = loaded.reconstruct(3)
    assert np.allclose(rec, docs[3], atol=1e-6)


def test_pca_query_matches_index_dim():
    rng = np.random.default_rng(3)
    docs = rng.normal(size=(30, 16)).astype(np.float32)
    bundle = fit_pca(docs, n_components=6, seed=3)
    query = project(docs[:1], bundle["mean"], bundle["components"][:4])
    assert query.shape == (1, 4)
    assert abs(float(np.linalg.norm(query)) - 1) < 1e-4


def pytest_faiss():
    try:
        import faiss
    except ImportError:
        return None
    return faiss
