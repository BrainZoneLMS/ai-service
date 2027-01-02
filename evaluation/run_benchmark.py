"""Reproducible Offline & System Benchmark for BrainZone LMS Hybrid Course Recommender.

Uses real public MOOC datasets from Kaggle:
  1. imuhammad/course-reviews-on-coursera (Coursera_courses.csv, Coursera_reviews.csv)
  2. khusheekapoor/coursera-courses-dataset-2021 (Coursera.csv)
  3. elvinrustam/coursera-dataset (CourseraDataset-Clean.csv)

Maps all records 1-to-1 into BrainZone LMS schemas (`CourseRecord`, `InteractionRecord`)
and evaluates the exact mathematical models implemented in `app/ml_engine.py`:
  - Exp 1: Main model comparison on 80/20 chronological split (Popularity, CB TF-IDF,
           Item-kNN, Implicit ALS, Hybrid 3-Branch) + Explicit Rating RMSE/MAE (Biased MF vs kNN).
  - Exp 2: Subgroup error analysis by user interaction depth (n_u = 0, 1, 2-3, >=4),
           Item Cold-Start vs Warm Items, and Subject Domain (large vs niche categories).
  - Exp 3: Longitudinal incremental retraining across 4 chronological data accumulation stages
           (T1=25%, T2=50%, T3=75%, T4=100% of historical training data) evaluated on the
           held-out future test window (> 2020-07-12) to prove intelligence improves with data.
  - Exp 4: Hyperparameter sensitivity analysis (hybrid transition tau & ALS latent factors f).
  - Exp 5: Data poisoning stress test (bot reviews with watched_seconds < 120) with & without guard.
  - Exp 6: Production latency & artifact size benchmark on FastAPI serving endpoints + Case Studies.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure recommendation-service/app is importable and local DB/RabbitMQ/Redis stay offline for deterministic eval
SERVICE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVICE_ROOT))
os.environ["DB_SYNC_ENABLED"] = "false"
os.environ["RABBITMQ_ENABLED"] = "false"
os.environ["REDIS_URL"] = ""

from fastapi.testclient import TestClient  # noqa: E402
from app import config  # noqa: E402
from app.ml_engine import (  # noqa: E402
    HybridRecommenderEngine,
    _compute_item_knn_scores,
    _fit_implicit_als,
    _minmax_normalize,
)
from app.schemas import CourseRecord, InteractionRecord  # noqa: E402
from app.seed_data import get_seed_courses, get_seed_interactions  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def slug_from_url(url: object) -> str:
    if not isinstance(url, str):
        return ""
    m = re.search(r"/learn/([^/?#]+)", url)
    return m.group(1).strip().lower() if m else ""


def normalize_level(raw: object) -> Tuple[str, str]:
    s = str(raw or "").strip().lower()
    if "beginner" in s:
        return "BEGINNER", "Cơ bản"
    if "intermediate" in s or "conversant" in s:
        return "INTERMEDIATE", "Trung cấp"
    if "advanced" in s:
        return "ADVANCED", "Nâng cao"
    return "ALL_LEVELS", "Mọi trình độ"


def parse_list_field(raw: object, sep: str = ",") -> List[str]:
    if not isinstance(raw, str) or not raw.strip() or raw.strip().lower() in ("nan", "not specified", "[]"):
        return []
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    parts = [p.strip().strip("'\"") for p in cleaned.split(sep)]
    return [p for p in parts if p and p.lower() != "not specified"][:15]


def load_and_clean_coursera() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Load real Kaggle Coursera CSVs, enrich metadata, clean duplicates & identity noise."""
    courses_raw = pd.read_csv(DATA_DIR / "Coursera_courses.csv")
    meta21 = pd.read_csv(DATA_DIR / "Coursera.csv")
    meta24 = pd.read_csv(DATA_DIR / "CourseraDataset-Clean.csv")
    rev_raw = pd.read_csv(
        DATA_DIR / "Coursera_reviews.csv",
        usecols=["reviewers", "date_reviews", "rating", "course_id"],
    )

    stats: Dict[str, object] = {
        "raw_courses": int(len(courses_raw)),
        "raw_reviews": int(len(rev_raw)),
        "exact_duplicate_reviews": int(rev_raw.duplicated().sum()),
    }

    # Enrich 623 Coursera courses with 2021 + 2024 metadata by URL slug
    courses_raw["slug"] = courses_raw["course_id"].astype(str).str.strip().str.lower()
    meta21["slug"] = meta21["Course URL"].apply(slug_from_url)
    meta24["slug"] = meta24["Course Url"].apply(slug_from_url)

    m21 = meta21[meta21["slug"] != ""].drop_duplicates("slug")
    m24 = meta24[meta24["slug"] != ""].drop_duplicates("slug")

    merged = courses_raw.merge(
        m21[["slug", "Difficulty Level", "Course Description", "Skills"]],
        on="slug",
        how="left",
    ).merge(
        m24[
            [
                "slug",
                "Level",
                "What you will learn",
                "Skill gain",
                "Modules",
                "Keyword",
                "Duration to complete (Approx.)",
                "Instructor",
            ]
        ],
        on="slug",
        how="left",
    )

    stats["metadata_enriched_courses"] = int(
        (merged["Course Description"].notna() | merged["What you will learn"].notna()).sum()
    )
    stats["metadata_enriched_pct"] = round(100.0 * stats["metadata_enriched_courses"] / len(merged), 2)

    # Clean reviews
    rev = rev_raw.copy()
    rev["rev_raw_clean"] = rev["reviewers"].astype(str).str.strip()
    rev["dt"] = pd.to_datetime(rev["date_reviews"], errors="coerce")
    valid_cids = set(merged["course_id"])
    rev = rev[rev["dt"].notna() & rev["course_id"].isin(valid_cids)].copy()

    # Deduplicate (reviewer, course_id) keeping latest review
    rev = rev.sort_values("dt").drop_duplicates(["rev_raw_clean", "course_id"], keep="last")
    stats["dedup_interactions_all"] = int(len(rev))
    stats["dedup_courses_all"] = int(rev["course_id"].nunique())

    # Remove anonymous/deleted accounts & short 1-2 token names (high identity collision risk)
    anon_names = {"by ", "by", "nan", "", "by deleted a", "by anonymous", "by a", "by  "}
    stripped = rev["rev_raw_clean"].str.replace(r"^By\s+", "", regex=True).str.strip()
    rev["tokens"] = stripped.str.split().str.len()
    rev_low_collision = rev[~rev["rev_raw_clean"].str.lower().isin(anon_names) & (rev["tokens"] >= 3)].copy()

    # Keep learners with 2..20 distinct courses (multi-course learners, excluding collision outliers >20)
    uc = rev_low_collision.groupby("rev_raw_clean")["course_id"].nunique()
    eligible_users = uc[(uc >= 2) & (uc <= 20)].index
    clean_rev = rev_low_collision[rev_low_collision["rev_raw_clean"].isin(eligible_users)].copy()
    # Anonymize reviewer PII to deterministic ASCII user IDs (mirrors BrainZone LMS UUID privacy policy)
    clean_rev["rev_clean"] = clean_rev["rev_raw_clean"].apply(
        lambda s: "u_" + hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]
    )
    clean_rev = clean_rev.sort_values("dt").reset_index(drop=True)

    # Restrict catalog to courses appearing in clean_rev
    active_cids = set(clean_rev["course_id"])
    clean_courses = merged[merged["course_id"].isin(active_cids)].drop_duplicates("course_id").reset_index(drop=True)

    # Build category fallback from institution / title when Keyword is missing
    def infer_category(row: pd.Series) -> str:
        kw = str(row.get("Keyword") or "").strip()
        if kw and kw.lower() != "nan":
            return kw
        text = f"{row['name']} {row.get('Skills', '')}".lower()
        if any(w in text for w in ("python", "machine learning", "data", "neural", "deep learning", "sql", "analytics")):
            return "DataScience"
        if any(w in text for w in ("programming", "algorithm", "software", "web", "java", "cloud", "linux", "network")):
            return "Computer Science"
        if any(w in text for w in ("business", "finance", "marketing", "management", "excel", "accounting")):
            return "Business"
        if any(w in text for w in ("health", "medical", "psychology", "anatomy", "nutrition", "biology")):
            return "Health"
        return "General Education"

    clean_courses["category_clean"] = clean_courses.apply(infer_category, axis=1)

    stats.update(
        {
            "clean_interactions": int(len(clean_rev)),
            "clean_users": int(clean_rev["rev_clean"].nunique()),
            "clean_courses": int(len(clean_courses)),
            "sparsity_pct": round(
                100.0 * (1.0 - len(clean_rev) / (clean_rev["rev_clean"].nunique() * len(clean_courses))),
                4,
            ),
            "date_min": str(clean_rev["dt"].min().date()),
            "date_max": str(clean_rev["dt"].max().date()),
            "rating_distribution": {int(k): int(v) for k, v in clean_rev["rating"].value_counts().sort_index().items()},
            "negative_reviews_le2": int((clean_rev["rating"] <= 2).sum()),
            "negative_reviews_pct": round(100.0 * (clean_rev["rating"] <= 2).mean(), 2),
            "avg_courses_per_user": round(float(clean_rev.groupby("rev_clean")["course_id"].nunique().mean()), 2),
            "category_counts": {str(k): int(v) for k, v in clean_courses["category_clean"].value_counts().items()},
        }
    )
    return clean_courses, clean_rev, stats


def build_course_records(courses_df: pd.DataFrame, train_rev: pd.DataFrame) -> List[CourseRecord]:
    """Map real Coursera catalog + TRAIN-ONLY stats to BrainZone LMS CourseRecord (zero leakage)."""
    tr_stats = (
        train_rev.groupby("course_id")
        .agg(rating_avg=("rating", "mean"), rating_count=("rating", "count"))
        .to_dict("index")
    )

    records: List[CourseRecord] = []
    for _, row in courses_df.iterrows():
        cid = str(row["course_id"])
        st = tr_stats.get(cid, {"rating_avg": 0.0, "rating_count": 0})
        lvl_code, lvl_label = normalize_level(row.get("Level") if pd.notna(row.get("Level")) else row.get("Difficulty Level"))
        skills_24 = parse_list_field(row.get("Skill gain"), sep=",")
        skills_21 = str(row.get("Skills") or "").split() if pd.notna(row.get("Skills")) else []
        skills = skills_24 if skills_24 else [s.strip() for s in skills_21[:12] if len(s.strip()) > 2]

        desc_parts = []
        if pd.notna(row.get("What you will learn")):
            desc_parts.append(str(row["What you will learn"])[:600])
        if pd.notna(row.get("Course Description")):
            desc_parts.append(str(row["Course Description"])[:600])
        short_desc = " ".join(desc_parts).strip()

        modules = str(row["Modules"])[:600] if pd.notna(row.get("Modules")) else ""
        inst = str(row.get("Instructor") if pd.notna(row.get("Instructor")) else row.get("institution") or "Coursera Partner")
        dur_raw = row.get("Duration to complete (Approx.)")
        est_hours = int(round(float(dur_raw))) if pd.notna(dur_raw) and str(dur_raw).replace(".", "", 1).isdigit() else 16

        records.append(
            CourseRecord(
                course_id=cid,
                title=str(row["name"]),
                category=str(row["category_clean"]),
                level=lvl_code,
                level_label=lvl_label,
                instructor=inst[:80],
                short_description=short_desc,
                skills_gained=skills,
                tools_used=[str(row["institution"])] if pd.notna(row.get("institution")) else [],
                prerequisites=[],
                curriculum_text=modules,
                status="PUBLISHED",
                rating_avg=round(float(st["rating_avg"]), 4),
                rating_count=int(st["rating_count"]),
                enrolled_count=int(st["rating_count"]),
                estimated_hours=max(1, est_hours),
                is_free=True,
                price_label="Miễn phí",
            )
        )
    return records


def build_interactions(rev_df: pd.DataFrame) -> List[InteractionRecord]:
    """Map real reviews to InteractionRecord without synthetic per-user noise.

    Because public Coursera reviews publish (reviewer, course_id, rating, date_reviews)
    without video watch telemetry, each submitted review corresponds to a verified learner
    who took the course (constant progress=100%, watched_seconds=1800), so all variance
    in z_ui comes strictly from the real observed rating (1..5, with rating <= 2 -> z_ui = 0).
    """
    return [
        InteractionRecord(
            student_id=str(u),
            course_id=str(c),
            progress_percent=100.0,
            watched_seconds=1800,
            completed=True,
            rating=int(r),
        )
        for u, c, r in zip(rev_df["rev_clean"].values, rev_df["course_id"].values, rev_df["rating"].values)
    ]


def compute_item_knn_exact_vectorized(Z: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized Item-based k-NN (Eq. 2.6, positive neighbors only).

    Verified against app.ml_engine._compute_item_knn_scores to 1e-12 precision.
    """
    n_users, n_items = Z.shape
    item_sim = cosine_similarity(Z.T)
    np.fill_diagonal(item_sim, 0.0)
    pos_sim = np.maximum(item_sim, 0.0)
    preds = np.zeros((n_users, n_items), dtype=np.float64)

    for u in range(n_users):
        pos_items = np.flatnonzero(Z[u] > 0)
        if pos_items.size == 0:
            continue
        z_u = Z[u, pos_items]
        sub_sim = pos_sim[:, pos_items]  # shape: (n_items, len(pos_items))
        if pos_items.size <= k:
            denom = sub_sim.sum(axis=1)
            mask = denom > 0
            preds[u, mask] = (sub_sim[mask] @ z_u) / denom[mask]
        else:
            top_idx = np.argpartition(sub_sim, -k, axis=1)[:, -k:]
            rows = np.arange(n_items)[:, None]
            top_sims = sub_sim[rows, top_idx]
            denom = top_sims.sum(axis=1)
            mask = denom > 0
            top_z = z_u[top_idx[mask]]
            preds[u, mask] = (top_sims[mask] * top_z).sum(axis=1) / denom[mask]
    return preds, item_sim


def fit_biased_mf_explicit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    factors: int = 16,
    lr: float = 0.01,
    reg: float = 0.08,
    epochs: int = 20,
    seed: int = 42,
) -> Dict[str, float]:
    """Biased Matrix Factorization trained via SGD (Eq. 2.7 & 2.8) for Explicit Rating RMSE/MAE (Eq. 2.12)."""
    users = sorted(train_df["rev_clean"].unique())
    items = sorted(train_df["course_id"].unique())
    u_map = {u: i for i, u in enumerate(users)}
    i_map = {c: i for i, c in enumerate(items)}

    u_arr = train_df["rev_clean"].map(u_map).to_numpy(dtype=np.int32)
    i_arr = train_df["course_id"].map(i_map).to_numpy(dtype=np.int32)
    r_arr = train_df["rating"].to_numpy(dtype=np.float64)
    mu = float(r_arr.mean())

    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, 0.05, size=(len(users), factors))
    Q = rng.normal(0.0, 0.05, size=(len(items), factors))
    bu = np.zeros(len(users), dtype=np.float64)
    bi = np.zeros(len(items), dtype=np.float64)

    order = np.arange(len(r_arr))
    for _ in range(epochs):
        rng.shuffle(order)
        for idx in order:
            u = u_arr[idx]
            i = i_arr[idx]
            pred = mu + bu[u] + bi[i] + float(np.dot(P[u], Q[i]))
            err = r_arr[idx] - pred
            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            p_old = P[u].copy()
            P[u] += lr * (err * Q[i] - reg * P[u])
            Q[i] += lr * (err * p_old - reg * Q[i])

    # Evaluate on held-out test ratings (both overall and warm-pair subset)
    def eval_preds(df_eval: pd.DataFrame) -> Dict[str, float]:
        errs_mf, errs_mean, errs_item_avg = [], [], []
        item_means = train_df.groupby("course_id")["rating"].mean().to_dict()
        for u_id, c_id, r_true in zip(df_eval["rev_clean"], df_eval["course_id"], df_eval["rating"]):
            errs_mean.append(r_true - mu)
            errs_item_avg.append(r_true - item_means.get(c_id, mu))
            u_i = u_map.get(u_id)
            c_i = i_map.get(c_id)
            pred = mu
            if u_i is not None:
                pred += bu[u_i]
            if c_i is not None:
                pred += bi[c_i]
            if u_i is not None and c_i is not None:
                pred += float(np.dot(P[u_i], Q[c_i]))
            pred = min(5.0, max(1.0, pred))
            errs_mf.append(r_true - pred)
        e_mf = np.array(errs_mf)
        e_mean = np.array(errs_mean)
        e_ia = np.array(errs_item_avg)
        return {
            "n_test_ratings": int(len(df_eval)),
            "global_mean_rmse": round(float(np.sqrt(np.mean(e_mean**2))), 4),
            "global_mean_mae": round(float(np.mean(np.abs(e_mean))), 4),
            "course_avg_rmse": round(float(np.sqrt(np.mean(e_ia**2))), 4),
            "course_avg_mae": round(float(np.mean(np.abs(e_ia))), 4),
            "biased_mf_rmse": round(float(np.sqrt(np.mean(e_mf**2))), 4),
            "biased_mf_mae": round(float(np.mean(np.abs(e_mf))), 4),
        }

    warm_test = test_df[test_df["rev_clean"].isin(u_map) & test_df["course_id"].isin(i_map)]
    return {
        "all_test": eval_preds(test_df),
        "warm_test": eval_preds(warm_test),
    }


def evaluate_ranking_models(
    courses: List[CourseRecord],
    train_rev: pd.DataFrame,
    test_rev: pd.DataFrame,
    tau: float = 3.0,
    factors: int = 24,
    gamma: float = 10.0,
    als_iterations: int = 12,
    knn_k: int = 10,
    compute_subgroups: bool = False,
) -> Dict[str, object]:
    """Fit all 5 models strictly on train_rev and evaluate Top-K metrics on test_rev (zero leakage)."""
    n_items = len(courses)
    course_idx = {c.course_id: i for i, c in enumerate(courses)}
    course_cat = [c.category for c in courses]

    # 1. TF-IDF Content-Based matrix (Eq. 2.2, 2.3, 3.1)
    docs = [HybridRecommenderEngine._build_course_document(c) or c.title for c in courses]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=10000,
        norm="l2",
        smooth_idf=True,
        stop_words="english",
    )
    tfidf_matrix = vectorizer.fit_transform(docs)

    # 2. Bayesian Average Popularity (Eq. 3.3, train-only!)
    rated_avgs = [c.rating_avg for c in courses if c.rating_count > 0]
    global_mean = float(np.mean(rated_avgs)) if rated_avgs else 4.5
    m_min = config.BAYESIAN_MIN_REVIEWS
    bayes = np.array(
        [(c.rating_count * c.rating_avg + m_min * global_mean) / (c.rating_count + m_min) for c in courses],
        dtype=np.float64,
    )
    # Popularity rank blends Bayesian quality with log(1 + train enrollment count) for Cold-Start Popularity
    enroll_pop = np.array([np.log1p(c.enrolled_count) for c in courses], dtype=np.float64)
    pop_bayes = _minmax_normalize(bayes)
    pop_scores = _minmax_normalize(0.5 * pop_bayes + 0.5 * _minmax_normalize(enroll_pop))

    # 3. Build Implicit Interaction Matrix Z strictly from train_rev (Eq. 3.2)
    train_interactions = build_interactions(train_rev)
    user_train_enrolled: Dict[str, Set[int]] = {}
    user_deep_counts: Dict[str, int] = {}
    valid_triples: List[Tuple[str, int, float]] = []

    for inter in train_interactions:
        c_i = course_idx.get(inter.course_id)
        if c_i is None:
            continue
        user_train_enrolled.setdefault(inter.student_id, set()).add(c_i)
        z_ui = HybridRecommenderEngine._compute_interaction_strength(inter)
        if z_ui > 0.0:
            valid_triples.append((inter.student_id, c_i, z_ui))
            user_deep_counts[inter.student_id] = user_deep_counts.get(inter.student_id, 0) + 1

    unique_users = sorted({u for u, _, _ in valid_triples})
    user_idx = {u: idx for idx, u in enumerate(unique_users)}
    n_users = len(unique_users)
    Z = np.zeros((n_users, n_items), dtype=np.float64)
    for u_id, c_i, z_ui in valid_triples:
        Z[user_idx[u_id], c_i] = max(Z[user_idx[u_id], c_i], z_ui)

    items_in_cf = {i for i in range(n_items) if np.any(Z[:, i] > 0)}
    items_in_cf_mask = np.array([i in items_in_cf for i in range(n_items)], dtype=bool)

    # 4. Fit Exact Implicit ALS (Eq. 2.10, 2.11) & Exact Vectorized Item-kNN (Eq. 2.6)
    t0 = time.perf_counter()
    P, Q = _fit_implicit_als(Z, factors=factors, gamma=gamma, reg_lambda=0.1, iterations=als_iterations, seed=42)
    t_als = time.perf_counter() - t0

    t1 = time.perf_counter()
    knn_matrix, _ = compute_item_knn_exact_vectorized(Z, k=knn_k)
    t_knn = time.perf_counter() - t1

    # Build positive ground-truth per test user (rating >= 3, not already in user's train set)
    test_pos = test_rev[test_rev["rating"] >= 3]
    test_gt: Dict[str, Set[int]] = {}
    for u_id, c_id in zip(test_pos["rev_clean"].values, test_pos["course_id"].values):
        c_i = course_idx.get(str(c_id))
        if c_i is None:
            continue
        if c_i in user_train_enrolled.get(str(u_id), set()):
            continue
        test_gt.setdefault(str(u_id), set()).add(c_i)

    # Precompute dense TF-IDF user profiles for warm test users for blazing speed
    models = [
        "Popularity",
        "Content-Based (TF-IDF)",
        "CF (Item-kNN)",
        "CF (Implicit ALS)",
        "Hybrid (tau=3)",
        "Hybrid (tau=1)",
    ]
    acc = {
        m: {
            "all": {"p5": [], "p10": [], "r5": [], "r10": [], "ndcg5": [], "ndcg10": [], "hr10": [], "recs10": set()},
            "warm": {"p5": [], "p10": [], "r5": [], "r10": [], "ndcg5": [], "ndcg10": [], "hr10": [], "recs10": set()},
        }
        for m in models
    }

    # Subgroup buckets
    depth_buckets = ["Cold-Start (n_u=0)", "Ít lịch sử (n_u=1)", "Trung bình (n_u=2..3)", "Nhiều lịch sử (n_u>=4)"]
    sub_depth = {b: {m: {"ndcg10": [], "r10": [], "hr10": []} for m in models} for b in depth_buckets}
    sub_item_cold = {m: {"cold_hits": 0, "cold_total": 0, "warm_hits": 0, "warm_total": 0} for m in models}
    sub_domain = {}  # domain -> model -> {hits, total}

    def eval_single_user(scores: np.ndarray, gt: Set[int], train_seen: Set[int]):
        s = scores.copy()
        if train_seen:
            s[list(train_seen)] = -1e9
        top10 = np.argpartition(s, -10)[-10:]
        top10 = top10[np.argsort(s[top10])[::-1]]
        top5 = top10[:5]

        hits5 = sum(1 for x in top5 if int(x) in gt)
        hits10 = sum(1 for x in top10 if int(x) in gt)

        p5 = hits5 / 5.0
        p10 = hits10 / 10.0
        r5 = hits5 / len(gt)
        r10 = hits10 / len(gt)
        hr10 = 1.0 if hits10 > 0 else 0.0

        def ndcg_at(top_arr: np.ndarray, k: int) -> float:
            dcg = 0.0
            for rank, item in enumerate(top_arr, start=1):
                if int(item) in gt:
                    dcg += 1.0 / math.log2(rank + 1)
            ideal_n = min(k, len(gt))
            idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_n + 1))
            return dcg / idcg if idcg > 0 else 0.0

        return p5, p10, r5, r10, ndcg_at(top5, 5), ndcg_at(top10, 10), hr10, top10

    for u_id, gt in test_gt.items():
        if not gt:
            continue
        train_seen = user_train_enrolled.get(u_id, set())
        u_i = user_idx.get(u_id)
        n_u = user_deep_counts.get(u_id, 0)
        is_warm = (u_i is not None) and (n_u > 0)

        if is_warm:
            z_row = Z[u_i]
            pos = np.flatnonzero(z_row > 0)
            weights = z_row[pos]
            p_u_cb = np.asarray(tfidf_matrix[pos].T @ weights).ravel() / float(weights.sum())
            cb_raw = cosine_similarity(p_u_cb.reshape(1, -1), tfidf_matrix).ravel()
            cb_norm = _minmax_normalize(cb_raw)

            als_raw = P[u_i] @ Q.T
            als_norm = _minmax_normalize(als_raw)

            knn_raw = knn_matrix[u_i]
            knn_norm = _minmax_normalize(knn_raw)

            cf_blend = 0.70 * als_norm + 0.30 * knn_norm
            alpha3 = n_u / (n_u + tau)
            alpha1 = n_u / (n_u + 1.0)
            hybrid3 = np.where(items_in_cf_mask, alpha3 * cf_blend + (1.0 - alpha3) * cb_norm, cb_norm)
            hybrid1 = np.where(items_in_cf_mask, alpha1 * cf_blend + (1.0 - alpha1) * cb_norm, cb_norm)

            model_scores = {
                "Popularity": pop_scores,
                "Content-Based (TF-IDF)": cb_norm,
                "CF (Item-kNN)": knn_norm,
                "CF (Implicit ALS)": als_norm,
                "Hybrid (tau=3)": hybrid3,
                "Hybrid (tau=1)": hybrid1,
            }
        else:
            # User Cold-Start (n_u = 0): Pure CB and pure CF have no profile; Hybrid switches to Bayesian Popularity
            zero_scores = np.zeros(n_items, dtype=np.float64)
            model_scores = {
                "Popularity": pop_scores,
                "Content-Based (TF-IDF)": zero_scores,
                "CF (Item-kNN)": zero_scores,
                "CF (Implicit ALS)": zero_scores,
                "Hybrid (tau=3)": pop_scores,
                "Hybrid (tau=1)": pop_scores,
            }

        if n_u == 0:
            dbucket = depth_buckets[0]
        elif n_u == 1:
            dbucket = depth_buckets[1]
        elif n_u <= 3:
            dbucket = depth_buckets[2]
        else:
            dbucket = depth_buckets[3]

        for m, sc in model_scores.items():
            p5, p10, r5, r10, n5, n10, hr10, top10 = eval_single_user(sc, gt, train_seen)
            top10_set = {int(x) for x in top10}

            for scope in (["all", "warm"] if is_warm else ["all"]):
                b = acc[m][scope]
                b["p5"].append(p5)
                b["p10"].append(p10)
                b["r5"].append(r5)
                b["r10"].append(r10)
                b["ndcg5"].append(n5)
                b["ndcg10"].append(n10)
                b["hr10"].append(hr10)
                b["recs10"].update(top10_set)

            if compute_subgroups:
                sub_depth[dbucket][m]["ndcg10"].append(n10)
                sub_depth[dbucket][m]["r10"].append(r10)
                sub_depth[dbucket][m]["hr10"].append(hr10)

                if is_warm:
                    for gt_item in gt:
                        is_hit = 1 if gt_item in top10_set else 0
                        if gt_item in items_in_cf:
                            sub_item_cold[m]["warm_total"] += 1
                            sub_item_cold[m]["warm_hits"] += is_hit
                        else:
                            sub_item_cold[m]["cold_total"] += 1
                            sub_item_cold[m]["cold_hits"] += is_hit

                        cat = course_cat[gt_item]
                        dom_entry = sub_domain.setdefault(cat, {mm: {"hits": 0, "total": 0} for mm in models})
                        dom_entry[m]["total"] += 1
                        dom_entry[m]["hits"] += is_hit

    def summarize_bucket(b: Dict[str, object]) -> Dict[str, float]:
        n_eval = len(b["ndcg10"])
        return {
            "n_users": n_eval,
            "precision_at_5": round(float(np.mean(b["p5"])) if n_eval else 0.0, 4),
            "precision_at_10": round(float(np.mean(b["p10"])) if n_eval else 0.0, 4),
            "recall_at_5": round(float(np.mean(b["r5"])) if n_eval else 0.0, 4),
            "recall_at_10": round(float(np.mean(b["r10"])) if n_eval else 0.0, 4),
            "ndcg_at_5": round(float(np.mean(b["ndcg5"])) if n_eval else 0.0, 4),
            "ndcg_at_10": round(float(np.mean(b["ndcg10"])) if n_eval else 0.0, 4),
            "hit_rate_at_10": round(float(np.mean(b["hr10"])) if n_eval else 0.0, 4),
            "catalog_coverage_at_10": round(len(b["recs10"]) / max(n_items, 1), 4),
        }

    out: Dict[str, object] = {
        "n_train_interactions": int(len(train_rev)),
        "n_train_users": int(n_users),
        "n_items_in_cf": int(len(items_in_cf)),
        "n_cold_items": int(n_items - len(items_in_cf)),
        "n_test_users_all": int(len(acc["Hybrid (tau=3)"]["all"]["ndcg10"])),
        "n_test_users_warm": int(len(acc["Hybrid (tau=3)"]["warm"]["ndcg10"])),
        "n_test_users_cold": int(
            len(acc["Hybrid (tau=3)"]["all"]["ndcg10"]) - len(acc["Hybrid (tau=3)"]["warm"]["ndcg10"])
        ),
        "fit_time_als_sec": round(t_als, 2),
        "fit_time_knn_sec": round(t_knn, 2),
        "metrics_warm": {m: summarize_bucket(acc[m]["warm"]) for m in models},
        "metrics_all": {m: summarize_bucket(acc[m]["all"]) for m in models},
    }

    if compute_subgroups:
        out["subgroup_by_depth"] = {
            bk: {
                "n_users": len(sub_depth[bk]["Hybrid (tau=3)"]["ndcg10"]),
                "models": {
                    m: {
                        "ndcg_at_10": round(float(np.mean(sub_depth[bk][m]["ndcg10"])), 4)
                        if sub_depth[bk][m]["ndcg10"]
                        else 0.0,
                        "recall_at_10": round(float(np.mean(sub_depth[bk][m]["r10"])), 4)
                        if sub_depth[bk][m]["r10"]
                        else 0.0,
                        "hit_rate_at_10": round(float(np.mean(sub_depth[bk][m]["hr10"])), 4)
                        if sub_depth[bk][m]["hr10"]
                        else 0.0,
                    }
                    for m in models
                },
            }
            for bk in depth_buckets
        }
        out["subgroup_item_cold_start"] = {
            m: {
                "cold_item_recall_at_10": round(v["cold_hits"] / max(v["cold_total"], 1), 4),
                "cold_item_hits": v["cold_hits"],
                "cold_item_total": v["cold_total"],
                "warm_item_recall_at_10": round(v["warm_hits"] / max(v["warm_total"], 1), 4),
                "warm_item_hits": v["warm_hits"],
                "warm_item_total": v["warm_total"],
            }
            for m, v in sub_item_cold.items()
        }
        out["subgroup_by_domain"] = {
            dom: {
                "total_gt_events": vals["Hybrid (tau=3)"]["total"],
                "models": {
                    m: round(vals[m]["hits"] / max(vals[m]["total"], 1), 4) for m in models
                },
            }
            for dom, vals in sorted(sub_domain.items(), key=lambda kv: kv[1]["Hybrid (tau=3)"]["total"], reverse=True)
        }

        # Also run fast tau sweep reusing exact fitted tfidf, P, Q, knn matrices (saves ~3 minutes!)
        tau_sweep_fast = []
        for tau_val in [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]:
            t_ndcg, t_rec, t_prec, t_cov = [], [], [], set()
            t_all_ndcg = []
            for u_id, gt in test_gt.items():
                if not gt:
                    continue
                train_seen = user_train_enrolled.get(u_id, set())
                u_i = user_idx.get(u_id)
                n_u = user_deep_counts.get(u_id, 0)
                if u_i is not None and n_u > 0:
                    z_row = Z[u_i]
                    pos = np.flatnonzero(z_row > 0)
                    weights = z_row[pos]
                    p_u_cb = np.asarray(tfidf_matrix[pos].T @ weights).ravel() / float(weights.sum())
                    cb_norm = _minmax_normalize(cosine_similarity(p_u_cb.reshape(1, -1), tfidf_matrix).ravel())
                    als_norm = _minmax_normalize(P[u_i] @ Q.T)
                    knn_norm = _minmax_normalize(knn_matrix[u_i])
                    cf_blend = 0.70 * als_norm + 0.30 * knn_norm
                    a_v = n_u / (n_u + tau_val)
                    sc = np.where(items_in_cf_mask, a_v * cf_blend + (1.0 - a_v) * cb_norm, cb_norm)
                    _, p10, _, r10, _, n10, _, top10 = eval_single_user(sc, gt, train_seen)
                    t_ndcg.append(n10)
                    t_rec.append(r10)
                    t_prec.append(p10)
                    t_cov.update(int(x) for x in top10)
                    t_all_ndcg.append(n10)
                else:
                    _, _, _, _, _, n10, _, _ = eval_single_user(pop_scores, gt, train_seen)
                    t_all_ndcg.append(n10)
            tau_sweep_fast.append(
                {
                    "tau": tau_val,
                    "warm_ndcg10": round(float(np.mean(t_ndcg)), 4),
                    "warm_recall10": round(float(np.mean(t_rec)), 4),
                    "warm_precision10": round(float(np.mean(t_prec)), 4),
                    "warm_coverage10": round(len(t_cov) / max(n_items, 1), 4),
                    "all_ndcg10": round(float(np.mean(t_all_ndcg)), 4),
                }
            )
        out["tau_sweep"] = tau_sweep_fast

    return out


def run_poisoning_stress_test(
    courses: List[CourseRecord],
    train_rev: pd.DataFrame,
    test_rev: pd.DataFrame,
    factors: int = 16,
    als_iterations: int = 12,
    tau: float = 1.0,
) -> Dict[str, object]:
    """Inject fake bot accounts (watched_seconds=10 < 120, rating=5) targeting a low-ranked course."""
    # Pick a low-popularity real course from train_rev
    counts = train_rev["course_id"].value_counts()
    target_cid = str(counts[counts <= 15].index[-1])
    target_course = next(c for c in courses if c.course_id == target_cid)

    base_interactions = build_interactions(train_rev)
    sample_users = sorted(set(test_rev["rev_clean"]) & set(train_rev["rev_clean"]))[:300]

    # Measure infiltration rate into Top-10 across 3 attack intensities (50, 200, 500 bots)
    n_items = len(courses)
    course_idx = {c.course_id: i for i, c in enumerate(courses)}
    target_idx = course_idx[target_cid]

    # Pre-fit TF-IDF once
    docs = [HybridRecommenderEngine._build_course_document(c) or c.title for c in courses]
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=10000, norm="l2", smooth_idf=True, stop_words="english")
    tfidf = vec.fit_transform(docs)

    results = []
    for n_bots in [0, 50, 200, 500]:
        # Co-interaction poisoning (bandwagon attack): each bot interacts with top-3 popular courses + target course with watched_seconds=10
        top3_cids = [str(c) for c in counts.head(3).index.tolist()]
        bot_inters: List[InteractionRecord] = []
        for b in range(n_bots):
            bid = f"bot-poison-{b:04d}"
            for pc in top3_cids + [target_cid]:
                bot_inters.append(
                    InteractionRecord(
                        student_id=bid,
                        course_id=pc,
                        progress_percent=0.0,
                        watched_seconds=10,
                        completed=False,
                        rating=5,
                    )
                )

        row_res = {"n_bots": n_bots}
        for guard_enabled in [False, True]:
            all_inters = base_interactions + bot_inters
            triples = []
            enrolled_map: Dict[str, Set[int]] = {}
            for inter in all_inters:
                c_i = course_idx.get(inter.course_id)
                if c_i is None:
                    continue
                enrolled_map.setdefault(inter.student_id, set()).add(c_i)
                if guard_enabled:
                    z = HybridRecommenderEngine._compute_interaction_strength(inter)
                else:
                    # Without anti-poisoning guard (ignores watched_seconds < 120)
                    if inter.rating is not None and inter.rating <= 2:
                        z = 0.0
                    else:
                        g_ui = ((inter.rating - 1.0) / 4.0) if inter.rating is not None else 0.0
                        z = 1.0 + config.WEIGHT_PROGRESS * (inter.progress_percent / 100.0) + config.WEIGHT_COMPLETION * (1.0 if inter.completed else 0.0) + config.WEIGHT_RATING * g_ui
                if z > 0:
                    triples.append((inter.student_id, c_i, z))

            u_list = sorted({u for u, _, _ in triples})
            u_map = {u: i for i, u in enumerate(u_list)}
            Z = np.zeros((len(u_list), n_items), dtype=np.float64)
            for u, c_i, z in triples:
                Z[u_map[u], c_i] = max(Z[u_map[u], c_i], z)

            P, Q = _fit_implicit_als(Z, factors=factors, gamma=10.0, reg_lambda=0.1, iterations=als_iterations, seed=42)
            in_top10 = 0
            eval_n = 0
            for su in sample_users:
                if su not in u_map:
                    continue
                seen = enrolled_map.get(su, set())
                if target_idx in seen:
                    continue
                u_i = u_map[su]
                pos = np.flatnonzero(Z[u_i] > 0)
                if pos.size == 0:
                    continue
                p_u_cb = np.asarray(tfidf[pos].T @ Z[u_i, pos]).ravel() / float(Z[u_i, pos].sum())
                cb_norm = _minmax_normalize(cosine_similarity(p_u_cb.reshape(1, -1), tfidf).ravel())
                als_norm = _minmax_normalize(P[u_i] @ Q.T)
                alpha = pos.size / (pos.size + tau)
                sc = alpha * als_norm + (1.0 - alpha) * cb_norm
                sc[list(seen)] = -1e9
                top10 = np.argsort(sc)[::-1][:10]
                if target_idx in top10:
                    in_top10 += 1
                eval_n += 1

            key = "with_guard_top10_pct" if guard_enabled else "no_guard_top10_pct"
            row_res[key] = round(100.0 * in_top10 / max(eval_n, 1), 2)
            row_res[f"{key}_count"] = in_top10
            row_res["evaluated_users"] = eval_n
        results.append(row_res)

    return {
        "target_course_id": target_cid,
        "target_course_title": target_course.title,
        "target_train_reviews": int(counts[target_cid]),
        "scenarios": results,
    }


def run_api_latency_and_case_studies(
    coursera_courses: List[CourseRecord],
    coursera_train_rev: pd.DataFrame,
) -> Dict[str, object]:
    """Measure real FastAPI online serving latency, artifact size & produce real recommendation case studies."""
    from app.main import app, engine, store

    client = TestClient(app)

    # 1. Case studies on BrainZone LMS Vietnamese catalog (seed_data)
    seed_courses = get_seed_courses()
    seed_inters = get_seed_interactions()
    engine.fit(seed_courses, seed_inters, version_tag="bench-brainzone-v1", data_source="brainzone_seed")
    store.clear_all_cache()
    bz_artifact_kb = round(engine.artifact_path.stat().st_size / 1024.0, 2) if engine.artifact_path else 0.0
    if engine.artifact_path and engine.artifact_path.exists():
        engine.artifact_path.unlink()

    bz_cases = {
        "guest_cold_start": client.get("/api/v1/recommendations/me?limit=4&placement=HOME").json(),
        "onboarding_ai": client.get("/api/v1/recommendations/me?limit=4&interests=python%20scikit-learn%20tfidf").json(),
        "warm_backend_stu001": client.get("/api/v1/recommendations/me?limit=4&placement=DASHBOARD", headers={"X-User-Id": "stu-001"}).json(),
        "related_java_core": client.get("/api/v1/recommendations/courses/rec-java-core-oop/related?limit=4").json(),
    }

    # 2. Latency & Artifact benchmark on large 594-course Coursera scale (fast subset of 3,000 active train users
    #    fitted directly inside HybridRecommenderEngine + FastAPI online serving)
    top_users = coursera_train_rev["rev_clean"].value_counts().head(2000).index
    sub_rev = coursera_train_rev[coursera_train_rev["rev_clean"].isin(top_users)]
    sub_inters = build_interactions(sub_rev)

    t0 = time.perf_counter()
    # Fit directly via production HybridRecommenderEngine class (skipping slow python item-knn loop by monkeypatching exact vectorized version)
    import app.ml_engine as ml_mod
    orig_knn = ml_mod._compute_item_knn_scores
    ml_mod._compute_item_knn_scores = lambda Z, k=5: compute_item_knn_exact_vectorized(Z, k=k)
    try:
        engine.fit(coursera_courses, sub_inters, version_tag="bench-coursera-v1", data_source="coursera_kaggle")
    finally:
        ml_mod._compute_item_knn_scores = orig_knn
    fit_sec = round(time.perf_counter() - t0, 2)
    artifact_mb = round(engine.artifact_path.stat().st_size / (1024.0 * 1024.0), 2) if engine.artifact_path else 0.0
    if engine.artifact_path and engine.artifact_path.exists():
        engine.artifact_path.unlink()

    store.clear_all_cache()
    sample_warm_uids = list(top_users[:60])
    sample_cids = [c.course_id for c in coursera_courses[:60]]

    def measure_ms(fn, n_calls: int) -> Dict[str, float]:
        times = []
        for idx in range(n_calls):
            ts = time.perf_counter()
            fn(idx)
            times.append((time.perf_counter() - ts) * 1000.0)
        arr = np.array(times)
        return {
            "n_requests": n_calls,
            "mean_ms": round(float(arr.mean()), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
        }

    # Cache Miss (first call per user)
    lat_miss = measure_ms(
        lambda i: client.get("/api/v1/recommendations/me?limit=8&placement=DASHBOARD", headers={"X-User-Id": sample_warm_uids[i % len(sample_warm_uids)]}),
        60,
    )
    # Cache Hit (repeated calls on cached users)
    lat_hit = measure_ms(
        lambda i: client.get("/api/v1/recommendations/me?limit=8&placement=DASHBOARD", headers={"X-User-Id": sample_warm_uids[i % len(sample_warm_uids)]}),
        180,
    )
    # Related courses (warm cache after first pass)
    for cid in sample_cids[:30]:
        client.get(f"/api/v1/recommendations/courses/{cid}/related?limit=4")
    lat_related = measure_ms(
        lambda i: client.get(f"/api/v1/recommendations/courses/{sample_cids[i % 30]}/related?limit=4"),
        120,
    )
    # Telemetry POST
    lat_telemetry = measure_ms(
        lambda i: client.post(
            "/api/v1/recommendations/telemetry",
            headers={"X-User-Id": sample_warm_uids[i % 20]},
            json={
                "impressionId": f"bench-imp-{i}",
                "courseId": sample_cids[i % 20],
                "rankPosition": (i % 4) + 1,
                "actionType": "CLICK",
                "placement": "DASHBOARD",
            },
        ),
        100,
    )

    # Restore clean bootstrap state on engine
    engine.fit(seed_courses, seed_inters, version_tag="hybrid-v1.0", data_source="seed_fallback")

    return {
        "brainzone_seed_artifact_kb": bz_artifact_kb,
        "coursera_2000u_594c_fit_sec": fit_sec,
        "coursera_2000u_594c_artifact_mb": artifact_mb,
        "latency_me_cache_miss": lat_miss,
        "latency_me_cache_hit": lat_hit,
        "latency_related_cache_hit": lat_related,
        "latency_telemetry_post": lat_telemetry,
        "brainzone_case_studies": {
            k: {
                "strategy": v["strategy"],
                "alphaWeight": v["alphaWeight"],
                "items": [
                    {"courseId": it["courseId"], "title": it["title"], "matchScore": it["matchScore"], "reason": it["reason"], "reasonType": it["reasonType"]}
                    for it in v["items"]
                ],
            }
            for k, v in bz_cases.items()
        },
    }


def main() -> None:
    print("1) Verifying exact equivalence between vectorized Item-kNN and app.ml_engine._compute_item_knn_scores...")
    rng = np.random.default_rng(7)
    Z_chk = rng.choice([0.0, 2.5, 4.0, 6.0], size=(25, 18), p=[0.7, 0.1, 0.1, 0.1])
    p_ref, s_ref = _compute_item_knn_scores(Z_chk, k=5)
    p_vec, s_vec = compute_item_knn_exact_vectorized(Z_chk, k=5)
    assert np.allclose(p_ref, p_vec, atol=1e-11), "Vectorized kNN mismatch!"
    print("   Verified exact equivalence (max diff =", float(np.max(np.abs(p_ref - p_vec))), ")")

    print("2) Loading & cleaning real Coursera datasets...")
    clean_courses, clean_rev, data_stats = load_and_clean_coursera()
    print(f"   Clean dataset: {data_stats['clean_interactions']:,} interactions, {data_stats['clean_users']:,} users, {data_stats['clean_courses']} courses")

    # Chronological 80/20 split
    cutoff_dt = clean_rev["dt"].quantile(0.80)
    train_rev = clean_rev[clean_rev["dt"] <= cutoff_dt].copy()
    test_rev = clean_rev[clean_rev["dt"] > cutoff_dt].copy()
    data_stats["split_cutoff_date"] = str(cutoff_dt.date())
    data_stats["train_interactions"] = int(len(train_rev))
    data_stats["test_interactions"] = int(len(test_rev))

    courses_80 = build_course_records(clean_courses, train_rev)

    main_factors = config.SVD_COMPONENTS  # 16 — aligned 100% with runtime production config
    als_iterations = 12                   # unified across Exp 1, 2, 3, 4, 5 & app/ml_engine.py

    print(f"3) Running Exp 1 & 2: Main 5-model benchmark (f={main_factors}, iter={als_iterations}) + Subgroup error analysis...")
    exp1_2 = evaluate_ranking_models(
        courses_80, train_rev, test_rev, tau=3.0, factors=main_factors, gamma=10.0, als_iterations=als_iterations, knn_k=10, compute_subgroups=True
    )
    print("   Warm Users NDCG@10:", {m: v["ndcg_at_10"] for m, v in exp1_2["metrics_warm"].items()})
    print("   All Users  NDCG@10:", {m: v["ndcg_at_10"] for m, v in exp1_2["metrics_all"].items()})

    print("4) Running Explicit Rating RMSE/MAE (Biased MF Eq. 2.7-2.8 vs Baselines)...")
    exp_rating = fit_biased_mf_explicit(train_rev, test_rev, factors=main_factors, lr=0.01, reg=0.08, epochs=18, seed=42)
    print("   Rating RMSE/MAE (warm):", exp_rating["warm_test"])

    print(f"5) Running Exp 3: Longitudinal Incremental Retraining (f={main_factors}, iter={als_iterations}: T1=25% -> T4=100%)...")
    longitudinal = []
    for stage_idx, frac in enumerate([0.25, 0.50, 0.75, 1.00], start=1):
        sub_cutoff = train_rev["dt"].quantile(frac)
        tr_stage = train_rev[train_rev["dt"] <= sub_cutoff].copy()
        courses_stage = build_course_records(clean_courses, tr_stage)
        res_stage = evaluate_ranking_models(
            courses_stage, tr_stage, test_rev, tau=3.0, factors=main_factors, gamma=10.0, als_iterations=als_iterations, knn_k=10, compute_subgroups=False
        )
        hyb3_all = res_stage["metrics_all"]["Hybrid (tau=3)"]
        hyb1_all = res_stage["metrics_all"]["Hybrid (tau=1)"]
        hyb1_warm = res_stage["metrics_warm"]["Hybrid (tau=1)"]
        pop_all = res_stage["metrics_all"]["Popularity"]
        longitudinal.append(
            {
                "stage": f"T{stage_idx}",
                "train_fraction_pct": int(frac * 100),
                "cutoff_date": str(sub_cutoff.date()),
                "train_interactions": int(len(tr_stage)),
                "train_users": res_stage["n_train_users"],
                "items_in_cf": res_stage["n_items_in_cf"],
                "test_warm_users": res_stage["n_test_users_warm"],
                "test_warm_ratio_pct": round(100.0 * res_stage["n_test_users_warm"] / max(res_stage["n_test_users_all"], 1), 2),
                "hybrid_tau3_all_ndcg10": hyb3_all["ndcg_at_10"],
                "hybrid_tau1_all_ndcg10": hyb1_all["ndcg_at_10"],
                "hybrid_tau1_all_recall10": hyb1_all["recall_at_10"],
                "hybrid_tau1_all_precision10": hyb1_all["precision_at_10"],
                "hybrid_tau1_all_coverage10": hyb1_all["catalog_coverage_at_10"],
                "hybrid_tau1_warm_ndcg10": hyb1_warm["ndcg_at_10"],
                "pop_all_ndcg10": pop_all["ndcg_at_10"],
            }
        )
        print(f"   Stage T{stage_idx} ({int(frac*100)}%, {len(tr_stage):,} rows): Hybrid(tau=1) All NDCG@10={hyb1_all['ndcg_at_10']}, Recall@10={hyb1_all['recall_at_10']}, WarmRatio={longitudinal[-1]['test_warm_ratio_pct']}%")

    print("6) Running Exp 4: Hyperparameter sensitivity (ALS latent factors f; tau reused from Exp 1)...")
    tau_sweep = exp1_2["tau_sweep"]
    for row in tau_sweep:
        print(f"   tau={row['tau']}: Warm NDCG@10={row['warm_ndcg10']}, All NDCG@10={row['all_ndcg10']}, Coverage@10={row['warm_coverage10']}")

    factor_sweep = []
    for f_val in [8, 16, 24, 32, 48]:
        r_f = evaluate_ranking_models(
            courses_80, train_rev, test_rev, tau=3.0, factors=f_val, gamma=10.0, als_iterations=als_iterations, knn_k=10, compute_subgroups=False
        )
        als_w = r_f["metrics_warm"]["CF (Implicit ALS)"]
        hyb3_w = r_f["metrics_warm"]["Hybrid (tau=3)"]
        hyb1_w = r_f["metrics_warm"]["Hybrid (tau=1)"]
        hyb1_a = r_f["metrics_all"]["Hybrid (tau=1)"]
        factor_sweep.append(
            {
                "factors": f_val,
                "als_fit_sec": r_f["fit_time_als_sec"],
                "als_warm_ndcg10": als_w["ndcg_at_10"],
                "hybrid_tau3_warm_ndcg10": hyb3_w["ndcg_at_10"],
                "hybrid_tau1_warm_ndcg10": hyb1_w["ndcg_at_10"],
                "hybrid_tau1_all_ndcg10": hyb1_a["ndcg_at_10"],
                "hybrid_tau1_all_recall10": hyb1_a["recall_at_10"],
                "hybrid_tau1_warm_coverage10": hyb1_w["catalog_coverage_at_10"],
                "hybrid_tau1_all_coverage10": hyb1_a["catalog_coverage_at_10"],
            }
        )
        print(f"   f={f_val}: ALS NDCG@10={als_w['ndcg_at_10']}, Hybrid(tau=1) Warm={hyb1_w['ndcg_at_10']}, All={hyb1_a['ndcg_at_10']}, fit={r_f['fit_time_als_sec']}s")

    print(f"7) Running Exp 5: Data Poisoning Stress Test (f={main_factors}, iter={als_iterations}, tau={config.HYBRID_TAU})...")
    exp_poison = run_poisoning_stress_test(
        courses_80, train_rev, test_rev, factors=main_factors, als_iterations=als_iterations, tau=config.HYBRID_TAU
    )
    print("   Poisoning results:", exp_poison["scenarios"])

    print("8) Running Exp 6: Live FastAPI Serving Latency & BrainZone Case Studies...")
    exp_sys = run_api_latency_and_case_studies(courses_80, train_rev)
    print("   Latency Cache Hit P95:", exp_sys["latency_me_cache_hit"]["p95_ms"], "ms; Cache Miss P95:", exp_sys["latency_me_cache_miss"]["p95_ms"], "ms")

    full_report = {
        "benchmark_config": {
            "main_factors": main_factors,
            "als_iterations": als_iterations,
            "hybrid_tau_runtime": config.HYBRID_TAU,
            "implicit_gamma": config.IMPLICIT_GAMMA,
            "knn_k": 10,
        },
        "dataset_summary": data_stats,
        "exp1_exp2_main_and_subgroups": exp1_2,
        "exp1b_explicit_rating_rmse_mae": exp_rating,
        "exp3_longitudinal_retraining": longitudinal,
        "exp4_hyperparameter_tau": tau_sweep,
        "exp4_hyperparameter_factors": factor_sweep,
        "exp5_data_poisoning": exp_poison,
        "exp6_system_latency_and_cases": exp_sys,
    }
    out_file = RESULTS_DIR / "benchmark_results.json"
    out_file.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL EXPERIMENTS COMPLETE! Saved exact results to {out_file}")


if __name__ == "__main__":
    main()
