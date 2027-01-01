"""Hybrid Course Recommender Engine — 1-to-1 implementation of the report's equations.

Equations implemented:
  - Eq. (2.2), (2.3), (2.4), (3.1): TF-IDF (scikit-learn smooth_idf) + Cosine + p_u^CB
  - Eq. (2.6): Item-based k-NN (positive neighbors N_k(u,i), denom > 0) on implicit matrix Z
  - Eq. (2.10), (2.11): Hu-Koren-Volinsky (2008) Implicit Feedback ALS with
    exact algebraic shortcut Q^T C^u Q = Q^T Q + Q^T (C^u - I_n) Q
  - Eq. (3.2): Implicit interaction strength z_ui with anti-poisoning guard
  - Eq. (3.3): Bayesian Average s_i^POP
  - Eq. (2.9), (3.4): 3-branch Hybrid (User Cold-Start, Item Cold-Start, Adaptive Weighted)
    with n_u = |{j in I_u : z_uj > 0 and e_uj >= 0.1}| and alpha(n_u) = n_u / (n_u + tau).
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .schemas import CourseRecord, InteractionRecord, RecommendedCourseDTO

# Curated bilingual Vietnamese + English stopwords for course metadata TF-IDF.
# Preserves all technical identifiers (java, sql, ai, ml, ui, ux, ci, cd, c++, etc.).
BILINGUAL_STOPWORDS: List[str] = sorted(
    {
        # Vietnamese function words
        "và", "của", "cho", "với", "các", "những", "được", "trong", "trên", "dưới",
        "từ", "đến", "một", "là", "có", "không", "này", "đó", "khi", "theo", "về",
        "tại", "qua", "cùng", "như", "bằng", "sau", "trước", "giữa", "hoặc", "hay",
        "cũng", "đã", "đang", "sẽ", "để", "nhiều", "hơn", "nhất", "rất", "bạn", "học",
        "khóa", "bài", "chương", "phần", "cách", "việc", "người", "dùng", "giúp",
        # English function words
        "the", "and", "for", "with", "from", "this", "that", "these", "those", "you",
        "your", "will", "into", "using", "use", "used", "are", "was", "were", "have",
        "has", "had", "can", "could", "should", "would", "about", "through", "between",
        "how", "what", "when", "where", "which", "who", "why", "all", "any", "each",
        "more", "most", "other", "some", "such", "than", "then", "too", "very", "also",
        "course", "courses", "learn", "learning", "introduction", "module", "week",
    }
)


def _minmax_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-9:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def _fit_implicit_als(
    Z: np.ndarray,
    factors: int,
    gamma: float,
    reg_lambda: float = 0.1,
    iterations: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Hu, Koren & Volinsky (2008) Implicit ALS solver (Eq. 2.10 & 2.11).

    Uses the algebraic identity:
      Q^T C^u Q = Q^T Q + Q^T (C^u - I_n) Q
    where C^u = diag(1 + gamma * z_u) and rho_ui = 1 if z_ui > 0 else 0.
    """
    n_users, n_items = Z.shape
    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, 0.1, size=(n_users, factors))
    Q = rng.normal(0.0, 0.1, size=(n_items, factors))
    eye_f = np.eye(factors, dtype=float)

    rho = (Z > 0).astype(float)
    C_minus_I = gamma * Z

    for _ in range(iterations):
        QtQ = Q.T @ Q
        for u in range(n_users):
            c_u_diff = C_minus_I[u]
            nz = np.where(c_u_diff > 0)[0]
            if len(nz) == 0:
                P[u] = 0.0
                continue
            Q_nz = Q[nz]
            A = QtQ + (Q_nz.T * c_u_diff[nz]) @ Q_nz + reg_lambda * eye_f
            c_u_nz = 1.0 + c_u_diff[nz]
            b = Q_nz.T @ (c_u_nz * rho[u, nz])
            P[u] = np.linalg.solve(A, b)

        PtP = P.T @ P
        for i in range(n_items):
            c_i_diff = C_minus_I[:, i]
            nz = np.where(c_i_diff > 0)[0]
            if len(nz) == 0:
                Q[i] = 0.0
                continue
            P_nz = P[nz]
            A = PtP + (P_nz.T * c_i_diff[nz]) @ P_nz + reg_lambda * eye_f
            c_i_nz = 1.0 + c_i_diff[nz]
            b = P_nz.T @ (c_i_nz * rho[nz, i])
            Q[i] = np.linalg.solve(A, b)

    return P, Q


def _compute_user_knn_scores(z_row: np.ndarray, pos_item_sim: np.ndarray, k: int = 5) -> np.ndarray:
    """Exact vectorized Item-based k-NN prediction for a single user (Eq. 2.6, positive neighbors only)."""
    n_items = pos_item_sim.shape[0]
    preds = np.zeros(n_items, dtype=float)
    pos_items = np.flatnonzero(z_row > 0)
    if pos_items.size == 0:
        return preds

    z_u = z_row[pos_items]
    sub_sim = pos_item_sim[:, pos_items]
    if pos_items.size <= k:
        denom = sub_sim.sum(axis=1)
        mask = denom > 0
        preds[mask] = (sub_sim[mask] @ z_u) / denom[mask]
    else:
        top_idx = np.argpartition(sub_sim, -k, axis=1)[:, -k:]
        rows = np.arange(n_items)[:, None]
        top_sims = sub_sim[rows, top_idx]
        denom = top_sims.sum(axis=1)
        mask = denom > 0
        top_z = z_u[top_idx[mask]]
        preds[mask] = (top_sims[mask] * top_z).sum(axis=1) / denom[mask]
    return preds


def _compute_item_knn_scores(Z: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized Item-based k-NN on non-negative implicit matrix Z with positive neighbors only (Eq. 2.6)."""
    n_users, n_items = Z.shape
    item_sim = cosine_similarity(Z.T)
    np.fill_diagonal(item_sim, 0.0)
    pos_sim = np.maximum(item_sim, 0.0)
    preds = np.zeros((n_users, n_items), dtype=float)

    for u in range(n_users):
        preds[u] = _compute_user_knn_scores(Z[u], pos_sim, k=k)

    return preds, item_sim


class HybridRecommenderEngine:
    def __init__(self) -> None:
        self.model_version: str = "hybrid-v1.0"
        self.data_source: str = "seed_fallback"
        self.trained_at: datetime = datetime.now(timezone.utc)
        self.courses: List[CourseRecord] = []
        self.course_idx: Dict[str, int] = {}
        self.user_idx: Dict[str, int] = {}
        self.items_in_cf: Set[int] = set()
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[csr_matrix] = None
        self.cb_sim_matrix: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.Q: Optional[np.ndarray] = None
        self.item_cf_sim: Optional[np.ndarray] = None
        self.pos_item_cf_sim: Optional[np.ndarray] = None
        self.Z_matrix: Optional[np.ndarray] = None
        self.bayesian_scores: Optional[np.ndarray] = None
        self.user_deep_counts: Dict[str, int] = {}
        self.user_enrolled_map: Dict[str, Set[str]] = {}
        self.realtime_enrollments: Dict[str, Set[str]] = {}
        self.suspended_course_ids: Set[str] = set()
        self.offline_metrics: Dict[str, float] = {}
        self.artifact_path: Optional[Path] = None

    @staticmethod
    def _build_course_document(course: CourseRecord) -> str:
        """Eq. (3.1): Concatenate structured metadata & curriculum titles from courses/categories/chapters/lessons."""
        parts = [
            course.title,
            course.category,
            " ".join(course.skills_gained),
            " ".join(course.tools_used),
            course.short_description,
            " ".join(course.prerequisites),
            course.level,
            course.curriculum_text,
        ]
        return " ".join(p.strip() for p in parts if p and p.strip())

    @staticmethod
    def _compute_interaction_strength(inter: InteractionRecord) -> float:
        """Eq. (3.2) + Data Poisoning guard (watched_seconds < 120 ignored)."""
        if inter.watched_seconds < config.MIN_WATCHED_SECONDS_TRUST and not inter.completed:
            return 0.0
        if inter.rating is not None and inter.rating <= 2:
            return 0.0
        e_ui = min(max(inter.progress_percent, 0.0), 100.0) / 100.0
        f_ui = 1.0 if inter.completed else 0.0
        g_ui = ((inter.rating - 1.0) / 4.0) if inter.rating is not None else 0.0
        return 1.0 + config.WEIGHT_PROGRESS * e_ui + config.WEIGHT_COMPLETION * f_ui + config.WEIGHT_RATING * g_ui

    def mark_realtime_enrollment(self, student_id: str, course_id: str) -> None:
        self.realtime_enrollments.setdefault(student_id, set()).add(course_id)

    def mark_course_suspended(self, course_id: str) -> None:
        self.suspended_course_ids.add(course_id)

    def get_realtime_excluded_courses(self, student_id: Optional[str]) -> Set[str]:
        excluded = set(self.suspended_course_ids)
        if student_id:
            excluded |= self.user_enrolled_map.get(student_id, set())
            excluded |= self.realtime_enrollments.get(student_id, set())
        return excluded

    def fit(
        self,
        all_courses: Sequence[CourseRecord],
        interactions: Sequence[InteractionRecord],
        version_tag: Optional[str] = None,
        data_source: str = "seed_fallback",
    ) -> Dict[str, float]:
        self.data_source = data_source
        self.suspended_course_ids = {c.course_id for c in all_courses if c.status != "PUBLISHED"}
        self.courses = [c for c in all_courses if c.status == "PUBLISHED"]
        self.course_idx = {c.course_id: idx for idx, c in enumerate(self.courses)}
        n_items = len(self.courses)

        if n_items == 0:
            self.user_idx = {}
            self.items_in_cf = set()
            self.vectorizer = None
            self.tfidf_matrix = None
            self.cb_sim_matrix = np.zeros((0, 0), dtype=float)
            self.P = np.zeros((0, 1), dtype=float)
            self.Q = np.zeros((0, 1), dtype=float)
            self.item_cf_sim = np.zeros((0, 0), dtype=float)
            self.pos_item_cf_sim = np.zeros((0, 0), dtype=float)
            self.Z_matrix = np.zeros((0, 0), dtype=float)
            self.bayesian_scores = np.zeros((0,), dtype=float)
            self.user_deep_counts = {}
            self.user_enrolled_map = {}
            self.offline_metrics = {
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "ndcg_at_k": 0.0,
                "catalog_coverage": 0.0,
            }
            self.trained_at = datetime.now(timezone.utc)
            self.model_version = version_tag or f"hybrid-empty-{self.trained_at.strftime('%Y%m%d%H%M%S')}"
            self.artifact_path = None
            return self.offline_metrics

        # 1. Content-Based branch: TF-IDF (Eq. 2.2) with bilingual VI/EN stopwords + Cosine Similarity (Eq. 2.3)
        docs = [self._build_course_document(c) or c.title for c in self.courses]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=10000,
            norm="l2",
            smooth_idf=True,
            stop_words=BILINGUAL_STOPWORDS,
        )
        try:
            self.tfidf_matrix = self.vectorizer.fit_transform(docs)
        except ValueError:
            # Fallback without stopword pruning if tiny catalog contains only stopword tokens
            self.vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=10000,
                norm="l2",
                smooth_idf=True,
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(docs)
        self.cb_sim_matrix = cosine_similarity(self.tfidf_matrix)

        # 2. Bayesian Average popularity s_i^POP (Eq. 3.3)
        rated_avgs = [c.rating_avg for c in self.courses if c.rating_count > 0]
        global_mean = float(np.mean(rated_avgs)) if rated_avgs else 4.5
        m_min = config.BAYESIAN_MIN_REVIEWS
        bayes = np.array(
            [
                (c.rating_count * c.rating_avg + m_min * global_mean) / (c.rating_count + m_min)
                for c in self.courses
            ],
            dtype=float,
        )
        # Tie-breaker with log(1 + enrolled_count) when all ratings are equal (common on freshly seeded DB)
        if np.max(bayes) - np.min(bayes) < 1e-9:
            enroll_signal = np.array([np.log1p(max(c.enrolled_count, 0)) for c in self.courses], dtype=float)
            self.bayesian_scores = _minmax_normalize(enroll_signal)
        else:
            self.bayesian_scores = _minmax_normalize(bayes)

        # 3. Implicit Feedback matrix Z = [z_ui] (Eq. 3.2) & exact n_u definition
        self.user_enrolled_map = {}
        self.user_deep_counts = {}
        valid_interactions: List[Tuple[str, int, float]] = []

        for inter in interactions:
            if inter.course_id not in self.course_idx:
                continue
            self.user_enrolled_map.setdefault(inter.student_id, set()).add(inter.course_id)
            z_ui = self._compute_interaction_strength(inter)
            if z_ui > 0.0:
                valid_interactions.append((inter.student_id, self.course_idx[inter.course_id], z_ui))
                if inter.progress_percent >= 10.0 or inter.completed:
                    self.user_deep_counts[inter.student_id] = self.user_deep_counts.get(inter.student_id, 0) + 1

        # Reconcile realtime enrollments into map (keep ones not yet flushed)
        for sid, cids in list(self.realtime_enrollments.items()):
            enrolled = self.user_enrolled_map.get(sid, set())
            remaining = cids - enrolled
            if remaining:
                self.realtime_enrollments[sid] = remaining
            else:
                self.realtime_enrollments.pop(sid, None)

        unique_users = sorted({u for u, _, _ in valid_interactions})
        self.user_idx = {u: idx for idx, u in enumerate(unique_users)}
        n_users = len(unique_users)

        self.Z_matrix = np.zeros((n_users, n_items), dtype=float)
        for u_id, i_idx, z_ui in valid_interactions:
            self.Z_matrix[self.user_idx[u_id], i_idx] = max(self.Z_matrix[self.user_idx[u_id], i_idx], z_ui)

        # Track I_CF = courses with at least 1 valid positive interaction
        self.items_in_cf = {i for i in range(n_items) if n_users > 0 and np.any(self.Z_matrix[:, i] > 0)}

        # 4. Collaborative Filtering: Exact Implicit ALS (Eq. 2.10, 2.11) + Item-kNN similarity (Eq. 2.6)
        # Keep only compact factors (P, Q) and item_cf_sim (n x n) instead of materializing an m x n dense matrix.
        if n_users >= 2 and len(self.items_in_cf) >= 2 and n_items >= 2:
            n_factors = max(1, min(config.SVD_COMPONENTS, n_users - 1, n_items - 1))
            self.P, self.Q = _fit_implicit_als(
                self.Z_matrix,
                factors=n_factors,
                gamma=config.IMPLICIT_GAMMA,
                reg_lambda=0.1,
                iterations=12,
            )
            self.item_cf_sim = cosine_similarity(self.Z_matrix.T)
            np.fill_diagonal(self.item_cf_sim, 0.0)
            self.pos_item_cf_sim = np.maximum(self.item_cf_sim, 0.0)
        else:
            self.P = np.zeros((max(n_users, 1), 1), dtype=float)
            self.Q = np.zeros((n_items, 1), dtype=float)
            self.item_cf_sim = np.zeros((n_items, n_items), dtype=float)
            self.pos_item_cf_sim = np.zeros((n_items, n_items), dtype=float)

        # 5. Offline Evaluation (skipping users with |I_u^test| == 0 per Eq. 2.13, 2.14)
        self.offline_metrics = self._evaluate_offline(k=min(4, max(1, n_items - 1)))

        self.trained_at = datetime.now(timezone.utc)
        self.model_version = version_tag or f"hybrid-v1.{self.trained_at.strftime('%Y%m%d%H%M%S')}"
        self.artifact_path = self.save_artifact()
        return self.offline_metrics

    def _compute_user_cf_norm(self, u_idx: int) -> np.ndarray:
        """Compute blended Implicit ALS (0.70) + Item-kNN (0.30) normalized CF scores on-the-fly for one user."""
        n_items = len(self.courses)
        if self.P is None or self.Q is None or self.Z_matrix is None or u_idx >= self.P.shape[0]:
            return np.zeros(n_items, dtype=float)
        als_u = self.P[u_idx] @ self.Q.T
        knn_u = (
            _compute_user_knn_scores(self.Z_matrix[u_idx], self.pos_item_cf_sim, k=5)
            if self.pos_item_cf_sim is not None and self.pos_item_cf_sim.size > 0
            else np.zeros(n_items, dtype=float)
        )
        blended = 0.70 * _minmax_normalize(als_u) + 0.30 * _minmax_normalize(knn_u)
        return _minmax_normalize(blended)

    def _evaluate_offline(self, k: int = 4) -> Dict[str, float]:
        if self.Z_matrix is None or self.Z_matrix.shape[0] == 0 or len(self.courses) < 2:
            return {"precision_at_k": 0.0, "recall_at_k": 0.0, "ndcg_at_k": 0.0, "catalog_coverage": 0.0}

        n_users, n_items = self.Z_matrix.shape
        precisions, recalls, ndcgs = [], [], []
        recommended_items: Set[int] = set()

        for u_idx in range(n_users):
            pos_items = np.where(self.Z_matrix[u_idx] > 0)[0]
            if len(pos_items) < 2:
                continue
            test_item = int(pos_items[-1])
            train_items = pos_items[:-1]

            weights = self.Z_matrix[u_idx, train_items]
            p_u_cb = np.asarray(self.tfidf_matrix[train_items].T @ weights).ravel() / np.sum(weights)
            cb_raw = cosine_similarity(p_u_cb.reshape(1, -1), self.tfidf_matrix).ravel()
            cb_norm = _minmax_normalize(cb_raw)
            cf_norm = self._compute_user_cf_norm(u_idx)

            n_u = len(train_items)
            alpha = n_u / (n_u + config.HYBRID_TAU)
            scores = np.array(
                [
                    alpha * cf_norm[i] + (1.0 - alpha) * cb_norm[i] if i in self.items_in_cf else cb_norm[i]
                    for i in range(n_items)
                ],
                dtype=float,
            )
            scores[train_items] = -1.0

            top_k = np.argsort(scores)[::-1][:k]
            recommended_items.update(int(i) for i in top_k)

            hit_positions = np.where(top_k == test_item)[0]
            if len(hit_positions) > 0:
                rank = int(hit_positions[0]) + 1
                precisions.append(1.0 / k)
                recalls.append(1.0)
                ndcgs.append(1.0 / np.log2(rank + 1))
            else:
                precisions.append(0.0)
                recalls.append(0.0)
                ndcgs.append(0.0)

        return {
            "precision_at_k": round(float(np.mean(precisions)) if precisions else 0.0, 4),
            "recall_at_k": round(float(np.mean(recalls)) if recalls else 0.0, 4),
            "ndcg_at_k": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
            "catalog_coverage": round(len(recommended_items) / max(n_items, 1), 4),
        }

    def save_artifact(self) -> Path:
        path = config.ARTIFACTS_DIR / f"{self.model_version}.joblib"
        payload = {
            "model_version": self.model_version,
            "data_source": self.data_source,
            "trained_at": self.trained_at,
            "course_ids": [c.course_id for c in self.courses],
            "vectorizer": self.vectorizer,
            "cb_sim_matrix": self.cb_sim_matrix,
            "P": self.P,
            "Q": self.Q,
            "item_cf_sim": self.item_cf_sim,
            "bayesian_scores": self.bayesian_scores,
            "offline_metrics": self.offline_metrics,
        }
        joblib.dump(payload, path, compress=3)
        return path

    def recommend_for_user(
        self,
        student_id: Optional[str],
        limit: int = 4,
        exclude_course_ids: Optional[Set[str]] = None,
        onboarding_interests: Optional[str] = None,
    ) -> Tuple[List[RecommendedCourseDTO], float, str]:
        """UC-REC-01: Exact 3-branch Hybrid Recommender (Eq. 2.9 & 3.4)."""
        n_items = len(self.courses)
        if n_items == 0:
            return [], 0.0, "EMPTY_CATALOG"

        exclude = set(exclude_course_ids or set())
        exclude |= self.get_realtime_excluded_courses(student_id)

        n_u = self.user_deep_counts.get(student_id or "", 0)
        alpha = round(n_u / (n_u + config.HYBRID_TAU), 4) if n_u > 0 else 0.0

        if student_id and student_id in self.user_idx and n_u > 0:
            u_i = self.user_idx[student_id]
            z_row = self.Z_matrix[u_i]
            pos = np.where(z_row > 0)[0]
            weights = z_row[pos]
            p_u_cb = np.asarray(self.tfidf_matrix[pos].T @ weights).ravel() / float(np.sum(weights))
            cb_raw = cosine_similarity(p_u_cb.reshape(1, -1), self.tfidf_matrix).ravel()
            cb_norm = _minmax_normalize(cb_raw)
            cf_norm = self._compute_user_cf_norm(u_i)

            final_scores = np.array(
                [
                    alpha * cf_norm[idx] + (1.0 - alpha) * cb_norm[idx] if idx in self.items_in_cf else cb_norm[idx]
                    for idx in range(n_items)
                ],
                dtype=float,
            )
            strategy = "HYBRID_ADAPTIVE"
            anchor_course = self.courses[int(pos[np.argmax(z_row[pos])])].title
        elif onboarding_interests and onboarding_interests.strip() and self.vectorizer is not None:
            p_u_0 = self.vectorizer.transform([onboarding_interests.strip()])
            cb_raw = cosine_similarity(p_u_0, self.tfidf_matrix).ravel()
            final_scores = _minmax_normalize(cb_raw)
            cb_norm = final_scores
            cf_norm = np.zeros(n_items, dtype=float)
            strategy = "COLD_START_ONBOARDING_CB"
            anchor_course = ""
        else:
            final_scores = self.bayesian_scores.copy()
            cb_norm = final_scores
            cf_norm = np.zeros(n_items, dtype=float)
            strategy = "COLD_START_BAYESIAN_POPULAR"
            anchor_course = ""

        ranked_indices = np.argsort(final_scores)[::-1]
        results: List[RecommendedCourseDTO] = []
        cat_counts: Dict[str, int] = {}
        eligible_count = sum(1 for c in self.courses if c.course_id not in exclude)

        for idx in ranked_indices:
            course = self.courses[int(idx)]
            if course.course_id in exclude:
                continue
            if cat_counts.get(course.category, 0) >= 2 and eligible_count > limit:
                continue
            cat_counts[course.category] = cat_counts.get(course.category, 0) + 1

            score_val = float(final_scores[idx])
            match_pct = int(min(98, max(78, round(78 + score_val * 19))))

            if strategy == "COLD_START_BAYESIAN_POPULAR":
                reason = f"Khóa học nổi bật ngành {course.category}"
                reason_type = "POPULAR"
            elif strategy == "COLD_START_ONBOARDING_CB":
                reason = f"Khớp chủ đề quan tâm ngành {course.category}"
                reason_type = "CONTENT"
            elif int(idx) not in self.items_in_cf:
                reason = f"Khóa học mới phù hợp hồ sơ {course.category}"
                reason_type = "CONTENT"
            elif cf_norm[idx] > cb_norm[idx] + 0.12:
                reason = "Học viên có lộ trình tương tự đã chọn"
                reason_type = "COLLABORATIVE"
            elif anchor_course:
                short_anchor = anchor_course.split("&")[0].strip()[:26]
                reason = f"Phù hợp sau khóa {short_anchor}"
                reason_type = "CONTENT" if alpha < 0.35 else "HYBRID"
            else:
                reason = f"Kỹ năng bổ trợ nhóm {course.category}"
                reason_type = "HYBRID"

            results.append(self._to_dto(course, reason, reason_type, match_pct))
            if len(results) >= limit:
                break

        # Item Cold-Start exploration slot: guarantee up to 1 relevant newly published course (i not in I_CF)
        # is surfaced when warm hybrid scoring with small tau would otherwise crowd it out.
        if (
            config.ENABLE_NEW_ITEM_EXPLORATION_SLOT
            and strategy == "HYBRID_ADAPTIVE"
            and limit >= 4
            and results
            and not any(self.course_idx.get(r.courseId, -1) not in self.items_in_cf for r in results)
        ):
            chosen_ids = {r.courseId for r in results}
            cold_candidates = [
                idx
                for idx in range(n_items)
                if idx not in self.items_in_cf
                and self.courses[idx].course_id not in exclude
                and self.courses[idx].course_id not in chosen_ids
                and float(cb_norm[idx]) >= config.ITEM_COLD_START_MIN_CB_SCORE
            ]
            if cold_candidates:
                best_new_idx = max(cold_candidates, key=lambda idx: float(cb_norm[idx]))
                new_course = self.courses[best_new_idx]
                new_match = int(min(96, max(78, round(78 + float(cb_norm[best_new_idx]) * 18))))
                new_dto = self._to_dto(
                    new_course,
                    f"Khóa học mới phù hợp hồ sơ {new_course.category}",
                    "CONTENT",
                    new_match,
                )
                if len(results) < limit:
                    results.append(new_dto)
                else:
                    results[-1] = new_dto

        return results, alpha, strategy

    def recommend_related_courses(
        self,
        course_id: str,
        limit: int = 4,
        exclude_course_ids: Optional[Set[str]] = None,
    ) -> Tuple[List[RecommendedCourseDTO], str]:
        if len(self.courses) == 0:
            return [], "EMPTY_CATALOG"

        exclude = set(exclude_course_ids or set())
        exclude.add(course_id)
        exclude |= self.suspended_course_ids

        if course_id not in self.course_idx:
            items, _, strategy = self.recommend_for_user(None, limit=limit, exclude_course_ids=exclude)
            return items, strategy

        src_idx = self.course_idx[course_id]
        src_course = self.courses[src_idx]
        cb_scores = self.cb_sim_matrix[src_idx]
        cf_scores = self.item_cf_sim[src_idx] if self.item_cf_sim is not None else np.zeros_like(cb_scores)
        combined = 0.65 * _minmax_normalize(cb_scores) + 0.35 * _minmax_normalize(cf_scores)

        ranked_indices = np.argsort(combined)[::-1]
        results: List[RecommendedCourseDTO] = []
        for idx in ranked_indices:
            course = self.courses[int(idx)]
            if course.course_id in exclude:
                continue
            match_pct = int(min(97, max(76, round(76 + float(combined[idx]) * 20))))
            if course.category == src_course.category and course.level != src_course.level:
                reason = f"Lộ trình nâng cấp từ {src_course.level_label}"
                rtype = "CONTENT"
            else:
                reason = f"Nội dung tương đồng với {src_course.title[:24]}"
                rtype = "HYBRID"
            results.append(self._to_dto(course, reason, rtype, match_pct))
            if len(results) >= limit:
                break

        return results, "ITEM_HYBRID_SIMILARITY"

    @staticmethod
    def _to_dto(
        course: CourseRecord,
        reason: str,
        reason_type: str,
        match_score: int,
    ) -> RecommendedCourseDTO:
        return RecommendedCourseDTO(
            courseId=course.course_id,
            title=course.title,
            category=course.category,
            level=course.level,
            levelLabel=course.level_label,
            instructor=course.instructor,
            thumbnailUrl=course.thumbnail_url,
            ratingAvg=course.rating_avg,
            ratingCount=course.rating_count,
            enrolledCount=course.enrolled_count,
            estimatedHours=course.estimated_hours,
            isFree=course.is_free,
            priceLabel=course.price_label,
            reason=reason,
            reasonType=reason_type,
            matchScore=match_score,
            accentBg=course.accent_bg,
            skills=course.skills_gained[:3],
        )
