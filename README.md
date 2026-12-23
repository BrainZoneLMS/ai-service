# BrainZone LMS — Recommendation Service (Port 8087)

Dịch vụ gợi ý khóa học cá nhân hóa (**Hybrid Course Recommender**) tích hợp trực tiếp với hệ sinh thái BrainZone LMS.

## Thuật toán & Kiến trúc
- **Content-Based Filtering:** `TfidfVectorizer(ngram_range=(1, 2))` + Cosine Similarity trên metadata khóa học (`title`, `category`, `skills_gained`, `tools_used`, `short_description`, `prerequisites`, `level` và tiêu đề `chapters`/`lessons`).
- **Collaborative Filtering:** Chuyển đổi tín hiệu tương tác ngầm (`progress_percent`, `watched_seconds`, `completed`, `rating`) thành ma trận $Z$ và độ tin cậy $c_{ui} = 1 + \gamma z_{ui}$ (lọc ghi danh ảo có `watched_seconds < 120` và tài khoản chưa xác thực email để chống Data Poisoning), kết hợp **Implicit ALS** và **Item-based k-NN**.
- **Hybrid & Cold-Start:** Phân nhánh 3 chế độ với trọng số động $\alpha(n_u) = n_u / (n_u + \tau)$, nhánh Item Cold-Start cho khóa học mới và **Bayesian Average** / Onboarding cho học viên mới ($n_u = 0$).
- **Tích hợp CSDL, Redis & RabbitMQ:**
  - Đọc dữ liệu thật từ PostgreSQL (`course_db :5433`, `enrollment_db :5435`, `community_db :5434`, `auth_db :5432`), tự động fallback sang seed data nếu môi trường chưa bật Docker.
  - Lưu trữ bền vững 5 bảng trong `recommendation_db :5438` (`course_feature_snapshots`, `interaction_snapshots`, `recommendation_impressions`, `recommendation_interactions`, `model_artifacts`).
  - Đệm Top-20 ứng viên trên **Redis** (`rec:user:{id}:topK`, `rec:course:{id}:related`) và lắng nghe sự kiện **RabbitMQ** (`lms.events`) để lọc tức thì khóa mới ghi danh (`ENROLLMENT_CREATED`) hoặc bị ẩn (`COURSE_SUSPENDED`).

## Khởi chạy cục bộ
```powershell
cd d:\material\Phat_Trien_Phan_Mem_HuongDV\recommendation-service
uvicorn app.main:app --host 0.0.0.0 --port 8087 --reload
```

## Endpoints chính
- `GET /health` — Kiểm tra trạng thái dịch vụ, nguồn dữ liệu (`postgresql` / `seed_fallback`), kết nối DB/Redis/RabbitMQ và phiên bản mô hình.
- `GET /api/v1/recommendations/me?limit=4&placement=COURSES` — Gợi ý cá nhân hóa (`UC-REC-01`, header tùy chọn `X-User-Id`).
- `GET /api/v1/recommendations/courses/{course_id}/related?limit=4` — Khóa học liên quan & lộ trình tiếp theo (`UC-REC-02`).
- `POST /api/v1/recommendations/telemetry` — Ghi nhận `CLICK`, `DISMISS`, `ENROLL_ATTRIBUTED` (`UC-REC-03`).
- `POST /api/v1/recommendations/sync` (hoặc `/retrain`) — Đồng bộ dữ liệu mới nhất từ PostgreSQL, huấn luyện lại mô hình và tính độ đo offline (`Precision@K`, `Recall@K`, `NDCG@K`, `Catalog Coverage`).
- `GET /api/v1/recommendations/metrics` — Xem độ đo mô hình và thống kê Telemetry (`CTR`, lượt ẩn, lượt chuyển đổi ghi danh).

## Chạy kiểm thử tự động
```powershell
pytest -v
```
