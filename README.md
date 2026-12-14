# BrainZone LMS — Recommendation Service (Port 8087)

Dịch vụ gợi ý khóa học cá nhân hóa (**Hybrid Course Recommender**) cho hệ thống BrainZone LMS.

## Thuật toán & Kiến trúc
- **Content-Based Filtering:** `TfidfVectorizer(ngram_range=(1, 2))` + Cosine Similarity trên metadata khóa học (`title`, `category`, `skills_gained`, `tools_used`, `short_description`, `prerequisites`, `level`).
- **Collaborative Filtering:** Chuyển đổi tín hiệu tương tác ngầm (`progress_percent`, `watched_seconds`, `completed`, `rating`) thành độ tin cậy $c_{ui} = 1 + \gamma r_{ui}$ (lọc bỏ tín hiệu ghi danh ảo có `watched_seconds < 120` để chống Data Poisoning), kết hợp `TruncatedSVD` và `Item-based k-NN`.
- **Hybrid & Cold-Start:** Trọng số động $\alpha(n_u) = n_u / (n_u + \tau)$ kết hợp Bayesian Average khi học viên chưa có lịch sử tương tác ($n_u = 0$).
- **Model Artifact & Telemetry:** Lưu phiên bản mô hình bằng `joblib` tại thư mục `artifacts/`, ghi nhận `IMPRESSION`, `CLICK`, `DISMISS` và tự động loại trừ khóa học đã ẩn/đã ghi danh/bị `SUSPENDED`.

## Khởi chạy cục bộ
```powershell
cd d:\material\Phat_Trien_Phan_Mem_HuongDV\recommendation-service
uvicorn app.main:app --host 0.0.0.0 --port 8087 --reload
```

## Endpoints chính
- `GET /health` — Kiểm tra trạng thái dịch vụ và phiên bản mô hình đang chạy.
- `GET /api/v1/recommendations/me?limit=4&placement=HOME` — Gợi ý cá nhân hóa (header tùy chọn `X-User-Id`).
- `GET /api/v1/recommendations/courses/{course_id}/related?limit=4` — Khóa học liên quan/lộ trình tiếp theo.
- `POST /api/v1/recommendations/telemetry` — Ghi nhận `CLICK`, `DISMISS`, `ENROLL_ATTRIBUTED`.
- `POST /api/v1/recommendations/retrain` — Kích hoạt huấn luyện lại ngoại tuyến & tính độ đo `Precision@K`, `Recall@K`, `NDCG@K`, `Catalog Coverage`.
- `GET /api/v1/recommendations/metrics` — Xem độ đo mô hình và thống kê Telemetry (`CTR`, lượt ẩn).

## Chạy kiểm thử tự động
```powershell
pytest -v
```
