> Bộ slide (7 slide) đã được tạo dưới dạng bộ slide trực tuyến; tải về PPTX/PDF từ giao diện. Dàn ý dưới đây là bản gốc 8 slide.

# Dàn ý slide (8 slide) và kịch bản video demo (~3 phút)

1. Vấn đề: model extraction qua API; phạm vi toy, chỉ tấn công API tự dựng.
2. Bài báo nền (khảo sát, không có thực nghiệm) và cách nhóm liên hệ (Mục 3.1 báo cáo).
3. Thiết kế: victim, API, chiến lược tấn công, phòng thủ, metric (agreement, query cost, service utility).
4. Kết quả E1: pool/active đạt ~0,95 với 500 truy vấn; uniform thất bại ở digits (Hình 1).
5. Phòng thủ E2: nhiễu mạnh giảm kẻ tấn công nhưng giảm tiện ích gấp ~2 lần (Hình 3).
6. Rate limit E3: đúng công thức dung lượng; Sybil vô hiệu hóa (Hình 4).
7. Biến thể nhiễu có cổng OOD: giữ tiện ích, chỉ chặn truy vấn ngoài phân phối; kết quả âm với mixup.
8. Hạn chế và kết luận; hướng phát triển (phát hiện theo chuỗi truy vấn).

## Kịch bản video (nhóm tự quay)
1. `python scripts/serve_demo.py --defense gated_probs --rate 1 --api-keys demo` -> mở http://127.0.0.1:8000/docs, gọi `/predict` với header `X-API-Key: demo`.
2. Gửi >20 yêu cầu liên tiếp để thấy mã 429 và `Retry-After`.
3. Chạy `python -m pytest -q` (54 test đạt).
4. Mở `results/figures/fig1_budget_curves.png` và `fig3_tradeoff.png`, nêu 3 kết luận chính.
5. Chạy `python scripts/demo_attack.py --key demo` để thấy agreement theo số truy vấn.
