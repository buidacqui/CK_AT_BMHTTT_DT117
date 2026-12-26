| Cải tiến (không có trong bài gốc) | Kết quả đo được (10 seed) | Kết luận trung thực |
|---|---|---|
| Chiến lược mới: hybrid (coreset + bất định) vs pool, AUBC, Q∈[20,1000], xác suất | pool 0.943 (0.939–0.948); hybrid 0.955 (0.952–0.958); Δ=+0.0118 (+0.0092; +0.0147); p_Holm=2.1e-07 | Tốt hơn pool có ý nghĩa thống kê, nhưng mức tăng nhỏ (~1 điểm phần trăm). |
| hybrid vs active (cùng ngân sách) | active 0.953 (0.951–0.956); Δ(hybrid−active)=+0.0015 (-0.0002; +0.0030); p_Holm=0.15 | KHÔNG khác biệt có ý nghĩa: không tuyên bố vượt active. |
| Bộ phát hiện trích xuất theo key (cửa sổ 50, θ=0,3): tấn công uniform | phát hiện 98% số ô; truy vấn bị gắn cờ đầu tiên ở vị trí trung vị 9; fid 0.542 (0.511–0.578) | Phát hiện sớm và chắc chắn, nhưng hiệu lực giảm fid không khác cổng OOD theo truy vấn (Δ=−0,002, p_Holm=1). |
| Bộ phát hiện: tấn công pool (trong phân phối) | phát hiện 0% số ô; fid 0.905 (0.896–0.913) | Không phát hiện được: giới hạn đã biết của phát hiện dựa trên OOD. |
| Bộ phát hiện: người dùng hợp lệ (θ=0,3) | FPR theo key = 0.0%; giảm tiện ích = 0.000; (θ=0,1: FPR 20%) | Không báo động giả ở θ ≥ 0,3 trên 60 khóa hợp lệ mô phỏng (i.i.d. từ tập test). |
| Chỉ số mới AUBC (diện tích dưới đường cong ngân sách) | Tóm tắt cả đường cong thành 1 số để kiểm định ghép cặp (bài gốc chỉ báo cáo lỗi theo từng α) | Bổ sung về phương pháp đánh giá, không phải kết quả tấn công. |