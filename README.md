# Đánh giá model extraction và rate-limit cho API ML cục bộ

Đồ án môn An toàn và Bảo mật Hệ thống Thông tin (đề tài DT117).

## Bài toán
Một mô hình học máy được cung cấp qua API vẫn có thể bị sao chép: kẻ tấn công gửi nhiều truy vấn,
thu lại câu trả lời rồi huấn luyện một mô hình thay thế (surrogate) hoạt động gần giống. Đồ án dựng
một API phân loại nhỏ trên máy cục bộ để đo mức sao chép đó và xem các biện pháp phòng thủ giúp được đến đâu.

## Câu hỏi nghiên cứu
Với một ngân sách truy vấn cho trước, kẻ tấn công tái tạo mô hình được đến mức nào?

Làm tròn xác suất, chỉ trả nhãn hay thêm nhiễu làm giảm mức tái tạo bao nhiêu, và người dùng hợp lệ mất gì?

Rate limit hiệu quả ra sao khi kẻ tấn công dùng nhiều API key?

Chỉ thêm nhiễu cho truy vấn bất thường (cổng OOD) có giữ được tiện ích cho người dùng không?

## Nội dung thực hiện
**API:** FastAPI, có kiểm tra đầu vào, API key và giới hạn tốc độ (token bucket).

**Mô hình và dữ liệu:** victim là MLP và Random Forest trên các bộ breast_cancer, wine, digits của
  scikit-learn (iris dùng thêm ở phần đối chiếu).

**Tấn công:** nhiều chiến lược truy vấn như ngẫu nhiên, dữ liệu cùng phân phối, chủ động, coreset, lai.

**Phòng thủ:** giảm thông tin đầu ra, thêm nhiễu, cổng OOD, rate limit, phát hiện trích xuất theo key.

**Đánh giá:** agreement, chi phí truy vấn, tiện ích dịch vụ; 10 seed, khoảng tin cậy và kiểm định ghép cặp.


## Kết quả chính
Kẻ tấn công có dữ liệu cùng phân phối là mối đe dọa lớn nhất: vài trăm truy vấn đủ đạt độ khớp khoảng 0,93–0,98.

Làm tròn, chỉ trả nhãn và nhiễu nhẹ gần như không làm giảm độ khớp. Nhiễu mạnh giảm được một ít
  nhưng người dùng mất nhiều độ chính xác hơn.

Rate limit theo key bị vô hiệu khi kẻ tấn công có nhiều key.

Cổng OOD giữ được tiện ích nhưng chỉ tác dụng với truy vấn ngoài phân phối.

Kết quả thu trên dữ liệu bảng quy mô nhỏ, chưa suy rộng được cho mô hình lớn.

## Tài liệu tham khảo chính
Bài báo nền: *Cybersecurity in the age of generative AI: A taxonomy of AI-powered vulnerability
  assessment and risk management* (DOI 10.1016/j.future.2025.108107). Đây là bài khảo sát.

Đối chiếu định lượng: Tramèr và cộng sự (2016), *Stealing Machine Learning Models via Prediction APIs*.

## Phạm vi sử dụng
Chỉ dùng cho học tập và nghiên cứu. Chỉ tấn công API do mình tự dựng.

Cách cài đặt và chạy: xem [hướng dẫn triển khai](docs/HUONG_DAN_TRIEN_KHAI.md).
