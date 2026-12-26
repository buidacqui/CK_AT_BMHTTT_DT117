| Tiêu chí | Bài gốc (Mirtaheri et al., DOI 10.1016/j.future.2025.108107) | Đồ án |
|---|---|---|
| Loại bài | Khảo sát / phân loại (survey, taxonomy) | Triển khai và đánh giá thực nghiệm |
| Thí nghiệm / số liệu định lượng | Không có | 28.080 bản ghi (E0 240, E1 7.560, E2 5.700, E3 2.400, E5 3.960, E6a 5.040, E6b 3.180) |
| Tập dữ liệu | Không có | 3 tập chính (breast_cancer, wine, digits) + iris cho phần đối chiếu Tramèr; giấy phép CC BY 4.0 |
| Victim | Không có | MLP, RandomForest, LR |
| Chiến lược truy vấn | Phân loại bằng lời | 7: uniform, pool, active, mixup, equation, coreset, hybrid |
| Phòng thủ | Liệt kê và phân loại | 8 cấu hình + cổng OOD + bộ phát hiện theo key + token-bucket (đa khóa) |
| Số seed / khoảng tin cậy / kiểm định | Không áp dụng | 10 seed; bootstrap 95%; Wilcoxon + Holm |
| Chỉ số | Không có | agreement (fid_test, fid_box, fid_macro), chi phí truy vấn, tiện ích dịch vụ, TV, AUBC |
| Kiểm thử / tái lập | Không áp dụng | 52 test, Makefile, Dockerfile, requirements.lock, manifest dữ liệu |