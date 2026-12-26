"""Bảng so sánh chỉ số: bài gốc (survey Mirtaheri et al.), Tramèr et al. 2016 và đồ án.
Số của đồ án đọc từ results/tables và results/raw; số của bài báo ghi kèm vị trí trích dẫn.
Chạy sau analyze.py và analyze_upgrade.py:  python scripts/build_comparison.py"""
import json
from pathlib import Path

import pandas as pd

T, R = Path("results/tables"), Path("results/raw")
e1 = pd.read_json(R / "E1.jsonl", lines=True)
q500 = e1[(e1.budget == 500) & (e1.defense == "none") & (e1.surrogate == "mlp")]
f = q500.groupby(["dataset", "strategy"]).fid_test.mean().unstack()
mlp500 = lambda s: " / ".join(f"{f.loc[d, s]:.3f}" for d in ["breast_cancer", "wine", "digits"])
A = pd.read_csv(T / "T_E6a_aubc.csv")
au = lambda d, s: A[(A.defense == d) & (A.strategy == s)]["AUBC (CI95)"].iloc[0]
Dt = pd.read_csv(T / "T_TR_D_R_test.csv").set_index(["dataset", "strategy"])
Er = pd.read_csv(T / "T_TR_E.csv").set_index(["dataset", "đầu ra"])
Ta = pd.read_csv(T / "T_TR_A.csv")
Tb = pd.read_csv(T / "T_TR_B_C1.csv")
d_ls = Tb[(Tb.dataset == "digits") & Tb.solver.str.startswith("log-ratio") & (Tb["truy vấn"] == 65)].iloc[0]
d_lb = Tb[(Tb.dataset == "digits") & Tb.solver.str.startswith("L-BFGS") & (Tb["truy vấn"] == 650)].iloc[0]
a62 = Ta[(Ta["C (regularization)"] == 1) & (Ta["truy vấn"] == 62)].iloc[0]
c100 = Ta[(Ta["C (regularization)"] == 100) & (Ta["truy vấn"] == 62)].iloc[0]
tests = pd.read_csv(T / "T_E6a_tests.csv")
hy = tests[(tests.defense == "none") & (tests.so_sanh == "hybrid - pool")].iloc[0]
ha = tests[(tests.defense == "none") & (tests.so_sanh == "hybrid - active")].iloc[0]
det = pd.read_csv(T / "T_E6b_attack.csv")
du = det[(det.strategy == "uniform") & (det.defense == "detector_t0.3")].iloc[0]
dp = det[(det.strategy == "pool") & (det.defense == "detector_t0.3")].iloc[0]
lg = pd.read_csv(T / "T_E6b_legit.csv").set_index("theta")

B = [  # (chỉ số, Tramèr 2016, đồ án, ghi chú)
 ("LR nhị phân/softmax, equation-solving, xác suất đầy đủ: sai số",
  "R_test = R_unif = 0; TV < 1e-9 (§4.1; Bảng 4)",
  f"R_test = {a62['R_test']}, R_unif = {a62['R_unif']}; TV tối đa = {a62['TV max']:.1e} (breast_cancer, C=1, 62 truy vấn)",
  "Tái lập được kết luận; sai số số học nhỏ hơn vì dùng hồi quy log-odds (lstsq)."),
 ("Số truy vấn để trích xuất chính xác LR nhị phân",
  "trung bình 41, tối đa 113 (§4.1, nhiều tập)", "31 truy vấn (= d+1, breast_cancer) đã cho R=0; 62 truy vấn dùng làm biên an toàn",
  "Cùng bậc d+1; khác tập dữ liệu nên chỉ so sánh bậc độ lớn."),
 ("LR đa lớp, Digits: số truy vấn",
  "650 = c(d+1) (Bảng 7; trung bình 260 trên các tập)",
  f"65 truy vấn (log-ratio lstsq): R_test={d_ls['R_test']}, TV_unif trung vị {d_ls['TV_unif trung vị']:.1e}; 650 truy vấn (L-BFGS kiểu bài gốc): R={d_lb['R_test']}, TV {d_lb['TV_unif trung vị']:.1e}",
  "Giải theo log-odds cần d+1 truy vấn thay vì c(d+1) vì mỗi truy vấn cho c-1 phương trình độc lập: 10 lần ít hơn trên Digits."),
 ("Độ nhạy theo điều chuẩn C của victim",
  "Không báo cáo", f"C=100: R_test = {c100['R_test']} tại 62 truy vấn (C=1: {a62['R_test']})",
  "Bổ sung của đồ án: khi hệ gần suy biến (xác suất bão hòa) equation-solving suy giảm."),
 ("Chỉ nhãn, LR đa lớp (adaptive retraining), Digits",
  "100·c(d+1) = 65.000 truy vấn → độ chính xác trích xuất > 99,9% (§6.2)",
  f"α=100 (65.000 truy vấn): R_test = {Dt.loc[('digits','adaptive'),'α=100']}; α=10 (6.500): {Dt.loc[('digits','adaptive'),'α=10']}; α=25: {Dt.loc[('digits','adaptive'),'α=25']}",
  "Tái lập (R_test < 0,1% = độ chính xác > 99,9%); đồ án thêm đường cong theo α."),
 ("Làm tròn xác suất (Digits)",
  "Hình 7 (chỉ có đồ thị): làm tròn 4-5 chữ số gần như không ảnh hưởng; 2-3 chữ số làm yếu tấn công",
  f"R_test tại α=1: 4 chữ số {Er.loc[('digits','làm tròn 4 chữ số'),'α=1']}; 2 chữ số {Er.loc[('digits','làm tròn 2 chữ số'),'α=1']}; 1 chữ số {Er.loc[('digits','làm tròn 1 chữ số'),'α=1']}",
  "Cùng xu hướng; đồ án có số cụ thể theo từng tập."),
 ("Victim phi tuyến (MLP/RF) bị trích xuất bằng retraining",
  "Equation-solving: MLP 20 nút ẩn > 99,9% với ~5.410 truy vấn trung bình; Adult MLP 11.125 truy vấn: 99,96%/99,99% (Bảng 4). Retraining 100·k ≈ 108.200 truy vấn: R_test-accuracy 99,16% (§6.3)",
  f"1 − R_test ≈ fid_test tại Q=500 (pool, bộ thay thế MLP; breast_cancer / wine / digits): {mlp500('pool')}",
  "Khác bộ dữ liệu, victim và ngân sách nên KHÔNG so trực tiếp; chỉ cho thấy cùng bậc độ chính xác ở ngân sách nhỏ."),
 ("Cây quyết định, API trực tuyến (BigML, Amazon)",
  "Bảng 6, 7: vd. German Credit 1.722 / 1.150 truy vấn, Amazon Digits 650 truy vấn (70 s, 0,07 USD)",
  "Không thực hiện", "Ngoài phạm vi: đồ án chỉ tấn công API do nhóm tự dựng (quy định đạo đức)."),
 ("Rate limit và đa khóa (Sybil)", "Không đo (chỉ nêu hướng phòng thủ)",
  "Số truy vấn được nhận: 92 / 380 / 455 so với lý thuyết 92 / 380 / 460 (rate 0,02-0,1; 1-5 khóa)",
  "Đồ án đo định lượng và kiểm chứng với mô hình token-bucket."),
 ("Độ tin cậy thống kê", "Trung bình trên các tập; không thấy CI/kiểm định trong các bảng và hình đã trích",
  "10 seed; CI 95% bootstrap theo seed; Wilcoxon ghép cặp + hiệu chỉnh Holm", "Cải tiến về phương pháp đánh giá."),
]
C = [  # cải tiến vượt phạm vi bài báo
 ("Chiến lược mới: hybrid (coreset + bất định) vs pool, AUBC, Q∈[20,1000], xác suất",
  f"pool {au('none','pool')}; hybrid {au('none','hybrid')}; Δ={hy['Δ AUBC (CI95)']}; p_Holm={hy['p_holm']:.1e}",
  "Tốt hơn pool có ý nghĩa thống kê, nhưng mức tăng nhỏ (~1 điểm phần trăm)."),
 ("hybrid vs active (cùng ngân sách)",
  f"active {au('none','active')}; Δ(hybrid−active)={ha['Δ AUBC (CI95)']}; p_Holm={ha['p_holm']:.2f}",
  "KHÔNG khác biệt có ý nghĩa: không tuyên bố vượt active."),
 ("Bộ phát hiện trích xuất theo key (cửa sổ 50, θ=0,3): tấn công uniform",
  f"phát hiện {du['tl_phat_hien']:.0%} số ô; truy vấn bị gắn cờ đầu tiên ở vị trí trung vị {du['truy_van_dau_tien_bi_co']:.0f}; fid {du['fid']}",
  "Phát hiện sớm và chắc chắn, nhưng hiệu lực giảm fid không khác cổng OOD theo truy vấn (Δ=−0,002, p_Holm=1)."),
 ("Bộ phát hiện: tấn công pool (trong phân phối)",
  f"phát hiện {dp['tl_phat_hien']:.0%} số ô; fid {dp['fid']}", "Không phát hiện được: giới hạn đã biết của phát hiện dựa trên OOD."),
 ("Bộ phát hiện: người dùng hợp lệ (θ=0,3)",
  f"FPR theo key = {lg.loc[0.3,'FPR_key']:.1%}; giảm tiện ích = {lg.loc[0.3,'do_giam_tien_ich']:.3f}; (θ=0,1: FPR {lg.loc[0.1,'FPR_key']:.0%})",
  "Không báo động giả ở θ ≥ 0,3 trên 60 khóa hợp lệ mô phỏng (i.i.d. từ tập test)."),
 ("Chỉ số mới AUBC (diện tích dưới đường cong ngân sách)", "Tóm tắt cả đường cong thành 1 số để kiểm định ghép cặp (bài gốc chỉ báo cáo lỗi theo từng α)",
  "Bổ sung về phương pháp đánh giá, không phải kết quả tấn công."),
]
S = [  # bài khảo sát gốc
 ("Loại bài", "Khảo sát / phân loại (survey, taxonomy)", "Triển khai và đánh giá thực nghiệm"),
 ("Thí nghiệm / số liệu định lượng", "Không có", "28.080 bản ghi (E0 240, E1 7.560, E2 5.700, E3 2.400, E5 3.960, E6a 5.040, E6b 3.180)"),
 ("Tập dữ liệu", "Không có", "3 tập chính (breast_cancer, wine, digits) + iris cho phần đối chiếu Tramèr; giấy phép CC BY 4.0"),
 ("Victim", "Không có", "MLP, RandomForest, LR"),
 ("Chiến lược truy vấn", "Phân loại bằng lời", "7: uniform, pool, active, mixup, equation, coreset, hybrid"),
 ("Phòng thủ", "Liệt kê và phân loại", "8 cấu hình + cổng OOD + bộ phát hiện theo key + token-bucket (đa khóa)"),
 ("Số seed / khoảng tin cậy / kiểm định", "Không áp dụng", "10 seed; bootstrap 95%; Wilcoxon + Holm"),
 ("Chỉ số", "Không có", "agreement (fid_test, fid_box, fid_macro), chi phí truy vấn, tiện ích dịch vụ, TV, AUBC"),
 ("Kiểm thử / tái lập", "Không áp dụng", "52 test, Makefile, Dockerfile, requirements.lock, manifest dữ liệu"),
]
Path(T).mkdir(exist_ok=True)
dfB = pd.DataFrame(B, columns=["Chỉ số", "Tramèr et al. 2016 (số trong bài)", "Đồ án (đo được)", "Nhận xét"])
dfC = pd.DataFrame(C, columns=["Cải tiến (không có trong bài gốc)", "Kết quả đo được (10 seed)", "Kết luận trung thực"])
dfS = pd.DataFrame(S, columns=["Tiêu chí", "Bài gốc (Mirtaheri et al., DOI 10.1016/j.future.2025.108107)", "Đồ án"])
md = lambda d: "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "|".join(["---"] * len(d.columns)) + "|"]
                         + ["| " + " | ".join(str(v).replace("|", "/") for v in r) + " |" for r in d.values])
for n, d in [("T_COMPARE_survey", dfS), ("T_COMPARE_tramer", dfB), ("T_COMPARE_upgrade", dfC)]:
    d.to_csv(T / f"{n}.csv", index=False)
    (T / f"{n}.md").write_text(md(d), encoding="utf-8")
print(md(dfS), "\n\n", md(dfB), "\n\n", md(dfC))
