# extraction-lab — Đánh giá model extraction và rate-limit cho API ML cục bộ (DT117)

Khung thực nghiệm gồm một API classifier toy (FastAPI + scikit-learn), đo mức tái tạo mô hình
(agreement) dưới ngân sách truy vấn và so sánh các phòng thủ: rate limit, làm tròn, chỉ trả nhãn,
thêm nhiễu, cổng OOD, bộ phát hiện theo key.

**Chỉ tấn công API do nhóm tự dựng, chạy trên máy cục bộ.**

Hướng dẫn triển khai từng bước: [docs/HUONG_DAN_TRIEN_KHAI.md](docs/HUONG_DAN_TRIEN_KHAI.md).

## Chạy nhanh bằng Docker
```bash
docker build -t extraction-lab .
docker run --rm extraction-lab python -m pytest -q      # 54 passed
docker run --rm -p 127.0.0.1:8000:8000 extraction-lab   # http://127.0.0.1:8000/docs, Ctrl+C để dừng
```

## Chạy trực tiếp (Python 3.12)
Windows PowerShell:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock
$env:PYTHONPATH="src"; $env:PYTHONUTF8="1"
python -m pytest -q
```
Linux/macOS:
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
export PYTHONPATH=src
python -m pytest -q
```

## Chạy lại toàn bộ thí nghiệm
```bash
python scripts/run_all.py            # đổi results/ cũ thành results_backup_*, rồi chạy mới
python scripts/run_all.py --resume   # chạy tiếp nếu bị ngắt
python scripts/check_deliverables.py # 19/19 mục đạt
```
Mất khoảng 1 giờ trên máy 1 vCPU. Không bắt buộc chạy lại nếu chỉ demo: kết quả đã có trong `results/`.

## Cấu trúc
| Đường dẫn | Nội dung |
|---|---|
| `src/extlab/` | `data`, `models`, `attacks`, `defenses`, `ratelimit`, `service` (API), `core`, `experiments`, `tramer` |
| `configs/default.yaml` | tham số thí nghiệm và các cấu hình phòng thủ |
| `scripts/` | `run_all` (chạy tất cả), `serve_demo`, `demo_attack`, `check_deliverables` và các script thí nghiệm, phân tích |
| `tests/` | 54 test đơn vị, tích hợp, phủ định |
| `data/derived/` | dữ liệu đã khử trùng lặp và `manifest.json` (nguồn, giấy phép, checksum) |
| `results/` | `raw/`, `tables/`, `figures/`, `logs/`, `env.json`, `config_snapshot.yaml` |
| `docs/` | hướng dẫn triển khai, dàn ý slide và video |
| `Dockerfile`, `Makefile` | đóng gói; `make` chỉ dùng được khi máy đã cài GNU Make |

## Ánh xạ thí nghiệm ↔ báo cáo
Bài báo nền (DOI 10.1016/j.future.2025.108107) là khảo sát không có thực nghiệm, nên chỉ ánh xạ khái niệm.

| Thí nghiệm | Nội dung | Mục báo cáo |
|---|---|---|
| E0 | giải hệ phương trình, victim tuyến tính | 7.6 |
| E1 | đường cong ngân sách, so sánh surrogate | 7.1–7.2 |
| E2 | phòng thủ và tiện ích dịch vụ | 7.3 |
| E3 | rate limit, tấn công nhiều key | 7.4 |
| E5 | kẻ tấn công thích nghi, ablation | 7.5 |
| E6a, E6b | chiến lược coreset/hybrid; bộ phát hiện theo key | 8.3–8.4 |
| TRAMER_A/B/D/E | đối chiếu Tramèr và cộng sự (2016) | 8.1 |
