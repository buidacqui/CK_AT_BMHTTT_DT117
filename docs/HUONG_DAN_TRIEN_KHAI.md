# Hướng dẫn triển khai

Mọi lệnh chạy tại thư mục gốc của dự án (nơi có `Dockerfile`). Chỉ tấn công API tự dựng trên máy của mình.

Có hai cách, chọn một:
- **Cách A – Docker:** chạy API và test, không cần cài Python.
- **Cách B – Python trên máy:** chạy thêm được demo tấn công và toàn bộ thí nghiệm.

## A. Triển khai bằng Docker

Yêu cầu: Docker Desktop đang chạy.

```powershell
docker build -t extraction-lab .
docker run --rm extraction-lab python -m pytest -q
docker run -d --name lab -p 127.0.0.1:8000:8000 -e EXTLAB_API_KEYS=demo extraction-lab
Start-Sleep 10
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/schema
docker logs lab
docker rm -f lab
```

Kết quả mong đợi: test báo `54 passed`; `/health` trả `status = ok`.
Trên Linux/macOS thay `Start-Sleep 10` bằng `sleep 10`, `Invoke-RestMethod` bằng `curl`.

Container mặc định chạy `breast_cancer`, victim `mlp`, phòng thủ `gated_probs`.
Nếu bỏ `-e EXTLAB_API_KEYS=demo` thì API nhận key bất kỳ.

## B. Triển khai bằng Python

### B1. Cài đặt (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock
$env:PYTHONPATH="src"; $env:PYTHONUTF8="1"
python -m pytest -q
```

Nếu PowerShell chặn file kích hoạt, chạy trước: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

Linux/macOS:
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
export PYTHONPATH=src
python -m pytest -q
```

### B2. Demo API và tấn công trích xuất

Cần hai cửa sổ. Ở **mỗi** cửa sổ đều kích hoạt `.venv` và đặt biến môi trường như B1.

Cửa sổ 1 – chạy API không phòng thủ:
```powershell
python scripts/serve_demo.py --dataset breast_cancer --victim mlp --defense none --api-keys demo
```
Đợi dòng `Application startup complete`. Trang thử API: http://127.0.0.1:8000/docs

Cửa sổ 2 – gọi API rồi trích xuất:
```powershell
$x = (1..30 | ForEach-Object { 0 }) -join ","
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -Headers @{"X-API-Key"="demo"} -ContentType "application/json" -Body "{""instances"":[[$x]]}"
python scripts/demo_attack.py --key demo
```
`demo_attack.py` gửi 100 truy vấn, huấn luyện surrogate và in agreement ở 20, 40, 60, 100 truy vấn.
Script chỉ chấp nhận địa chỉ `127.0.0.1` hoặc `localhost`, dùng cho dataset `breast_cancer`.

### B3. Demo phòng thủ

Dừng API (Ctrl+C) rồi chạy lại với một trong các cấu hình:

```powershell
python scripts/serve_demo.py --defense round1 --api-keys demo
python scripts/serve_demo.py --defense label --api-keys demo
python scripts/serve_demo.py --defense gauss0.3 --api-keys demo
python scripts/serve_demo.py --defense gated_probs --api-keys demo
python scripts/serve_demo.py --defense none --rate 0.1 --burst 3 --api-keys demo
```
Lệnh cuối minh họa rate limit: gọi `/predict` liên tiếp, lần thứ 4 nhận mã 429.

| Tình huống | Mã trả về |
|---|---|
| Thiếu `X-API-Key` | 401 |
| Key không có trong danh sách | 403 |
| Sai số chiều hoặc dữ liệu không hợp lệ | 422 |
| Lô vượt 32 mẫu | 413 |
| Vượt giới hạn tốc độ | 429 kèm `Retry-After` |

Giới hạn: rate limit lưu trong bộ nhớ một tiến trình; không có TLS; bộ phát hiện theo key (E6b)
chỉ chạy trong thí nghiệm, chưa nối vào API HTTP.

### B4. Chạy lại toàn bộ thí nghiệm

```powershell
python scripts/run_all.py
python scripts/run_all.py --resume      # nếu bị ngắt giữa chừng
python scripts/check_deliverables.py    # 19/19 mục đạt
```
`run_all.py` đổi `results/` cũ thành `results_backup_<thời gian>` trước khi chạy. Thứ tự: chuẩn bị dữ liệu,
test, ghi cấu hình máy, E0, E1–E3, E5, E6a, E6b, hình EDA, phân tích lỗi, đo API, đối chiếu Tramèr,
sinh bảng và hình. Mất khoảng 1 giờ trên máy 1 vCPU. Cổng mạng nội bộ dùng để đo API cần đang rảnh.

Cột thời gian, độ trễ sẽ khác theo máy. Trên Windows không đo được bộ nhớ đỉnh (RSS) nên cột này bằng 0;
báo cáo đang dùng số đo trên Linux.

Đầu ra: `results/raw/*.jsonl`, `results/tables/`, `results/figures/`.

## C. Liên hệ với bài báo

Bài nền (DOI 10.1016/j.future.2025.108107) là khảo sát, không có hệ thống để sao chép. Bốn giai đoạn
Discovery → Assessment → Risk Prioritization → Remediation được dùng làm khung trình bày; cách gán dưới đây
là diễn giải của nhóm.

| Giai đoạn | Việc thực hiện | Xem |
|---|---|---|
| Discovery | dựng API, thăm dò bằng truy vấn | B2, E0, E1 |
| Assessment | đo agreement, chi phí truy vấn, tiện ích | E1, E2, E3 |
| Risk Prioritization | so sánh phòng thủ | `results/tables/T_E2_matrix.md`, `results/figures/fig3_tradeoff.png` |
| Remediation | bật và kiểm thử phòng thủ | B3, E5, E6b |

Phần đối chiếu định lượng dùng Tramèr và cộng sự (2016), xem Bảng 8.1 trong báo cáo.

## D. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `ModuleNotFoundError: extlab` | đặt `$env:PYTHONPATH="src"` |
| `UnicodeEncodeError` / `UnicodeDecodeError` | đặt `$env:PYTHONUTF8="1"` |
| Cổng 8000 đã dùng | thêm `--port 8001` (với `demo_attack.py` thêm `--url http://127.0.0.1:8001`) |
| Container tên `lab` đã tồn tại | `docker rm -f lab` |
| `/health` chưa phản hồi | đợi thêm vài giây cho mô hình nạp xong |

## E. Trước khi nộp

Xóa `.venv`, `__pycache__`, `.pytest_cache`, `results_backup_*`. Nếu đã sửa mã thì build lại Docker.
