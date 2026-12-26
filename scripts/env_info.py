"""Ghi cấu hình phần cứng/phần mềm vào results/env.json (phục vụ tái lập và báo cáo chi phí)."""
import json, platform, os, sys, importlib.metadata as md
info = {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count()}
info["cpu_model"] = platform.processor()
if os.path.exists("/proc/cpuinfo"):          # Linux
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            info["cpu_model"] = line.split(":", 1)[1].strip(); break
if os.path.exists("/proc/meminfo"):
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal"):
            info["mem_total_gb"] = round(int(line.split()[1]) / 1024**2, 2); break
info["packages"] = {p: md.version(p) for p in
    ["numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "fastapi", "uvicorn", "httpx", "pydantic", "pytest", "PyYAML"]}
os.makedirs("results", exist_ok=True)
json.dump(info, open("results/env.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps(info, indent=2, ensure_ascii=False))
