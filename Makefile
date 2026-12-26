PY=python
export PYTHONPATH=src
.PHONY: all resume data test analyze demo check
all: ; $(PY) scripts/run_all.py
resume: ; $(PY) scripts/run_all.py --resume
data: ; $(PY) scripts/prepare_data.py
test: ; $(PY) -m pytest -q
analyze: ; $(PY) scripts/analyze.py && $(PY) scripts/analyze_tramer.py && $(PY) scripts/analyze_upgrade.py && $(PY) scripts/build_comparison.py
demo: ; $(PY) scripts/serve_demo.py --defense gated_probs --rate 1 --api-keys demo
check: ; $(PY) scripts/check_deliverables.py
