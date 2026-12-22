# EdgeLog helper targets. The show-* targets read saved results only (no VLM re-run).
.PHONY: show-harness show-ab-bench show-detector-bench show-input-pareto show-q8-mmproj test-unit fetch-yolo mock-gate

show-harness:
	python3 scripts/show_harness_scores.py

show-ab-bench:
	@test -f results/ab_dataset_bench/FINAL_Q4_vs_BF16_10.txt && cat results/ab_dataset_bench/FINAL_Q4_vs_BF16_10.txt || \
	  (test -f results/ab_dataset_bench/bench_table.csv && python3 -c "import csv,statistics as st; from pathlib import Path; rows=list(csv.DictReader(Path('results/ab_dataset_bench/bench_table.csv').open())); print('rows',len(rows));\
print('configs',sorted({r['config_id'] for r in rows}))") || echo "No ab_dataset_bench results yet"

show-detector-bench:
	@ls -dt results/gate_detector_bench/*/ 2>/dev/null | head -1 | xargs -I{} sh -c 'echo {}; cat {}/SUMMARY.md 2>/dev/null || cat {}/bench.json'

show-input-pareto:
	@ls -dt results/input_pareto/*/ 2>/dev/null | head -1 | xargs -I{} sh -c 'echo {}; cat {}/SUMMARY.md'

show-q8-mmproj:
	@ls -dt results/quant_mmproj/*/ 2>/dev/null | head -3 | while read d; do echo "== $$d"; cat "$$d/SUMMARY.md" 2>/dev/null; done

test-unit:
	PYTHONPATH=src python3 -m unittest tests.test_opt_queue tests.test_gate_reid tests.test_gate_mock tests.test_live_motion_gate tests.test_affinity -v

fetch-yolo:
	python3 scripts/fetch_yolo_onnx.py

mock-gate:
	PYTHONPATH=src python3 scripts/live_gate_monitor.py --mock --duration 12
