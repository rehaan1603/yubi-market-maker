export PYTHONPATH := src

.PHONY: run test bench docker tune compare

run: test bench

test:
	python -m pytest -q

bench:
	python -m mm.run --seeds 20

tune:
	python scripts/tune.py

compare:
	python scripts/compare_before_after.py

docker:
	docker build -t yubi-mm . && docker run --rm yubi-mm

