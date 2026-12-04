export PYTHONPATH := src

run:
	python -m pytest -q
	python -m mm.run --seeds 10

test:
	python -m pytest -q

docker:
	docker build -t yubi-mm . && docker run --rm yubi-mm
