PYTHON ?= python3
RUN_SCRIPTS := $(sort $(wildcard code/run*.py))

.PHONY: test reproduce figures clean

test:
	$(PYTHON) -m pytest -q

reproduce:
	mkdir -p outputs
	set -e; for script in $(RUN_SCRIPTS); do \
		echo "Running $$script"; \
		$(PYTHON) "$$script"; \
	done

figures:
	$(PYTHON) code/gen_figures_r2.py

clean:
	rm -rf outputs .pytest_cache code/__pycache__ tests/__pycache__
