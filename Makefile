# Sentra Technical Report — reproducibility targets
# Each target is independent. Use `make all` for the full run.

PYTHON := python3
SCRIPTS := scripts

# Re-export REPO_ROOT for the scripts
export REPO_ROOT := $(CURDIR)

.PHONY: all geometry ebbinghaus failures figures clean help

all: geometry ebbinghaus failures figures
	@echo "Full reproduction complete."

geometry:
	$(PYTHON) $(SCRIPTS)/02_geometry_main.py

ebbinghaus:
	$(PYTHON) $(SCRIPTS)/04_ebbinghaus_v2.py

failures:
	$(PYTHON) $(SCRIPTS)/05_rag_failures.py

figures:
	$(PYTHON) $(SCRIPTS)/03_geometry_figures.py
	$(PYTHON) $(SCRIPTS)/06_rag_failures_figures.py

clean:
	rm -f results/*.json figures/*.png
	rm -f *.npy results/*.npy
	@echo "Cleaned. Pre-shipped results/figures must be restored from git."

help:
	@echo "Targets:"
	@echo "  geometry     §3.1–§3.3: PR / intrinsic dim / DRM / subspace overlap (~3 min)"
	@echo "  ebbinghaus   §3.4: legacy random-distractor forgetting (b ≈ 0.12)"
	@echo "  failures     §3.5: F1–F8 failure-mode battery (~2 min, the headline)"
	@echo "  figures      regenerate fig1–fig4 + figs A–D from JSON results"
	@echo "  all          run everything end-to-end (~6 min, ~\$$2 in API credits)"
	@echo "  clean        remove all generated outputs"
