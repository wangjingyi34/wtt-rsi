# Makefile for ACL 2027 RSI Paper
# Usage:
#   make          - compile paper (default)
#   make clean    - remove auxiliary files
#   make distclean- remove all generated files including PDF
#   make watch    - auto-compile on file changes (requires entr)

# LaTeX compiler (override with `make LATEX=/path/to/pdflatex`)
LATEX ?= pdflatex
BIBTEX ?= bibtex
LATEXMK ?= latexmk

# Main file
MAIN = main

# Output directory
BUILD_DIR = build

# Default target
.PHONY: all
all: $(BUILD_DIR)/$(MAIN).pdf

# Build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Compile PDF
$(BUILD_DIR)/$(MAIN).pdf: $(MAIN).tex $(wildcard sections/*.tex) references.bib acl.sty acl_natbib.bst $(wildcard figures/*.pdf) | $(BUILD_DIR)
	$(LATEX) -halt-on-error -interaction=nonstopmode -output-directory=$(BUILD_DIR) $(MAIN)
	$(BIBTEX) $(BUILD_DIR)/$(MAIN)
	$(LATEX) -halt-on-error -interaction=nonstopmode -output-directory=$(BUILD_DIR) $(MAIN)
	$(LATEX) -halt-on-error -interaction=nonstopmode -output-directory=$(BUILD_DIR) $(MAIN)
	$(LATEX) -halt-on-error -interaction=nonstopmode -output-directory=$(BUILD_DIR) $(MAIN)

# Alternative: use latexmk for automatic dependency handling
.PHONY: latexmk
latexmk: | $(BUILD_DIR)
	$(LATEXMK) -pdf -output-directory=$(BUILD_DIR) $(MAIN)

# Clean auxiliary files
.PHONY: clean
clean:
	rm -f $(BUILD_DIR)/*.aux $(BUILD_DIR)/*.log $(BUILD_DIR)/*.out \
	      $(BUILD_DIR)/*.bbl $(BUILD_DIR)/*.blg $(BUILD_DIR)/*.toc \
	      $(BUILD_DIR)/*.lof $(BUILD_DIR)/*.lot $(BUILD_DIR)/*.fls \
	      $(BUILD_DIR)/*.fdb_latexmk $(BUILD_DIR)/*.synctex.gz

# Remove all generated files
.PHONY: distclean
distclean: clean
	rm -f $(BUILD_DIR)/$(MAIN).pdf
	rm -rf $(BUILD_DIR)

# Watch for changes and auto-compile (requires entr)
.PHONY: watch
watch:
	@echo "Watching for changes..."
	@find . -name '*.tex' -o -name '*.bib' | entr -c make

# ---------------------------------------------------------------------------
# Released framework (../oss): unit tests, result slots, controlled simulation
# ---------------------------------------------------------------------------
OSS_DIR = $(if $(wildcard ../oss/wttrsi),../oss,..)

.PHONY: oss-test oss-sim results-check
oss-test:
	cd $(OSS_DIR) && python3 -m unittest discover -s tests

oss-sim:
	cd $(OSS_DIR) && python3 run_sim.py

results-check:
	cd $(OSS_DIR) && python3 check_results.py

# Phony targets
.PHONY: all clean distclean watch latexmk