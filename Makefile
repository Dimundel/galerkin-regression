PYTHON ?= python3
PDFLATEX ?= pdflatex
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
# Freeze the PDF timestamps so that repeated builds use the same metadata.
export SOURCE_DATE_EPOCH ?= 1797465600

.PHONY: all demo test results notebook tables paper check
.NOTPARALLEL:

all: test results notebook paper check

demo:
	$(PYTHON) -m scripts.aluminum

test:
	$(PYTHON) -m unittest discover -s tests -v

results:
	$(PYTHON) -m research.run

notebook:
	# Build the font cache outside the kernel so a first run produces clean cell outputs.
	$(PYTHON) -c "import matplotlib.font_manager"
	$(PYTHON) -m nbconvert --to notebook --execute --inplace \
	    --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.record_timing=False study.ipynb

tables:
	$(PYTHON) -m scripts.tables

paper: tables
	mkdir -p paper/build
	cd paper && $(PDFLATEX) -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build article.tex
	cd paper && $(PDFLATEX) -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build article.tex
	cd paper && $(PDFLATEX) -file-line-error -halt-on-error -interaction=nonstopmode -output-directory=build brief.tex
	cp paper/build/article.pdf paper/article.pdf
	cp paper/build/brief.pdf paper/brief.pdf

check:
	$(PYTHON) -m scripts.tables --check
	$(PYTHON) -m scripts.check
