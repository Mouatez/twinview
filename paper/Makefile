# Paper. Each target runs its own nix shell; see ../REPRODUCE.md.
#   make            build main.pdf (nix/tex.nix)
#   make check      check the headline numbers and table cells against their sources (no run data needed)
#   make fig1       remake the Fig. 1 (c) CSVs from the g14 sidecar CSVs
#   make figs FIGDATA=<dir> OUT=<new dir>   rebuild g01–g22, f13_vtunk and the reused items of the earlier figures from a work dir or the
#                   figure-data bundle (nix/paper.nix, CPU only); compare OUT with figs/ and shared/
REPO    := ..
TEX     := nix-shell $(REPO)/nix/tex.nix --run
PY      := nix-shell $(REPO)/nix/paper.nix --run
FIGDATA ?= $(error set FIGDATA=<work dir or figure-data bundle>)
OUT     ?= $(error set OUT=<new output dir>)
REUSED  := f03_recall,f07_early_fewshot,t02_dataset,t03_main,t04_family,t05_general,t06_ablation,t07_shortcut,t08_vtunk,t09_cost,t10_aut,t11_attack,t12_defence

main.pdf: main.tex macros.tex refs.bib $(wildcard sections/*.tex) $(wildcard figs/*) $(wildcard figs/umap/*)
	$(TEX) 'latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex'
pages: main.pdf
	mkdir -p pages && rm -f pages/p-*.png && $(TEX) 'pdftoppm -r 80 -png main.pdf pages/p'
check:
	$(PY) 'python -I $(REPO)/src/full/paper/check_claims.py'
fig1:
	$(PY) 'python -I $(REPO)/src/full/paper/fig1_data.py'
figs:
	mkdir -p $(OUT)/data && cp shared/data/e19_*.json $(OUT)/data/  # E19 cache of the paper (exact ties, see ../REPRODUCE.md)
	$(PY) 'cd $(REPO) && WORK=$(FIGDATA) PAPER_OUT=$(OUT) python -I src/full/paper/make_tops.py'
	$(PY) 'cd $(REPO) && WORK=$(FIGDATA) PAPER_OUT=$(OUT) python -I src/full/paper/make_all.py --only $(REUSED)'
clean:
	latexmk -C
.PHONY: pages check fig1 figs clean
