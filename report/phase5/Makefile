SHELL := /bin/bash
export SOURCE_DATE_EPOCH := 1797206400
export FORCE_SOURCE_DATE := 1
REPORTS := Phase_5_Experimental_Report Phase_5_Network_Atlas
.PHONY: all
all:
	mkdir -p build
	for doc in $(REPORTS); do latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build "$$doc.tex" > "build/$$doc.buildlog" || { tail -50 "build/$$doc.buildlog"; exit 1; }; cp "build/$$doc.pdf" "$$doc.pdf"; done
