SHELL := /bin/bash
export SOURCE_DATE_EPOCH := 1797120000
export FORCE_SOURCE_DATE := 1
REPORTS := Phase_3_Experimental_Report Phase_3_Network_Atlas
.PHONY: all
all:
	mkdir -p build
	for doc in $(REPORTS); do latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build "$$doc.tex" > "build/$$doc.buildlog" || { tail -50 "build/$$doc.buildlog"; exit 1; }; cp "build/$$doc.pdf" "$$doc.pdf"; done
