#!/bin/bash
# Concatenate source parts (jupytext percent format) into the submission notebook.
set -e
cd "$(dirname "$0")"
mkdir -p ../notebook
cat nb_part1.py nb_part2.py nb_part3.py nb_part4.py nb_part5.py nb_part6.py > /tmp/nb_full.py
jupytext --to notebook /tmp/nb_full.py -o ../notebook/Group9_2025ab05110_Balaji_NLP_Assignment1_PS1.ipynb
