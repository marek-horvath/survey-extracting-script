# Bridging Behavioral Biometrics and Source Code Stylometry
## A Survey of Programmer Attribution Research

This repository accompanies a systematic review focused on **programmer identification from source code**.
The study analyses peer-reviewed publications from **2012-2025** and investigates how **source code stylometry**
and **behavioral biometrics** are used for authorship attribution and verification.

## Authors
- **Marek Horváth**, Technical University of Košice, Slovakia
- **Diomidis Spinellis**, Athens University of Economics and Business, Greece
- **Emília Pietriková**, Technical University of Košice, Slovakia

## Scope of the Survey
The review addresses four research questions:

- **RQ1:** Behavioral and stylistic features used for programmer identification
- **RQ2:** Machine learning and statistical models applied to these features
- **RQ3:** Joint use of behavioral biometrics and source code stylometry
- **RQ4:** Datasets, preprocessing pipelines, and evaluation protocols

The final corpus contains **47 included studies** selected from IEEE, ACM, Scopus, and Google Scholar.

## Repository Contents
- `articles.bib` - Curated BibTeX database with structured annotations.
- `analyzer.py` - Python script for aggregating statistics from the BibTeX file.
- `summary.txt` - Generated textual summary of the main quantitative results.
- `README.md` - Project overview and usage instructions.

The full survey article is **not included** in this repository.

## Usage
```bash
python analyzer.py articles.bib
```

## Purpose
The repository supports transparency and reproducibility of the review and serves as a reusable baseline
for future work in programmer attribution research.

## Citation
Please cite the accompanying survey article if you use this repository or its data.
