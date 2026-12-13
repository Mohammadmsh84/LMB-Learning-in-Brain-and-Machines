# LMB Homework 3 · Spike sorting

A Python analysis of extracellular spikes for the Learning in Brain and Machines course, by Mohammad Mahdi Shamsaei. The pipeline detects spikes in a raw zebra finch recording, projects spike waveforms onto two principal components, and compares K-Means, Ward hierarchical clustering, SOM, DBSCAN, and GMM–EM across two datasets.

## Download

- [Complete submission ZIP](LMB_HW3_MohammadMahdiShamsaei_402101996.zip) includes the Python code, both MATLAB datasets, figures, numerical results, assignment statement, and editable report with the Arad fonts.
- [Persian report (PDF)](LMB_HW3_Report_402101996.pdf) and [LaTeX source](LMB_HW3_Report_402101996.tex). Build the report from the extracted archive so the source can find its figures and fonts.

## Reproduce the analysis

Use Python 3.10 or later. Extract the ZIP, open a terminal in the extracted folder, and run:

```bash
python -m pip install -r requirements.txt
python code/run_analysis.py
```

The script reads the MATLAB inputs in `data/`, writes assignments and evaluation tables to `results/`, and saves PDF figures in `report/figures/`. To rebuild the report, follow the XeLaTeX instructions in the archive’s README.

## Results at a glance

| Dataset | Waveforms analyzed | Selected DBSCAN fit |
| --- | ---: | --- |
| Zebra finch recording | 4,889 detected waveforms | 2 clusters, 92.66% coverage, 0.749 silhouette |
| Pre-extracted spikes | 460 waveforms | 3 clusters, 99.13% coverage, 0.755 silhouette |

The reported coverage is the fraction of waveforms assigned to a cluster by DBSCAN. Silhouette is computed on those assigned points. The report also compares all five methods, explores parameter sensitivity, and evaluates onset-aligned responses to BOS, tones, and white noise.
