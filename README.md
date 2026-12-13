# Comparing Unsupervised Spike Sorting Methods

A reproducible comparison of K-Means, Ward agglomeration, a self-organizing map, DBSCAN, and GMM–EM on a raw zebra finch recording and a pre-extracted waveform dataset. The analysis uses two principal components of each waveform and compares stimulus-aligned responses to bird's own song (BOS), tones, and white noise.

Mohammad Mahdi Shamsaei · Learning in Brain and Machines · Homework 3

[Download complete ZIP](LMB_HW3_MohammadMahdiShamsaei_402101996.zip) · [Read the scientific article (PDF)](LMB_HW3_Report_402101996.pdf) · [LaTeX source](LMB_HW3_Report_402101996.tex) · [Python source](code/)

## Results

| Dataset | Waveforms | PCA variance retained | Selected DBSCAN fit | Silhouette |
| --- | ---: | ---: | --- | ---: |
| Raw zebra finch recording | 4,889 | 74.26% | 2 clusters, 92.66% coverage | 0.749 |
| Pre-extracted spikes | 460 | 89.33% | 3 clusters, 99.13% coverage | 0.755 |

Silhouette was computed on the waveforms assigned by DBSCAN. On the 456 common pre-extracted waveforms, DBSCAN, K-Means, and GMM–EM produced the same partition. The primary one-second analysis found no significant stimulus differences. In the exploratory half-second window, clusters 1 and 2 showed stimulus effects after correction across all nine tests.

![Two-dimensional PCA maps before clustering](figures/pca_unlabelled.png)

## Cluster assignments

Each panel compares methods on the same PCA axes. Gray crosses indicate observations left unassigned by DBSCAN.

**Zebra finch recording**

![Five clustering solutions for the zebra finch recording](figures/zebra_clusters.png)

**Pre-extracted spike waveforms**

![Five clustering solutions for the pre-extracted waveforms](figures/spikes_clusters.png)

## Waveform and stimulus analysis

![Mean waveform and standard deviation by K-Means cluster](figures/mean_waveforms.png)

![Stimulus-aligned rates and bootstrap confidence intervals](figures/stimulus_analysis.png)

## Detection and parameter sensitivity

<details>
<summary>View the preprocessing trace and parameter sweeps</summary>

![Raw and band-pass-filtered trace with detected spikes](figures/preprocessing.png)

![K-Means evaluation as the number of clusters changes](figures/kmeans_sweep.png)

![DBSCAN cluster counts and noise fraction across parameter settings](figures/dbscan_sweep.png)

</details>

## Reproduce the analysis

Use Python 3.10 or later. Download and extract the complete ZIP, which includes the original MATLAB input files. Run these commands from the extracted folder.

```bash
python -m pip install -r requirements.txt
python code/run_analysis.py
```

The analysis reads both `.mat` files in `data/`, writes tabular and array outputs to `results/`, and regenerates the vector figures in `report/figures/`. Use `--help` for custom input and output paths. The Ward distance cache and exact silhouette evaluation can use several hundred megabytes of memory.

| Path | Contents |
| --- | --- |
| `code/` | Detection, PCA, five clustering methods, metrics, and trial-level statistics |
| `data/` | Original MATLAB inputs |
| `results/*_metrics.csv` | Internal validation and common-support comparisons |
| `results/*_sweep.csv` | Full K-Means and DBSCAN parameter sweeps |
| `results/*_labels.csv` and `*_arrays.npz` | Waveforms, PCA coordinates, and model assignments |
| `results/zebra_waveforms.mat` and `.npy` | The 4,889 × 30 detected waveform matrix |
| `results/stimulus_*.csv` | Trial rates, bootstrap intervals, permutation tests, and aligned histogram data |
| `report/` | Scientific article, editable LaTeX source, vector figures, and Arad fonts |
| `assignment/` | English version of the assignment brief and the original course PDF |

The MATLAB waveform export stores peak sample identifiers in both zero-based and one-based conventions. The `peak_sample_zero_based` CSV column uses Python indexing. Cluster IDs are ordered by size within each fit, with `-1` for DBSCAN noise. Metrics are blank in CSV and null in JSON when fewer than two clusters form.

## Build the scientific article

Use XeLaTeX from the extracted archive’s `report/` directory, which includes the fonts, vector figures, and the LaTeX source under its article filename.

```bash
cd report
xelatex -output-driver="xdvipdfmx -E" -interaction=nonstopmode -halt-on-error LMB_HW3_Article_402101996.tex
xelatex -output-driver="xdvipdfmx -E" -interaction=nonstopmode -halt-on-error LMB_HW3_Article_402101996.tex
```
