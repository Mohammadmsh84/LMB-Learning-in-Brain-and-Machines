# Rapid Animal Recognition and Decision Confidence

**Learning in Machine and Brain — Homework 2** · Sharif University of Technology

A rapid natural-image animal/non-animal categorization experiment and an independent four-stage HMAX implementation, comparing human confidence with classifier probabilities. This is not a full reproduction of the original PNAS/CNS architecture.

## Design and methodology
- **Stimuli:** 1,200 256 × 256 JPEGs, 600 animals and 600 matched distractors; four distance categories, 150 per class/category. The original manifest partitions 480 fit / 120 validation / 600 test images. Seven duplicate pairs (1,193 unique pixel images) remain inside a single partition.
- **HMAX:** S1 normalized Gabor responses (eight sizes, four orientations); C1 spatial and adjacent-scale max pooling; S2 Gaussian similarity to 256 imprinted prototypes (128 each of 4 × 4 and 8 × 8 patches, fit-only); C2 max pooling across position and bands. Compare full standardized C2 and 95%-variance PCA; fit-only preprocessing, validation selection, calibrated SVM and softmax MLP.
- **Psychophysics:** fixation, brief target, gray ISI, pixel-scrambled mask, binary F/J response, 0–100 confidence rating. Requested 500/20/30/80 ms; actual display refresh quantizes durations. Baseline and extra noise/rotation conditions; compare only matched images where appropriate.
- **Evaluation:** accuracy, Wilson confidence intervals, per-category performance, confusion counts, AUC, Brier score, log loss, ECE, confidence-vs-correctness, Gaussian noise (sigma 0.15) and rotations up to ±90°.

## Final English report (later version)
On each observer's original test set, accuracy was 85.3% and 83.3%; on 291 shared test images, 86.6% and 85.6%, versus 77.3% for full SVM and 75.6% for full MLP. On all 600 model test stimuli, the final report records 78.2% SVM and 76.0% MLP accuracy (AUC 0.867 and 0.858). PCA retains 95.027% with 137 of 256 components. Matched human trials: 83.6% original, 75.3% noise, 78.2% rotation. These are descriptive results from two observers; logged timing is software timing, not photodiode verification.

## Earlier executable package (separate snapshot)
| Model | Original | Noise | Rotation |
|---|---:|---:|---:|
| Full SVM | 78.67% | 58.33% | 61.67% |
| Full MLP | 76.17% | 55.00% | 62.67% |
| PCA95 SVM | 77.00% | 59.00% | 62.50% |
| PCA95 MLP | 72.50% | 58.67% | 59.50% |

These values are from the supplied earlier CSV, not the later report. The earlier behavioral folder contains templates and quality flags but not raw recordings; its checker says incomplete. The final-report plots are identified separately; the reported human findings are descriptive and not reproducible from raw trials in this public repository. No missing trial data have been invented.

## Reproduce
Extract the public source package and obtain authorized input datasets separately; `python -m pip install -r code/requirements.txt`, `python code/prepare_data.py --offline`, `python code/run_model.py --workers 4`. For actual behavioral collection use PsychoPy Standalone and `code/start_task.py`; then analyze recorded trials with `python code/analyze_behavioral.py`. The supplied private snapshots are not redistributed. The final report used editable LaTeX and was compiled separately; the report itself is not redistributed here. Source dataset credit: Serre, Oliva & Poggio, PNAS 104, 6424–6429 (2007), DOI 10.1073/pnas.0700622104; author-hosted dataset [Serrelab/SerreOlivaPoggio-PNAS07](https://huggingface.co/datasets/Serrelab/SerreOlivaPoggio-PNAS07), CC BY-NC 4.0; refer to the preserved dataset card and source-image terms. The original demo MP4 and raw trials are not redistributed.


## Public release scope

This is the publication-safe edition of the original coursework. It intentionally excludes raw input data, recordings, individual participant files and predictions, identifiers, original personal reports, and third-party raw images. The archived output plots are provided for analysis and include anonymous or simulated signal labels where applicable. The experiments are not rerun here; obtaining authorized input data is necessary for full reproducibility.

Raw trial files were not included in the earlier executable snapshot, and original stimulus photographs are not redistributed as standalone data. Attribution and dataset acquisition link are in the preserved dataset card.

## Source and aggregate results

- [Download the source code and aggregate numerical results](source-and-aggregate-results.zip) (original source hierarchy).
- [Source file index](SOURCE_INDEX.txt).
- [results/model/category_metrics.csv](results__model__category_metrics.csv)
- [results/model/metrics.csv](results__model__metrics.csv)
- [results/model/mlp_learning_curves.csv](results__model__mlp_learning_curves.csv)
- [results/model/pca_variance.csv](results__model__pca_variance.csv)
- [results/model/reliability.csv](results__model__reliability.csv)
- [results/model/validation_search.csv](results__model__validation_search.csv)
- [data/split_counts.csv](data__split_counts.csv)
- [data/audit.json](data__audit.json)
- [data/DATASET_CARD.md](data__DATASET_CARD.md)
- [results/model/selected_models.json](results__model__selected_models.json)
- [results/verification_tests.txt](results__verification_tests.txt)
- [submission_status.json](submission_status.json)

## Output gallery



These recorded outputs are from the source submission; their original locations are indicated.

### Earlier executable model outputs

**category Full** — archived as `figures/category_Full.png`.

![category Full](category_Full.png)

**category PCA95** — archived as `figures/category_PCA95.png`.

![category PCA95](category_PCA95.png)

**confidence accuracy** — archived as `figures/confidence_accuracy.png`.

![confidence accuracy](confidence_accuracy.png)

**confusion Full** — archived as `figures/confusion_Full.png`.

![confusion Full](confusion_Full.png)

**confusion PCA95** — archived as `figures/confusion_PCA95.png`.

![confusion PCA95](confusion_PCA95.png)

**hmax stages** — archived as `figures/hmax_stages.png`.

![hmax stages](hmax_stages.png)

**pca variance** — archived as `figures/pca_variance.png`.

![pca variance](pca_variance.png)

**reliability Full** — archived as `figures/reliability_Full.png`.

![reliability Full](reliability_Full.png)

**reliability PCA95** — archived as `figures/reliability_PCA95.png`.

![reliability PCA95](reliability_PCA95.png)

**roc Full** — archived as `figures/roc_Full.png`.

![roc Full](roc_Full.png)

**roc PCA95** — archived as `figures/roc_PCA95.png`.

![roc PCA95](roc_PCA95.png)


**transform examples** — archived as `figures/transform_examples.png`.

![transform examples](transform_examples.png)

### Final English report outputs

**final category Full** — archived as `final-report/figures/category_Full.png`.

![final category Full](final-category_Full.png)

**final category PCA95** — archived as `final-report/figures/category_PCA95.png`.

![final category PCA95](final-category_PCA95.png)

**final confidence accuracy** — archived as `final-report/figures/confidence_accuracy.png`.

![final confidence accuracy](final-confidence_accuracy.png)

**final confusion Full** — archived as `final-report/figures/confusion_Full.png`.

![final confusion Full](final-confusion_Full.png)

**final confusion PCA95** — archived as `final-report/figures/confusion_PCA95.png`.

![final confusion PCA95](final-confusion_PCA95.png)

**final hmax stages** — archived as `final-report/figures/hmax_stages.png`.

![final hmax stages](final-hmax_stages.png)

**final human bonus confidence scatter** — archived as `final-report/figures/human_bonus_confidence_scatter.png`.

![final human bonus confidence scatter](final-human_bonus_confidence_scatter.png)

**final human category performance** — archived as `final-report/figures/human_category_performance.png`.

![final human category performance](final-human_category_performance.png)

**final human model confidence** — archived as `final-report/figures/human_model_confidence.png`.

![final human model confidence](final-human_model_confidence.png)

**final human noise rotation** — archived as `final-report/figures/human_noise_rotation.png`.

![final human noise rotation](final-human_noise_rotation.png)

**final model confidence by category** — archived as `final-report/figures/model_confidence_by_category.png`.

![final model confidence by category](final-model_confidence_by_category.png)

**final pca variance** — archived as `final-report/figures/pca_variance.png`.

![final pca variance](final-pca_variance.png)

**final reliability Full** — archived as `final-report/figures/reliability_Full.png`.

![final reliability Full](final-reliability_Full.png)

**final reliability PCA95** — archived as `final-report/figures/reliability_PCA95.png`.

![final reliability PCA95](final-reliability_PCA95.png)

**final roc Full** — archived as `final-report/figures/roc_Full.png`.

![final roc Full](final-roc_Full.png)

**final roc PCA95** — archived as `final-report/figures/roc_PCA95.png`.

![final roc PCA95](final-roc_PCA95.png)


**final transform examples** — archived as `final-report/figures/transform_examples.png`.

![final transform examples](final-transform_examples.png)


## Provenance

Educational coursework. Reported metrics describe the supplied experiments and are not independent clinical or generalization guarantees. No blanket license is asserted for third-party assets.
