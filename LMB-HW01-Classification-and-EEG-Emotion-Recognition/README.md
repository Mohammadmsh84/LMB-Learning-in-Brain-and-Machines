# Biomedical Classification and EEG Emotion Recognition

**Learning in Machine and Brain — Homework 1** · Sharif University of Technology

Two independent computational studies: breast cancer classification with classical estimators, and three-class emotion recognition from EEG. The first implements KNN, nearest mean, Gaussian naive Bayes and Parzen-window classifiers from scratch. The second compares hand-crafted signal descriptors with pretrained SingLEM representations, without mixing windows from a trial across folds.

## Experimental design
- **Q1:** Classifier accuracy, macro-F1 and malignant-class F1 on a held-out test split; study nested training-set sizes and additive feature noise. The independent reference implementations are used for validation, not as substitutes for the custom estimators.
- **Q2:** 15 subjects; the original project used lossless selected-ear EEG caches. Overlapping segments are grouped by trial for within-subject stratified three-fold CV. Select 20 features by F-test or mutual information; scale and oversample only on training data. Compare SVM, LDA, decision tree and XGBoost; evaluate fixed three-class macro-F1 and accuracy. SingLEM is the bonus representation; its representation metadata is documented; individual feature arrays are withheld.

## Recorded results
| Q1 method | Accuracy | Macro-F1 | Malignant F1 |
|---|---:|---:|---:|
| KNN | 95.32% | 94.86% | 93.33% |
| Nearest Mean | 91.23% | 90.48% | 87.80% |
| Gaussian NB | 91.23% | 90.54% | 88.00% |
| Parzen | 94.74% | 94.29% | 92.68% |

Handcrafted F-test + SVM: mean macro-F1 0.3357 ± 0.0768, accuracy 0.4011. SingLEM MI + LDA: macro-F1 0.3156 ± 0.0672, accuracy 0.3693. Majority baseline macro-F1 0.1961 and accuracy 0.4254: class imbalance makes accuracy alone misleading. Neither result demonstrates subject-independent generalization. The archived validation reports 13 passed checks, including independent estimator agreement, isolated trials and train-only preprocessing.

## Reproduce
Extract the public source package and obtain authorized input datasets separately, then install the versions recorded in `results/environment.json` (NumPy, SciPy, pandas, Matplotlib, scikit-learn, XGBoost, PyTorch). Run `python code/run_all.py --skip-bonus` for mandatory results, or `python code/run_all.py` for all experiments; the bonus may require the external SingLEM checkpoint referenced in `results/provenance.json`. Public release includes source and aggregate evaluation tables, but not private datasets, predictions, fold-level logs or original report. The original EEG unit assumption for the pretrained representation is microvolts, not explicitly documented by the supplied data.


## Public release scope

This is the publication-safe edition of the original coursework. It intentionally excludes raw input data, recordings, individual participant files and predictions, identifiers, original personal reports, and third-party raw images. The archived output plots are provided for analysis and include anonymous or simulated signal labels where applicable. The experiments are not rerun here; obtaining authorized input data is necessary for full reproducibility.

The original numeric seed corresponded to a student identifier. The released default seed is 1996; exact splits may therefore differ from the archived aggregate results.

## Source and aggregate results

- [Download the source code and aggregate numerical results](source-and-aggregate-results.zip) (original source hierarchy).
- [Source file index](SOURCE_INDEX.txt). The same source files and aggregate results are also available directly in their original folders below.
- [results/eeg_handcrafted_summary.csv](results__eeg_handcrafted_summary.csv)
- [results/eeg_singlem_summary.csv](results__eeg_singlem_summary.csv)
- [results/q1_noise_summary.csv](results__q1_noise_summary.csv)
- [results/q1_training_size_summary.csv](results__q1_training_size_summary.csv)
- [results/representation_differences.csv](results__representation_differences.csv)
- [results/report_overview.json](results__report_overview.json)
- [results/validation.json](results__validation.json)
- [results/environment.json](results__environment.json)
- [results/feature_definitions.json](results__feature_definitions.json)
- [results/singlem_metadata.json](results__singlem_metadata.json)

## Output gallery

An example direct EEG waveform is omitted from this public edition; derived classification summaries are retained.



These recorded outputs are from the source submission; their original locations are indicated.

**q1 confusion** — archived as `figures/q1_confusion.png`.

![q1 confusion](q1_confusion.png)

**q1 noise** — archived as `figures/q1_noise.png`.

![q1 noise](q1_noise.png)

**q1 scatter** — archived as `figures/q1_scatter.png`.

![q1 scatter](q1_scatter.png)

**q1 training size** — archived as `figures/q1_training_size.png`.

![q1 training size](q1_training_size.png)

**q2 best confusion** — archived as `figures/q2_best_confusion.png`.

![q2 best confusion](q2_best_confusion.png)

**q2 best subjects** — archived as `figures/q2_best_subjects.png`.

![q2 best subjects](q2_best_subjects.png)


**q2 feature frequency** — archived as `figures/q2_feature_frequency.png`.

![q2 feature frequency](q2_feature_frequency.png)

**q2 representation comparison** — archived as `figures/q2_representation_comparison.png`.

![q2 representation comparison](q2_representation_comparison.png)


## Provenance

Educational coursework. Reported metrics describe the supplied experiments and are not independent clinical or generalization guarantees. No blanket license is asserted for third-party assets.
