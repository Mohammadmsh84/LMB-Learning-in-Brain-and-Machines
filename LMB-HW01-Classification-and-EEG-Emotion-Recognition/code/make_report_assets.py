"""Generate every LaTeX table and additional figure from saved numeric results."""
from __future__ import annotations
from collections import Counter
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch
from sklearn.metrics import confusion_matrix
from common import ROOT, RESULTS, COLORS, save_figure, write_json
from eeg_features import load_subject, BANDS
TABLES = ROOT / "tables"
MODELS = ["KNN", "NearestMean", "NaiveBayes", "Parzen"]
EEG_MODELS = ["SVM", "LDA", "DecisionTree", "XGBoost"]
def lr(text): return "\\lr{" + str(text).replace("_", "\\_") + "}"
def pct(value): return lr(f"{100*value:.2f}")
def pm(mean, std):
    return lr("$" + f"{100*mean:.2f}" + r"\pm" + f"{100*std:.2f}" + "$")
def table(name, headers, rows, small=False, resize=False):
    columns = "l" + "c"*(len(headers)-1)
    text = ["% Auto-generated from saved numeric results.",
            "\\begin{center}"]
    if small: text.append("\\small")
    if resize: text.append("\\resizebox{\\textwidth}{!}{%")
    text += ["\\begin{tabular}{" + columns + "}", "\\toprule",
             " & ".join(headers) + r" \\", "\\midrule"]
    text += [" & ".join(map(str, row)) + r" \\" for row in rows]
    text += ["\\bottomrule", "\\end{tabular}"]
    if resize: text.append("}")
    text.append("\\end{center}")
    (TABLES / f"{name}.tex").write_text("\n".join(text)+"\n", encoding="utf-8")
def run():
    TABLES.mkdir(exist_ok=True)
    q1 = json.loads((RESULTS / "q1_results.json").read_text())
    rows = []
    for model in MODELS:
        r = q1["test_metrics"][model]
        rows.append([lr(model), pct(r["accuracy"]), pct(r["f1_macro"]),
                     pct(r["f1_malignant"])])
    table("q1_main", ["طبقه‌بند", "دقت (درصد)", lr("Macro F1"),
                       "امتیاز بدخیم"], rows)
    cv = q1["parameters"]["cv_mean_f1_macro"]
    ks, hs = list(cv["KNN"].items()), list(cv["Parzen"].items())
    rows = []
    for i in range(max(len(ks), len(hs))):
        a = [lr(ks[i][0]), pct(ks[i][1])] if i < len(ks) else ["", ""]
        b = [lr(hs[i][0]), pct(hs[i][1])] if i < len(hs) else ["", ""]
        rows.append(a+b)
    table("q1_cv", [lr("k"), lr("KNN Macro F1"), lr("h"),
                    lr("Parzen Macro F1")], rows)
    size = pd.read_csv(RESULTS / "q1_training_size_summary.csv")
    for metric in ["accuracy", "f1_macro"]:
        rows = []
        for frac in sorted(size.fraction.unique()):
            block = size[size.fraction == frac].set_index("model")
            rows.append([lr(int(frac*100)), lr(int(block.n_train.iloc[0]))] +
                [pm(block.loc[m, metric+"_mean"], block.loc[m, metric+"_std"])
                 for m in MODELS])
        table("q1_size_"+metric, ["درصد آموزش", "تعداد"]+[lr(m) for m in MODELS],
              rows, small=True, resize=True)
    noise = pd.read_csv(RESULTS / "q1_noise_summary.csv")
    for metric in ["accuracy", "f1_macro"]:
        rows = []
        for frac in sorted(noise.noise_fraction.unique()):
            block = noise[noise.noise_fraction == frac].set_index("model")
            rows.append([lr(int(frac*100))] +
                [pm(block.loc[m, metric+"_mean"], block.loc[m, metric+"_std"])
                 for m in MODELS])
        table("q1_noise_"+metric, ["شدت نویز (درصد)"]+[lr(m) for m in MODELS],
              rows, small=True, resize=True)
    inventory = pd.read_csv(RESULTS / "subject_inventory.csv")
    table("q2_inventory", ["آزمودنی", "ترایال", "سگمنت", "منفی", "خنثی", "مثبت"],
          [[lr(int(r.subject)), lr(int(r.trials)), lr(int(r.segments)),
            lr(int(r.negative)), lr(int(r.neutral)), lr(int(r.positive))]
           for _, r in inventory.iterrows()], small=True)
    reps = ["handcrafted"]
    if (RESULTS / "eeg_singlem_summary.csv").exists(): reps.append("singlem")
    summaries, subjects, bests = {}, {}, {}
    for rep in reps:
        summary = pd.read_csv(RESULTS / f"eeg_{rep}_summary.csv")
        subject = pd.read_csv(RESULTS / f"eeg_{rep}_subjects.csv")
        summaries[rep], subjects[rep], bests[rep] = summary, subject, summary.iloc[0]
        table(f"q2_{rep}_summary", ["انتخاب ویژگی", "مدل", lr("Macro F1"),
                                    "دقت (درصد)"],
            [[lr(r.selector), lr(r.model), pm(r.f1_macro_mean, r.f1_macro_std),
              pm(r.accuracy_mean, r.accuracy_std)] for _, r in summary.iterrows()])
        combos = [(s, m) for s in ["F-test", "MI"] for m in EEG_MODELS]
        piv = subject.pivot(index="subject", columns=["selector", "model"], values="f1_macro")
        table(f"q2_{rep}_all_subjects", ["فرد"]+
            [lr(("F" if s == "F-test" else "MI")+"/"+m) for s, m in combos],
            [[lr(int(sid))]+[pct(piv.loc[sid, (s, m)]) for s, m in combos]
             for sid in piv.index], small=True, resize=True)
        audit = json.loads((RESULTS / f"eeg_{rep}_audit.json").read_text())
        if rep == "handcrafted":
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
            for ax, selector in zip(axes, ["F-test", "MI"]):
                counts = Counter(name for row in audit if row["selector"] == selector
                                  for name in row["selected_names"])
                top = counts.most_common(10)[::-1]
                ax.barh([x[0] for x in top], [x[1] for x in top], color=COLORS[0])
                ax.set(xlabel="Selections out of 45 training folds", title=selector,
                       xlim=(0, 45))
            fig.tight_layout(); save_figure(fig, "q2_feature_frequency")
        selected_pred = [r for r in json.loads((RESULTS / f"eeg_{rep}_predictions.json").read_text())
                         if r["selector"] == bests[rep].selector
                         and r["model"] == bests[rep].model]
        cm = confusion_matrix(np.concatenate([r["true"] for r in selected_pred]),
                              np.concatenate([r["predicted"] for r in selected_pred]),
                              labels=[-1, 0, 1])
        write_json(RESULTS / f"eeg_{rep}_best_confusion.json", cm)
    baseline = pd.read_csv(RESULTS / "eeg_handcrafted_baseline.csv").groupby("subject")[
        ["f1_macro", "accuracy"]].mean()
    overview = {"best": {r: bests[r].to_dict() for r in reps},
                "majority_baseline": {"f1_mean": baseline.f1_macro.mean(),
                    "f1_std": baseline.f1_macro.std(ddof=1),
                    "accuracy_mean": baseline.accuracy.mean(),
                    "accuracy_std": baseline.accuracy.std(ddof=1)}}
    if "singlem" in reps:
        best_subjects = {}
        for rep in reps:
            b = bests[rep]
            best_subjects[rep] = subjects[rep][(subjects[rep].selector == b.selector) &
                (subjects[rep].model == b.model)].set_index("subject")
        table("q2_best_subjects", ["آزمودنی", "ویژگی دستی", lr("SingLEM"),
                                   "اختلاف (واحد درصد)"],
            [[lr(int(sid)), pct(best_subjects["handcrafted"].loc[sid, "f1_macro"]),
              pct(best_subjects["singlem"].loc[sid, "f1_macro"]),
              lr(f"{100*(best_subjects['singlem'].loc[sid,'f1_macro']-best_subjects['handcrafted'].loc[sid,'f1_macro']):+.2f}")]
             for sid in best_subjects["handcrafted"].index])
        joined = subjects["handcrafted"].merge(subjects["singlem"],
            on=["subject", "selector", "model"], suffixes=("_hand", "_singlem"))
        joined["difference"] = joined.f1_macro_singlem - joined.f1_macro_hand
        comparisons = joined.groupby(["selector", "model"], as_index=False)["difference"].agg(["mean", "std"])
        comparisons.to_csv(RESULTS / "representation_differences.csv", index=False)
        table("q2_representation_comparison", ["انتخاب ویژگی", "مدل", "اختلاف میانگین"],
              [[lr(r.selector), lr(r.model), lr(f"{100*r['mean']:+.2f}")]
               for _, r in comparisons.iterrows()])
        fig, ax = plt.subplots(figsize=(11.5, 4.1))
        combos = [(s, m) for s in ["F-test", "MI"] for m in EEG_MODELS]
        for j, rep in enumerate(reps):
            frame = summaries[rep].set_index(["selector", "model"])
            ax.bar(np.arange(8)+(j-.5)*.36,
                   [frame.loc[c, "f1_macro_mean"]*100 for c in combos],
                   yerr=[frame.loc[c, "f1_macro_std"]*100 for c in combos],
                   width=.34, capsize=3, label=rep.capitalize())
        ax.axhline(100*baseline.f1_macro.mean(), linestyle=":", color="#555555",
                   label="Training-majority baseline")
        ax.set(xticks=np.arange(8), xticklabels=[f"{s}\n{m}" for s,m in combos],
               ylabel="Macro F1 (%)", ylim=(0, 56))
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(fontsize=8, ncol=3, loc="upper right")
        fig.tight_layout(); save_figure(fig, "q2_representation_comparison")
        fig, ax = plt.subplots(figsize=(11, 3.8))
        ids = best_subjects["handcrafted"].index.to_numpy()
        for rep, marker in [("handcrafted", "o"), ("singlem", "s")]:
            ax.plot(np.arange(15), 100*best_subjects[rep].loc[ids, "f1_macro"],
                    marker=marker, label=rep.capitalize())
        ax.set(xticks=np.arange(15), xticklabels=ids, xlabel="Subject ID",
               ylabel="Macro F1 (%)", ylim=(10, 65))
        ax.legend(); fig.tight_layout(); save_figure(fig, "q2_best_subjects")
        # Pooled counts are diagnostic, not the required mean subject F1.
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
        for ax, rep in zip(axes, reps):
            cm = np.asarray(json.loads((RESULTS / f"eeg_{rep}_best_confusion.json").read_text()))
            ax.imshow(cm, cmap="Blues")
            for (i,j), v in np.ndenumerate(cm):
                ax.text(j,i,str(v),ha="center",va="center",
                        color="white" if v > cm.max()*.6 else "black")
            ax.set(xticks=[0,1,2], yticks=[0,1,2], xticklabels=["-1","0","+1"],
                   yticklabels=["-1","0","+1"], xlabel="Predicted", ylabel="True",
                   title=rep.capitalize())
        fig.tight_layout(); save_figure(fig,"q2_best_confusion")
    trials, labels, _ = load_subject(3)
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 5))
    time = np.arange(5000)/500
    for ch, label in [(0,"Right ear (channel 1)"),(1,"Left ear (channel 4)")]:
        axes[0].plot(time, trials[0,ch], label=label, linewidth=.65, alpha=.85)
        f, p = welch(trials[0,ch],fs=500,nperseg=1000,noverlap=500,nfft=2000)
        axes[1].semilogy(f,p,label=label,linewidth=1.2)
    axes[0].set(xlabel="Time (s)",ylabel="Amplitude (provided units)",xlim=(0,10))
    axes[0].legend(fontsize=8,loc="upper right")
    axes[1].set(xlabel="Frequency (Hz)",ylabel="PSD",xlim=(1,100))
    for _, a,b in BANDS: axes[1].axvspan(a,b,color=COLORS[0],alpha=.05)
    fig.tight_layout(); save_figure(fig,"q2_example_signal")
    write_json(RESULTS / "report_overview.json", overview)
    print(json.dumps(overview,indent=2),flush=True)
if __name__ == "__main__": run()