"""Insert actual numerical outputs into the single editable LaTeX report."""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT, CATEGORIES


def table(headers, rows, align=None):
    align = align or "l" + "r"*(len(headers)-1)
    text = [r"\begin{latin}", r"\begin{center}\small",
            r"\resizebox{\linewidth}{!}{\begin{tabular}{"+align+"}", r"\toprule",
            " & ".join(headers) + r" \\", r"\midrule"]
    text.extend(" & ".join(str(v) for v in row) + r" \\" for row in rows)
    text += [r"\bottomrule", r"\end{tabular}}\end{center}", r"\end{latin}"]
    return "\n".join(text)


def number(value, decimals=3):
    return "--" if pd.isna(value) else f"{value:.{decimals}f}"


def model_results():
    folder = ROOT / "results/model"
    if not (folder / "metrics.csv").exists():
        return "بخش محاسباتی هنوز اجرا نشده است؛ نتیجه‌ای برای آن گزارش نشده است."
    metrics = pd.read_csv(folder / "metrics.csv")
    category = pd.read_csv(folder / "category_metrics.csv")
    selected = json.loads((folder / "selected_models.json").read_text())
    text = ["تمام اعداد این بخش از اجرای واقعی کد روی مجموعهٔ اصلی و بخش آزمون ۶۰۰تصویری به دست آمده‌اند. "
            "نتیجهٔ انسانی در این جدول‌ها وجود ندارد. جدول اول، مقایسهٔ اصلی و اثر کاهش بُعد را نشان می‌دهد."]
    rows = []
    for row in metrics[metrics.condition == "original"].itertuples():
        dim = next(x["n_features"] for x in selected if x["representation"] == row.representation and x["model"] == row.model)
        rows.append([row.representation, row.model, dim, number(row.accuracy*100, 2), number(row.auc),
                     number(row.brier), f"{row.confidence_mean:.3f} $\\pm$ {row.confidence_sd:.3f}"])
    text.append(table(["Features", "Classifier", "Dimensions", "Accuracy (\\%)", "AUC", "Brier", "Confidence mean $\\pm$ SD"], rows))
    full = metrics[(metrics.condition == "original") & (metrics.representation == "Full")].set_index("model")
    winner = full.accuracy.idxmax()
    text.append("در ویژگی کامل، دقت آزمونِ \\lr{"+winner+"} بیشتر است؛ دقت \\lr{SVM} برابر \\lr{"+
                f"{full.loc['SVM','accuracy']*100:.2f}"+"} درصد و دقت \\lr{MLP} برابر \\lr{"+
                f"{full.loc['MLP','accuracy']*100:.2f}"+"} درصد است. این مقایسه توصیفیِ همین تقسیم است و آزمون معنی‌داری یا تضمین برتری روی هر مجموعه‌ای نیست.")
    for name in ["SVM", "MLP"]:
        p = metrics[(metrics.condition == "original") & (metrics.representation == "PCA95") & (metrics.model == name)].iloc[0]
        delta = (p.accuracy-full.loc[name, "accuracy"])*100
        text.append("تغییر دقت \\lr{"+name+"} با \\lr{PCA} برابر \\lr{"+f"{delta:+.2f}"+
                    "} واحد درصد است. افزایش یا کاهش این مقدار، نتیجهٔ اندازه‌گیری است و از شرط حفظ واریانس به‌تنهایی قابل پیش‌بینی نبود.")
        text.append("تغییر میانگین اطمینان همان مدل بعد از کاهش بُعد \\lr{"+
                    f"{p.confidence_mean-full.loc[name,'confidence_mean']:+.3f}"+"} است؛ اطمینان و دقت دو خروجی جدا هستند.")
    text.append(r"\subsection{تنظیمات منتخب و زمان اجرا}")
    rows = []
    for row in selected:
        params = row["params"]
        label = f"{params['kernel']}, C={params['C']}" if row["model"] == "SVM" else \
            f"hidden={','.join(map(str,params['hidden']))}; alpha={params['alpha']}; epoch={row['best_epoch']}"
        rows.append([row["representation"], row["model"], label,
                     number(row["validation_accuracy_for_selection"]*100, 2),
                     number(row["final_fit_seconds"], 3)])
    text.append(table(["Features", "Model", "Selected settings", "Validation acc. (\\%)", "Fit time (s)"], rows))
    text.append("زمان جدول، زمان برازش مدل منتخب است؛ جست‌وجوی همهٔ تنظیمات و استخراج ویژگی در آن جمع نشده‌اند. "
                "زمان \\lr{SVM} کالیبراسیون پنج‌تایی را هم شامل می‌شود؛ بنابراین مقایسهٔ خام زمان با \\lr{MLP} به معنای مقایسهٔ عملیات یکسان نیست.")
    search = pd.read_csv(folder / "validation_search.csv")
    for name in ["SVM", "MLP"]:
        scores = search[(search.representation == "Full") & (search.model == name)].validation_accuracy
        text.append("در جست‌وجوی ویژگی کاملِ \\lr{"+name+"}، دقت اعتبارسنجی با تنظیمات مختلف از \\lr{"+
                    f"{scores.min()*100:.2f}"+"} تا \\lr{"+f"{scores.max()*100:.2f}"+
                    "} درصد تغییر کرده است. این دامنه اثر عملی انتخاب تنظیمات را نشان می‌دهد.")
    pca = pd.read_csv(folder / "pca_variance.csv")
    text.append("تعداد مؤلفه‌های باقی‌مانده \\lr{"+str(len(pca))+"} و واریانس تجمعی آن‌ها \\lr{"+
                f"{pca.cumulative_variance.iloc[-1]*100:.2f}"+"} درصد است. فایل‌های زمان و واریانس برای بازبینی در بسته موجودند.")
    text.append(r"\subsection{پایداری در نویز و چرخش}")
    rows = [[r.representation, r.model, r.condition, number(r.accuracy*100, 2), number(r.auc), number(r.confidence_mean)]
            for r in metrics.itertuples()]
    text.append(table(["Features", "Model", "Condition", "Accuracy (\\%)", "AUC", "Mean confidence"], rows))
    for name in ["SVM", "MLP"]:
        m = metrics[(metrics.representation == "Full") & (metrics.model == name)].set_index("condition")
        for cond, fa in [("noise", "نویز"), ("rotation", "چرخش")]:
            delta = (m.loc[cond, "accuracy"]-m.loc["original", "accuracy"])*100
            cd = m.loc[cond, "confidence_mean"]-m.loc["original", "confidence_mean"]
            text.append("در \\lr{"+name+"}، وضعیت "+fa+" نسبت به تصویر اصلی دقت را \\lr{"+f"{delta:+.2f}"+
                        "} واحد درصد و میانگین اطمینان را \\lr{"+f"{cd:+.3f}"+"} تغییر داده است. هیچ‌یک از این وضعیت‌ها برای آموزش مجدد مصرف نشده‌اند.")
    for condition, fa in [("noise", "نویز"), ("rotation", "چرخش")]:
        f = metrics[(metrics.representation == "Full") & (metrics.condition == condition)]
        acc_winner = f.loc[f.accuracy.idxmax(), "model"]
        auc_winner = f.loc[f.auc.idxmax(), "model"]
        text.append("در وضعیت "+fa+"، بالاترین دقت متعلق به \\lr{"+acc_winner+"} و بالاترین \\lr{AUC} متعلق به \\lr{"+
                    auc_winner+"} است؛ بنابراین پاسخ به پایداری به سنجهٔ انتخاب‌شده نیز وابسته است.")
    text.append(r"\subsection{خروجی به تفکیک چهار دسته}")
    text.append("در جدول‌های دسته‌ای، هر خانهٔ دسته بر مبنای ۱۵۰ تصویر است؛ ستون کل بر مبنای ۶۰۰ تصویر است. "
                "ترتیب ستون‌ها سر، نزدیک، میانی و دور است. جدول اول دقت بر حسب درصد را نشان می‌دهد.")
    for metric, headers in [("accuracy", ["Features / model / condition", "All", "Head", "Near", "Middle", "Far"]),
                            ("confidence", ["Features / model / condition", "All", "Head", "Near", "Middle", "Far"])]:
        rows = []
        for (representation, name, condition), rows_group in category.groupby(["representation", "model", "condition"], sort=False):
            lookup = rows_group.set_index("category")
            values = []
            for cat in ["All"] + CATEGORIES:
                r = lookup.loc[cat]
                values.append(number(r.accuracy*100, 2) if metric == "accuracy" else
                              f"{r.confidence_mean:.3f} $\\pm$ {r.confidence_sd:.3f}")
            rows.append([f"{representation} / {name} / {condition}"] + values)
        if metric == "confidence":
            text.append("جدول بعدی میانگین و انحراف معیار اطمینان را در مقیاس \\lr{[0.5,1]} نشان می‌دهد.")
        text.append(table(headers, rows))
    text.append(r"\subsection{اطمینانِ پاسخ‌های درست و اشتباه و کالیبراسیون}")
    rows = [[r.representation, r.model, r.condition, number(r.confidence_correct), number(r.confidence_incorrect),
             number(r.brier), number(r.ece)] for r in metrics.itertuples()]
    text.append(table(["Features", "Model", "Condition", "Conf. correct", "Conf. wrong", "Brier", "ECE"], rows))
    highest_confidence = full.confidence_mean.idxmax()
    text.append("در وضعیت اصلی با ویژگی کامل، بیشترین میانگین اطمینان متعلق به \\lr{"+highest_confidence+
                "} و بیشترین دقت متعلق به \\lr{"+winner+"} است. برای قضاوت دربارهٔ بیش‌اطمینانی باید دقت، اطمینان و نمودار قابلیت اعتماد را هم‌زمان دید؛ میانگین اطمینان به‌تنهایی معیار انتخاب بهترین مدل نیست.")
    text.append("مقادیر \\lr{Brier} و خطای کالیبراسیون \\lr{ECE} بالا برای بعضی وضعیت‌ها می‌توانند نشان دهند که تغییر توزیع تصویر، کیفیت احتمال را هم عوض کرده است. کالیبراسیون فقط در دادهٔ اصلیِ برازش انجام شده و روی نویز، چرخش یا آزمون دوباره تنظیم نشده است.")
    rotated_mlp = metrics[(metrics.representation == "Full") & (metrics.model == "MLP") & (metrics.condition == "rotation")].iloc[0]
    original_mlp = full.loc["MLP"]
    text.append("نمونهٔ روشنِ جداشدن اطمینان از دقت، \\lr{MLP} با چرخش است: دقت از \\lr{"+
                f"{original_mlp.accuracy*100:.2f}"+"} به \\lr{"+f"{rotated_mlp.accuracy*100:.2f}"+
                "} درصد می‌رسد، اما اطمینان از \\lr{"+f"{original_mlp.confidence_mean:.3f}"+"} به \\lr{"+
                f"{rotated_mlp.confidence_mean:.3f}"+"} تغییر می‌کند؛ کاهش دقت الزاماً به کاهش اطمینان منجر نشده است.")
    return "\n\n".join(text)


def human_results():
    folder = ROOT / "results/behavioral"
    quality = json.loads((folder / "quality.json").read_text()) if (folder / "quality.json").exists() else {}
    if quality.get("n_subjects", 0) == 0:
        return ("\\textbf{هنوز دادهٔ واقعی آزمودنی دریافت نشده است.} بنابراین دقت، زمان پاسخ، اطمینان و مقایسهٔ انسان با مدل قابل گزارش عددی نیستند. "
                "کد آزمایش، فرم خالی داده، فرهنگ ستون‌ها و تحلیل‌گر آماده‌اند. پس از تکمیل اجرای \\lr{P01} و \\lr{P02}، "
                "اسکریپت تحلیل جدول جدا برای هر فرد، میانگین افراد، جدول پاسخ درست/اشتباه و نمودارهای لازم را تولید می‌کند. "
                "برای نویز و چرخش، مقایسهٔ مدل و انسان فقط روی شناسه‌های مشترک انجام می‌شود. "
                "پرسش مربوط به هم‌جهتی تغییر اطمینان و دقت انسان تا آن زمان پاسخ تجربی ندارد.")
    subject = pd.read_csv(folder / "participant_summary.csv")
    group = pd.read_csv(folder / "group_summary.csv")
    text = ["این جدول‌ها از فایل‌های واقعی ثبت‌شده ساخته شده‌اند. ردیفِ بدون پاسخ در شمارش کل حفظ شده ولی از مخرج دقتِ پاسخ‌های معتبر جدا شده است. "
            "میانگین گروه، میانگین بدون وزنِ میانگین افراد است؛ خروجی تجمیع تمام تکرارها نیز جدا ذخیره شده است."]
    rows = [[r.subject_id, r.condition, r.category, r.n_trials, r.n_responses, number(r.accuracy*100, 2),
             number(r.decision_rt_ms_mean, 1), number(r.confidence_mean*100, 2), number(r.confidence_sd*100, 2)]
            for r in subject.itertuples()]
    text.append(table(["Subject", "Condition", "Category", "Trials", "Responses", "Acc. (\\%)", "RT (ms)", "Conf. mean", "Conf. SD"], rows))
    rows = [[r.condition, r.category, r.n_subjects, number(r.accuracy_group_mean*100, 2),
             number(r.decision_rt_ms_mean_group_mean, 1), number(r.confidence_mean_group_mean*100, 2)] for r in group.itertuples()]
    text.append(table(["Condition", "Category", "Subjects", "Mean acc. (\\%)", "Mean RT (ms)", "Mean confidence"], rows))
    all_subject = subject[subject.category == "All"]
    rows = [[r.subject_id, r.condition, number(r.confidence_correct*100, 2), number(r.confidence_incorrect*100, 2),
             r.n_correct_confidence, r.n_incorrect_confidence] for r in all_subject.itertuples()]
    text.append("اطمینان برای پاسخ‌های درست و اشتباه جداگانه، در مقیاس صفر تا صد:")
    text.append(table(["Subject", "Condition", "Conf. correct", "Conf. wrong", "Correct N", "Wrong N"], rows))
    paired_path = folder / "paired_condition_comparison.csv"
    if paired_path.exists():
        paired = pd.read_csv(paired_path)
        all_pairs = paired[paired.category == "All"]
        rows = [[r.subject_id, r.challenge, r.n_paired_choices, number(r.accuracy_original*100, 2),
                 number(r.accuracy_challenge*100, 2), number(r.confidence_original*100, 2), number(r.confidence_challenge*100, 2)]
                for r in all_pairs.itertuples()]
        text.append("برای سنجش اثر چالش، جدول زیر فقط تصاویر یکسانِ دارای پاسخ در هر دو وضعیت را مقایسه می‌کند؛ "
                    "با مقایسهٔ مستقیم ۶۰۰ تصویر اصلی و ۲۴۰ تصویر چالش یکسان نیست. اطمینان نیز بر زوج‌های دارای دو نمرهٔ معتبر محاسبه شده است.")
        text.append(table(["Subject", "Challenge", "Paired N", "Original acc. (\\%)", "Challenge acc. (\\%)", "Original conf.", "Challenge conf."], rows))
        for r in all_pairs.itertuples():
            text.append("برای فرد \\lr{"+r.subject_id+"} در \\lr{"+r.challenge+"}، تغییر دقتِ جفت‌شده \\lr{"+
                        f"{r.accuracy_change*100:+.2f}"+"} واحد درصد و تغییر اطمینان \\lr{"+f"{r.confidence_change*100:+.2f}"+
                        "} از صد بوده است. این دو تغییر باید کنار تعداد پاسخ معتبر و اثر تکرار محرک تفسیر شوند.")
    matched_path = folder / "matched_model_human.csv"
    if matched_path.exists():
        matched = pd.read_csv(matched_path)
        matched = matched[(matched.category == "All") & (matched.representation == "Full")]
        rows = [[r.subject_id, r.condition, r.model, r.n_matched, number(r.human_accuracy*100,2),
                 number(r.model_accuracy*100,2), number(r.human_confidence), number(r.model_confidence)] for r in matched.itertuples()]
        text.append("مقایسهٔ مستقیم انسان و مدل با ویژگی کامل، روی شناسه‌های آزمون یکسان؛ اطمینان انسانی نرمال‌شده است:")
        text.append(table(["Subject", "Condition", "Model", "Matched N", "Human acc. (\\%)", "Model acc. (\\%)", "Human conf.", "Model conf."], rows))
    text.append(r"\resultfigure{human_performance.png}{دقت، زمان پاسخ و اطمینان افراد و میانگین گروه در دادهٔ آزمون.}")
    if (ROOT / "figures/human_model_confidence.png").exists():
        text.append(r"\resultfigure[0.8]{human_model_confidence.png}{مقایسهٔ اطمینان و دقت مدل و انسان؛ مقیاس‌های اطمینان معنای یکسان فرض نشده‌اند.}")
    for condition, r in group[group.category == "All"].set_index("condition").iterrows():
        text.append("در وضعیت \\lr{"+condition+"}، میانگین دقت افراد \\lr{"+f"{r.accuracy_group_mean*100:.2f}"+
                    "} درصد و میانگین اطمینان آن‌ها \\lr{"+f"{r.confidence_mean_group_mean*100:.2f}"+"} از صد بوده است.")
    return "\n\n".join(text)


def submission_status():
    qpath = ROOT / "results/behavioral/quality.json"
    q = json.loads(qpath.read_text()) if qpath.exists() else {}
    model_ready = (ROOT / "results/model/metrics.csv").exists()
    video = ROOT / "video/psychophysics_task_demo.mp4"
    return ("بخش مدل: " + ("اجرا شده و نتایج عددی و نمودارها موجودند." if model_ready else "نیازمند اجرا است.") +
            " بخش انسانی: " + ("حداقل دو اجرای پایهٔ کامل ثبت شده است." if q.get("complete_for_submission") else
            "دادهٔ پایهٔ کامل از حداقل دو نفر هنوز ثبت نشده و بسته هنوز برای تحویل نهاییِ این بخش کامل نیست.") +
            " ویدئوی توضیح عضو گروه: " + ("فایل در مسیر مقرر موجود است؛ محتوا و مدت آن باید پیش از تحویل بازبینی شود." if video.exists() else
            "باید توسط یکی از اعضای گروه ضبط و با نام تعیین‌شده در پوشهٔ ویدئو قرار گیرد.") +
            " پس از افزودن این موارد، گزارش و بستهٔ نهایی باید دوباره ساخته شوند.")


def main():
    path = ROOT / "report/final_report.tex"
    source = path.read_text(encoding="utf-8")
    for name, value in [("MODEL_RESULTS", model_results()), ("HUMAN_RESULTS", human_results()), ("SUBMISSION_STATUS", submission_status())]:
        pattern = rf"(% BEGIN_{name}\n).*?(\n% END_{name})"
        source, count = re.subn(pattern, lambda match: match.group(1)+value+match.group(2), source, flags=re.S)
        if count != 1:
            raise RuntimeError(f"Expected exactly one {name} block.")
    path.write_text(source, encoding="utf-8")
    print("Updated report/final_report.tex from actual saved outputs.")


if __name__ == "__main__":
    main()
