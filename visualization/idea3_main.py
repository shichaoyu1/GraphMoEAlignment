"""Paired Brier differences for the fixed MRI sequence experiment."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw_main(summary, output):
    methods = [("t2", "T2"), ("t2+flair", "T2 + FLAIR"),
               ("t1+t1ce+t2+flair", "All four"), ("uniform2", "Random pair")]
    panels = [("matching", "MRI matching", "Donor MRI minus own MRI"),
              ("vs_report", "Predictive gain", "Report alone minus report with own MRI")]
    ink, muted, accent = "#17344b", "#526b80", "#00796b"
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.235, right=.92, bottom=.155, top=.82, wspace=.33)
    for ax, (key, title, subtitle) in zip(axes, panels):
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=14, pad=28)
        ax.text(0, 1.028, subtitle, transform=ax.transAxes, color=muted, fontsize=10)
        ax.axvline(0, color="#8496a4", lw=1.1, ls="--")
        ax.grid(axis="x", color="#dfe7ed", lw=.65)
        ax.set_yticks([])
        ax.set_ylim(-.65, 13.65)
        ax.tick_params(length=0, pad=7, colors=muted)
        ax.spines[:].set_visible(False)
        transform = ax.get_yaxis_transform()
        for i, cohort in enumerate(("UTSW", "WAW", "TCGA")):
            data = summary["cohorts"][cohort]["all"]["raw"]
            top = 13 - 5*i
            if ax is axes[0]:
                ax.text(-.72, top-1, cohort, transform=transform, va="center",
                        fontsize=12, color=ink, weight="bold")
                ax.text(-.72, top-2, f"n = {data['n']}", transform=transform,
                        va="center", fontsize=10, color=muted)
            if i:
                ax.axhline(top+1, color="#dfe7ed", lw=.8)
            for j, (method, label) in enumerate(methods):
                stat = data["methods"][method][key]
                lo, hi = stat["ci95"]
                x, y = stat["estimate"], top-j
                focus = method == "t2+flair"
                color = accent if focus else muted
                style = dict(transform=transform, color=color, va="center",
                             weight="bold" if focus else "normal", fontsize=10)
                if ax is axes[0]:
                    ax.text(-.05, y, label, ha="right", **style)
                ax.plot([lo, hi], [y, y], lw=2.7 if focus else 1.6, color=color,
                        solid_capstyle="round", zorder=3)
                ax.plot(x, y, "D" if focus else "o", ms=7 if focus else 6,
                        color=color, mec="white", mew=.75, zorder=4)
                ax.text(1.18, y, f"{x:+.4f}", ha="right", **style)
    fig.text(.025, .94, "Grade 2 vs 3 under the molecular rule", fontsize=17, weight="bold", color=ink)
    fig.text(.025, .04, "Uncalibrated predictions  •  Paired Brier differences with 95% bootstrap intervals"
             "  •  Positive values favor the patient’s own MRI", color=muted, fontsize=10)
    fig.savefig(output / "main.png", dpi=180)
    fig.savefig(output / "main.pdf")
    plt.close(fig)


def write_results(summary, output):
    def ci(estimate):
        lo, hi = estimate["ci95"]
        return f"{estimate['estimate']:+.5f} [{lo:+.5f}, {hi:+.5f}]"

    lines = ["# Idea 3 · A 态下的 MRI 匹配与预测收益", "",
             f"模式 {summary['mode']}，训练种子基数 {summary['seed_bases']}。三个队列已参与前期探索。",
             "每个种子先独立计分，按患者平均跨种子损失。区间以训练结果、校准和供体池为条件。",
             "", "![MRI matching and predictive gain](main.png)", "",
             "## 固定 T2+FLAIR 的原始结果", "",
             "|队列|人数|交换数|本人 Brier|供体 Brier|供体减本人及 95% 区间|仅报告减本人及 95% 区间|",
             "|---|---:|---:|---:|---:|---|---|"]
    for name, cohort in summary["cohorts"].items():
        raw = cohort["all"]["raw"]
        t = raw["methods"]["t2+flair"]
        lines.append(f"|{name}|{raw['n']}|{raw['directed_swaps']}|{t['own']['estimate']:.5f}|{t['donor']:.5f}|"
                     f"{ci(t['matching'])}|{ci(t['vs_report'])}|")
    lines += ["", "仅报告指共享模型禁用 MRI。独立逻辑回归只在激活的训练病例上拟合。"
              "随机双序列对六个组合的损失等权平均。正差值支持固定 T2+FLAIR。", "",
              "|队列|对照|对照 Brier|对照减 T2+FLAIR 及 95% 区间|", "|---|---|---:|---|"]
    for name, cohort in summary["cohorts"].items():
        raw = cohort["all"]["raw"]
        for key, label in [("report","仅报告"), ("report_lr","独立报告逻辑回归"), ("t2","T2"),
                           ("uniform2","随机双序列"), ("t1+t1ce+t2+flair","全四条")]:
            lines.append(f"|{name}|{label}|{raw['methods'][key]['own']['estimate']:.5f}|"
                         f"{ci(raw['effects'][key + '_minus_target'])}|")
    lines += ["", "## 按参考等级拆分", "",
              "分级只用于计分后分组，不改变供体池。每组内按原折重抽受者，正值支持本人 T2+FLAIR。", "",
              "|队列|等级|人数|本人 Brier|本人匹配优势|相对同模型仅报告|相对独立报告模型|",
              "|---|---|---:|---:|---|---|---|"]
    for name, cohort in summary["cohorts"].items():
        for grade, values in cohort["all"]["raw"]["by_grade"].items():
            lines.append(f"|{name}|{grade}|{values['n']}|{values['own']:.5f}|{ci(values['matching'])}|"
                         f"{ci(values['vs_report'])}|{ci(values['vs_lr'])}|")
    lines += ["", "## 敏感性分析", "",
              "每次在同一交换池内一对一重排影像身份，保留固定点。最后一列按六个双序列的最大匹配差值校正。"
              "检验依赖池内可交换性，未校正跨队列、历史探索或多种分析口径。", "",
              "|队列|供体范围|概率|人数|本人匹配优势|相对仅报告收益|单侧 p|六组合校正 p|",
              "|---|---|---|---:|---|---|---:|---:|"]
    for name, cohort in summary["cohorts"].items():
        for scope, modes in cohort.items():
            for mode, block in modes.items():
                t = block["methods"]["t2+flair"]
                test = block["permutation"]
                lines.append(f"|{name}|{scope}|{mode}|{block['n']}|{ci(t['matching'])}|{ci(t['vs_report'])}|"
                             f"{test['p_one_sided']:.4f}|{test['p_max_six']:.4f}|")
    lines += ["", "same_report 限四个模型可见分子字段编码完全相同，包含相同的缺失编码。"
              "within_site 限同一取材点。两者均排除没有其他供体的患者。"
              "utsw_calibrated 只用 UTSW 折外结果拟合截距。",
              "", "[逐患者损失](patient_results.csv) · [分种子结果](seeds.csv) · [全部子集及分折效应](summary.json)"]
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
