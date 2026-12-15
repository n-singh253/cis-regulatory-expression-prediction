"""Publication figures and the final scientific interpretation."""

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from cisreg.final_residual.outputs import CV, VAL
from cisreg.final_tuning.features import DATASETS, read_json
from cisreg.final_tuning.report import GRAY, ORANGE, PURPLE, TEAL, plt, save, table

LABELS = {"mouse": "Mouse skin", "human": "Human marrow", "panel": "Mouse 250-gene panel"}
DIRECT = {"mouse": "reference/gated-global", "human": "reference/direct-global"}
ARMS = [
    "baseline",
    "perm-503_vs_baseline",
    "perm-521_vs_baseline",
    "random-401_vs_baseline",
    "random-419_vs_baseline",
    "rna_vs_baseline",
]


def figures(out, performance, fold, bases):
    target = out / "figures"
    target.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.5), layout="constrained", sharey=True)
    for ax, dataset in zip(axes, DATASETS, strict=True):
        base = bases[dataset]
        names = [
            f"{base}/baseline",
            f"{base}/linear/revised/observed",
            f"{base}/linear/global/observed",
        ]
        labels = [
            "RNA + depth",
            "+ revised local correction",
            "+ global correction",
            "Archived direct ATAC fusion",
        ]
        if dataset in DIRECT:
            names.append(DIRECT[dataset])
        frame = performance[(performance.dataset == dataset) & (performance.section == CV)]
        frame = frame.set_index("model").loc[names]
        for i, (_, value) in enumerate(frame.iterrows()):
            ax.errorbar(
                value.mean_r2,
                i,
                xerr=value.sd_r2 / np.sqrt(value.n_folds),
                fmt="o",
                color=ORANGE if i == 3 else TEAL,
                capsize=2,
            )
        ax.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="Mean gene-wise R²",
            title=LABELS[dataset],
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.supxlabel("Bars show one standard error across held folds or donors.", fontsize=8)
    save(fig, target, "01_absolute_performance")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained", sharey=True)
    for ax, dataset in zip(axes, DATASETS, strict=True):
        data = fold[
            (fold.dataset == dataset)
            & (fold.section == CV)
            & (fold.baseline == bases[dataset])
            & (fold.family == "linear")
            & (fold.representation == "revised")
        ]
        for i, control in enumerate(ARMS):
            values = data.loc[data.contrast.eq(control), "delta_r2"].to_numpy()
            ax.scatter(
                values, np.repeat(i, len(values)), s=22, alpha=0.65, color=TEAL if i == 0 else GRAY
            )
            ax.scatter(values.mean(), i, color=ORANGE, marker="D", s=25)
        ax.set(
            yticks=np.arange(len(ARMS)),
            yticklabels=[
                "Observed ATAC",
                "Permutation 503",
                "Permutation 521",
                "Random peaks 401",
                "Random peaks 419",
                "Matched RNA correction",
            ],
            title=LABELS[dataset],
            xlabel="ΔR² vs. RNA + depth",
        )
        ax.axvline(0.0, color="black", lw=0.65)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].invert_yaxis()
    fig.supxlabel("Circles show folds or donors. Diamonds show their mean.", fontsize=8)
    save(fig, target, "02_matched_controls")

    values = pd.read_csv(out / "expanded_gene_effects.csv")
    data = values[values.contrast.eq("baseline")]
    fig, axes = plt.subplots(
        1, 2, figsize=(8.4, 3.2), layout="constrained", sharey=True, sharex=True
    )
    for ax, section in zip(axes, (CV, VAL), strict=True):
        for name, color in [("revised", TEAL), ("global", PURPLE), ("aggregate", ORANGE)]:
            x = np.sort(
                data.loc[(data.section == section) & (data.representation == name), "delta_r2"]
            )
            ax.step(
                x,
                np.arange(1, len(x) + 1) / max(1, len(x)),
                color=color,
                label=name.capitalize(),
                where="post",
            )
        ax.axvline(0.0, color="black", lw=0.7)
        ax.set(
            xlabel="Gene-wise ΔR² vs. RNA + depth",
            title="Training CV" if section == CV else "Exploratory historical validation",
        )
    axes[0].set_ylabel("Cumulative fraction of genes")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, target, "03_expanded_gene_effects")


def render(root, out, performance, stability, panel, fold, cfg):
    bases = {d: cfg["baselines"][d]["primary"] for d in DATASETS}
    figures(out, performance, fold, bases)
    current = performance.set_index(["dataset", "section", "model"])
    effects = stability.set_index(
        ["dataset", "section", "baseline", "family", "representation", "contrast"]
    )

    def lookup(dataset, phase, family, design, contrast="baseline", base=None):
        xy = (dataset, phase, base or bases[dataset], family, design, contrast)
        return effects.loc[xy] if xy in effects.index else None

    def among(dataset, section, model, column="mean_r2"):
        return current[column].get((dataset, section, model), np.nan)

    def fmt_delta(row):
        return "—" if row is None else f"{row['mean']:+.5f}"

    def fmt_score(value):
        return f"{value:.5f}" if np.isfinite(value) else "—"

    rows = []
    for dataset in DATASETS:
        for base in ("ridge", "mlp"):
            if base not in cfg["baselines"][dataset]:
                continue
            baseline = f"{base}/baseline"
            rows.append(
                [
                    LABELS[dataset],
                    base,
                    "RNA + depth",
                    *(fmt_score(among(dataset, phase, baseline)) for phase in (CV, VAL)),
                    "—",
                    "—",
                ]
            )
            configurations = [("linear", d) for d in cfg["linear_representations"]]
            if base == bases[dataset] and dataset != "panel":
                configurations += [("nonlinear", "revised")]
            for family, design in configurations:
                name = f"{base}/{family}/{design}/observed"
                a = lookup(dataset, CV, family, design, base=base)
                b = lookup(dataset, VAL, family, design, base=base)
                rows.append(
                    [
                        LABELS[dataset],
                        base,
                        f"{family} {design}",
                        *(fmt_score(among(dataset, phase, name)) for phase in (CV, VAL)),
                        fmt_delta(a),
                        fmt_delta(b),
                    ]
                )
        if dataset in DIRECT:
            rows.append(
                [
                    LABELS[dataset],
                    "—",
                    "Archived direct ATAC fusion",
                    *(fmt_score(among(dataset, phase, DIRECT[dataset])) for phase in (CV, VAL)),
                    "—",
                    "—",
                ]
            )
    mouse = lookup("mouse", CV, "linear", "revised")
    human = lookup("human", CV, "linear", "revised")
    mouse_val = lookup("mouse", VAL, "linear", "revised")
    human_val = lookup("human", VAL, "linear", "revised")
    matched = []
    for dataset in DATASETS:
        for phase in (CV, VAL):
            if lookup(dataset, phase, "linear", "revised") is None:
                continue
            for family, model in [
                ("linear", "revised"),
                ("linear", "global"),
                *(([("nonlinear", "revised")]) if dataset != "panel" else []),
            ]:
                row = lookup(dataset, phase, family, model)
                if row is None:
                    continue
                matched.append(
                    [
                        LABELS[dataset],
                        phase,
                        f"{family} {model}",
                        *(
                            fmt_delta(lookup(dataset, phase, family, model, control))
                            for control in [
                                "baseline",
                                "perm-503",
                                "perm-521",
                                "random-401",
                                "random-419",
                                "rna",
                                "direct_fusion",
                            ]
                        ),
                        f"{int(row.positive_folds)}/{int(row.n_folds)}",
                    ]
                )
    practical = cfg["practical_delta_r2"]
    eligible = []
    for index, row in effects.iterrows():
        d, phase, base, fam, design, control = index
        if phase == CV and control == "baseline" and row["mean"] >= practical:
            comps = [
                lookup(d, phase, fam, design, comparator, base=base)
                for comparator in ["perm-503", "perm-521", "random-401", "random-419", "rna"]
            ]
            if all(item["mean"] > 0 for item in comps):
                eligible.append(f"{d} {base} {fam} {design}")
    if eligible:
        inference = "The practical and control criteria were met by " + ", ".join(eligible) + "."
    else:
        inference = (
            "No evaluated residual procedure reached +0.005 mean training-CV R² and exceeded "
            "both permutations, both random-peak controls and the matched RNA correction. "
            "The result leaves the Phase 14 interpretation unchanged."
        )
    expanded = panel[(panel.representation == "revised") & panel.contrast.eq("baseline")]
    expanded_cv = expanded[expanded.section.eq(CV)].iloc[0]
    brief = [
        "# Cross-fitted RNA residuals and local chromatin accessibility\n",
        inference + "\n",
        f"The prespecified revised local linear correction changed training-CV R² by "
        f"**{fmt_delta(mouse)}** in mouse and **{fmt_delta(human)}** in human donor-held-out CV. "
        f"On historical exploratory validation the respective changes were {fmt_delta(mouse_val)} "
        f"and {fmt_delta(human_val)}. The frozen mouse gated-global model retained a higher "
        "matched-CV absolute score.\n",
        "## Absolute prediction\n",
        table(
            [
                "Cohort",
                "Stage-one model",
                "Correction",
                "Training CV R²",
                "Exploratory R²",
                "CV ΔR²",
                "Exploratory ΔR²",
            ],
            rows,
        ),
        "## Observed accessibility versus matched controls\n",
        table(
            [
                "Cohort",
                "Scope",
                "Correction",
                "vs baseline",
                "vs perm 503",
                "vs perm 521",
                "vs random 401",
                "vs random 419",
                "vs RNA control",
                "vs direct fusion",
                "Positive folds",
            ],
            matched,
        ),
        "The comparisons use identical measured targets and cells. Human folds hold out entire "
        "donors and receive equal weight. The earlier mouse gated comparison uses exactly the "
        "same outer-fold IDs and targets. Its architecture came from a training-fold shortlist "
        "and its CV estimate is selection-conditioned. The residual procedure uses nested "
        "correction selection conditional on the previously frozen stage-one settings.\n",
        "## Expanded panel and correction magnitudes\n",
        table(
            [
                "Scope",
                "Representation",
                "Genes",
                "Mean ΔR²",
                "Median ΔR²",
                "Positive genes",
                "Genes ≥ +0.01",
            ],
            (
                [
                    r.section,
                    r.representation,
                    r.n_genes,
                    f"{r.mean:+.5f}",
                    f"{r.median:+.5f}",
                    f"{r.fraction_positive:.1%}",
                    f"{r.fraction_ge_001:.1%}",
                ]
                for r in panel[panel.contrast.eq("baseline")].itertuples(index=False)
            ),
        ),
    ]
    gene_effects = pd.read_parquet(out / "matched_effects.parquet")
    use = gene_effects[
        gene_effects.section.eq(CV)
        & gene_effects.baseline.eq("mlp")
        & gene_effects.family.eq("linear")
        & gene_effects.representation.eq("revised")
    ]
    reported = []
    for (dataset, comparison), group in use[
        use.contrast.isin(["baseline", "direct_fusion_vs_baseline"])
    ].groupby(["dataset", "contrast"], sort=False):
        gene = group.groupby("gene").delta_r2.mean()
        per_fold = group.groupby("fold").delta_r2.mean()
        reported.append(
            [
                LABELS[dataset],
                "Revised local residual"
                if comparison == "baseline"
                else "Archived direct ATAC fusion",
                int((gene > 1e-8).sum()),
                int((gene < -1e-8).sum()),
                f"{gene.min():+.5f}",
                f"{per_fold.std():.5f}",
            ]
        )
    brief.extend(
        [
            "## Consistency across genes, folds and populations\n",
            table(
                [
                    "Cohort",
                    "Procedure vs RNA + depth",
                    "Genes improved",
                    "Genes declined",
                    "Largest mean gene loss",
                    "Fold SD of ΔR²",
                ],
                reported,
            ),
        ]
    )
    hum = use[use.dataset.eq("human") & use.contrast.eq("baseline")].groupby("gene").delta_r2.mean()
    top = hum.idxmax()
    remainder = hum.drop(top).mean()
    population = pd.read_parquet(out / "mouse_population_sensitivity.parquet")
    pops = (
        population[population.section.eq(CV)].groupby(["population", "model"]).r2.mean().unstack()
    )
    shifts = pops["mlp/linear/revised/observed"] - pops["mlp/baseline"]
    brief.append(
        f"The human mean gain was concentrated in {top} ({hum[top]:+.5f} R²). The other nine "
        f"genes averaged {remainder:+.5f}. Mouse revised-local gains were "
        f"{shifts['TAC-1']:+.5f} within TAC-1 and "
        f"{shifts['Hair Shaft-cuticle.cortex']:+.5f} within hair-shaft cells. "
        "These are population-specific R² summaries.\n"
    )
    diagnostics = []
    fitted = read_json(out / "frozen_candidates.json")["selections"]
    for d in DATASETS:
        all_coef = pd.read_parquet(out / d / "correction_diagnostics.parquet")
        name = f"{bases[d]}/linear/revised/observed"
        selected = fitted[d]["final_corrections"][name]["candidate"]
        rows = all_coef[all_coef.model.eq(name)]
        final = rows[rows.fold.eq("final")]
        outer = rows[~rows.fold.eq("final")]
        fraction = (final.rms_correction <= cfg["negligible_correction_sd"]).mean()
        fold_alpha = ", ".join(map(str, outer.groupby("fold").alpha.first().to_list()))
        diagnostics.append(
            [
                LABELS[d],
                selected[0],
                selected[1],
                selected[2],
                selected[-1],
                fold_alpha,
                f"{fraction:.1%}",
                f"{final.rms_correction.median():.5g}",
            ]
        )
    brief.append(
        table(
            [
                "Cohort",
                "Final solver",
                "Penalty",
                "L1 fraction",
                "Final α",
                "Outer-fold α",
                "Negligible final corrections",
                "Median final RMS",
            ],
            diagnostics,
        )
    )
    brief.extend(
        [
            "A negligible correction has RMS at most 0.0001 measured-expression units. The "
            "expanded-panel effect and association tables cover every frozen target and relate "
            "effects to expression, detection, variance and state contrast estimated on training "
            "cells. TAC-1 and hair-shaft scores are in the mouse population table.\n",
            "## Training and reproducibility\n",
            "The mouse experiment used five archived stratified folds. The human experiment used "
            "six outer donor folds. Inner selection evaluated each fixed correction "
            "representation, "
            "solver and α against held training folds. RNA residual targets inside each inner fit "
            "were generated by removing the outer evaluation fold, the inner scoring fold and the "
            "fold providing those target rows. The final model uses out-of-fold residuals across "
            "all training folds and refits the frozen RNA baseline on all training rows. "
            "Cross-fit residuals include out-of-sample baseline error and can be wider than the "
            "in-sample residuals of the refitted baseline. The residual distribution tables "
            "quantify this gap by gene and fold.\n",
            "The correction grid used five ridge penalties and four Elastic Net settings with "
            "α of 0, 0.25, 0.5 or 1. The one-standard-error rule favors smaller corrections and "
            "can select the exact RNA baseline. The nonlinear model used an eight-unit encoder "
            "per target with a zero-initialized head. Seeds 17, 42 and 73 contributed equally. "
            "Epoch counts came from inner-fold stopping. The same grids and neural capacity "
            "were used for observed and control arms. Donor, RNA state, depth stratum and fold "
            "side are preserved by the permutations. Revised distal-only features retain the "
            "fold-local revised peak count, with count-matched random distal controls. "
            "This study uses validated peak counts and predicts residual current expression. "
            "SCARlink uses tiled accessibility with a Poisson model for expression prediction. "
            "[SCARlink methods](https://doi.org/10.1038/s41588-024-01689-8)\n",
            "## Independent replication\n",
            "GSE235646 passed the paired-assay and donor checks. The published cohort and "
            "released metadata did not establish the required proerythroblast, erythroblast "
            "and normoblast coverage by donor or stage-specific detection of the target panel. "
            "A directly comparable peak basis also remains unverified. No candidate was scored "
            "as an independent replication. [Feasibility assessment](replication_feasibility.md)\n",
            "[Frozen protocol](protocol.json) · [Frozen candidates](frozen_candidates.json) · "
            "[Per-fold and donor results](per_fold_donor_metrics.csv) · "
            "[Population sensitivity](mouse_population_sensitivity.parquet) · "
            "[Matched controls](paired_contrast_stability.csv) · "
            "[Audit](reproducibility_audit.json) · "
            "[Deterministic refit replay](training_only_replay.json) · "
            "[Figures](figures/02_matched_controls.pdf)\n",
        ]
    )
    (out / "report.md").write_text("\n".join(brief))
    (out / "paper_summary.md").write_text(
        "# Final paper summary\n\n"
        "We estimated RNA-plus-depth expression predictions with fixed optimized models and "
        "trained a gene-local ATAC correction on cross-fitted prediction errors. "
        f"The revised local linear correction changed mean gene-wise R² by {fmt_delta(mouse)} "
        f"in five mouse training folds and donor-macro R² by {fmt_delta(human)} across six "
        f"held human training donors. Its 250-gene mouse mean was {expanded_cv['mean']:+.5f} "
        f"(median {expanded_cv['median']:+.5f}). "
        + inference
        + " Historical validation was exploratory and independent replication "
        "was not available for the prespecified adult marrow task. These data support "
        "at most modest, context-dependent additional predictive information from ATAC. "
        "The previously sealed Phase 14 findings remain the confirmatory results.\n"
    )
