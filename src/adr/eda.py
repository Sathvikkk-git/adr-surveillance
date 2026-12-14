"""Exploratory data analysis (Phase 4, Unit 4): descriptive statistics and figures.

Plot functions take a DataFrame and an output path, draw one figure, save it (PNG, 150 dpi)
and close it. Every figure carries a title, axis labels with units and the number of
reviews it is based on. Nothing here decides *which* rows to use: the calling script passes
the right subset (e.g. one row per review text, D23), so these functions stay reusable.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; figures are only written to files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import stats  # noqa: E402

from adr import config  # noqa: E402

# Colours: one hue for single-series charts, ink for all text, a faint grid (validated reference palette).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
INK_2 = "#52514e"
SURFACE = "#fcfcfb"
GRID = "#e7e6e2"
NEUTRAL = "#f0efec"
DPI = 150

_thousands = FuncFormatter(lambda x, _: f"{x:,.0f}")


# ----------------------------------------------------------------------- statistics
def describe_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Count, mean, std, quartiles, min/max, skewness and excess kurtosis per column.

    Skewness and kurtosis use ``scipy.stats`` defaults (population formulas). Kurtosis is the
    Fisher definition, so a normal distribution scores 0 ("excess kurtosis"). Missing values are
    ignored. Skewness > 0 means a long right tail (a few very large values).
    """
    rows = {}
    for c in cols:
        x = df[c].dropna().astype(float)
        q = x.quantile([0.25, 0.5, 0.75])
        rows[c] = {
            "count": int(x.size), "mean": x.mean(), "std": x.std(), "min": x.min(),
            "q25": q[0.25], "median": q[0.5], "q75": q[0.75], "max": x.max(),
            "skewness": float(stats.skew(x)),
            "excess_kurtosis_fisher": float(stats.kurtosis(x, fisher=True)),
        }
    return pd.DataFrame(rows).T


CATCH_ALL_CONDITIONS = ("Unknown", "Not Listed / Other")     # labels that are not a condition (D38)


def top_conditions(df: pd.DataFrame, k: int) -> list[str]:
    """The ``k`` most-reviewed conditions, excluding the catch-all labels (``Unknown``, ``Not Listed / Other``)."""
    known = df.loc[~df["condition"].isin(CATCH_ALL_CONDITIONS), "condition"]
    return known.value_counts().head(k).index.tolist()


def reviews_per_year(df: pd.DataFrame) -> pd.Series:
    """Number of reviews per calendar year of ``date``."""
    return df["date"].dt.year.value_counts().sort_index()


# --------------------------------------------------------------------------- helpers
def _new(figsize=(8, 4.8)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    return fig, ax


def _finish(fig, ax, path: Path, title: str, subtitle: str, xlabel: str, ylabel: str,
            grid_axis: str = "y") -> None:
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    if grid_axis == "none":
        ax.grid(False)
    else:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    # Wrap the subtitle to the figure width and reserve exactly the space the header needs.
    w_in, h_in = fig.get_size_inches()
    lines = textwrap.wrap(subtitle, width=max(40, int((w_in - 0.3) * 13))) or [""]
    top_in = 0.1 + 0.30 + 0.17 * len(lines) + 0.12
    fig.text(0.01, 1 - 0.1 / h_in, title, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.4 / h_in, "\n".join(lines), ha="left", va="top", fontsize=9, color=INK_2,
             linespacing=1.3)
    fig.tight_layout(rect=(0, 0, 1, 1 - top_in / h_in))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------------------ plots
def plot_rating_distribution(df: pd.DataFrame, path: Path, basis: str) -> None:
    """Bar chart: number of reviews at each rating 1-10."""
    counts = df["rating"].value_counts().reindex(range(1, 11), fill_value=0)
    fig, ax = _new()
    ax.bar(counts.index, counts.values, color=BLUE, width=0.7)
    ax.set_xticks(range(1, 11))
    ax.yaxis.set_major_formatter(_thousands)
    _finish(fig, ax, path, "Reviews by rating",
            f"{len(df):,} reviews ({basis}). Rating is the reviewer's own score, 1 (worst) to 10 (best).",
            "Rating (1-10)", "Number of reviews")


def plot_useful_count(df: pd.DataFrame, path: Path, basis: str) -> None:
    """Histogram of usefulCount on a log x-axis (it is very right-skewed). Zeros are counted in the subtitle."""
    x = df["usefulCount"].astype(float)
    zeros = int((x == 0).sum())
    pos = x[x > 0]
    # Integer-aligned edges (x - 0.5) so no bin is empty just because the data are whole numbers;
    # bins widen with the value, which is what a log axis needs.
    edges = np.unique(np.floor(np.logspace(0, np.log10(pos.max()) + 0.001, 45)).astype(int))
    bins = np.append(edges, edges[-1] + 1) - 0.5
    fig, ax = _new()
    counts, _ = np.histogram(pos, bins=bins)
    widths = np.diff(bins)
    # Reviews per single vote value: dividing by the bin width keeps wide bins (several whole values)
    # comparable with narrow ones, so the shape is not an artefact of the binning.
    ax.bar(bins[:-1], counts / widths, width=widths, align="edge", color=BLUE, edgecolor=SURFACE, linewidth=0.6)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(_thousands)
    _finish(fig, ax, path, "How many readers found a review useful",
            f"{len(df):,} reviews ({basis}). {zeros:,} reviews with 0 votes are not drawn (log axis); "
            f"the {len(pos):,} with 1 or more are. Each bar is the average number of reviews per single vote value.",
            "usefulCount (votes, log scale)", "Reviews per vote value")


def plot_review_length(df: pd.DataFrame, path: Path, basis: str) -> None:
    """Histogram of cleaned review length in words, clipped at the 99th percentile (stated on the chart)."""
    w = df["n_words_clean"].astype(float)
    p99 = float(w.quantile(0.99))
    shown = w[w <= p99]
    fig, ax = _new()
    ax.hist(shown, bins=np.arange(0.5, p99 + 3.5, 3), color=BLUE, edgecolor=SURFACE, linewidth=0.5)  # 3 whole words per bar
    ax.yaxis.set_major_formatter(_thousands)
    _finish(fig, ax, path, "Review length",
            f"{len(df):,} reviews ({basis}). Clipped at the 99th percentile ({p99:.0f} words): "
            f"{int((w > p99).sum()):,} longer reviews are not drawn.",
            "Words in cleaned review (review_clean)", "Number of reviews")


def plot_top_categories(df: pd.DataFrame, col: str, n: int, path: Path, title: str, subtitle: str,
                        xlabel: str, exclude: tuple[str, ...] = ()) -> None:
    """Horizontal bars of the ``n`` most frequent values of ``col``, labelled with their counts."""
    vc = df.loc[~df[col].isin(exclude), col].value_counts().head(n)
    fig, ax = _new((8, 0.42 * n + 1.9))
    ax.barh(vc.index, vc.values, color=BLUE, height=0.65)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(_thousands)
    for i, v in enumerate(vc.values):
        ax.text(v, i, f" {v:,}", va="center", ha="left", fontsize=8.5, color=INK_2)
    ax.set_xlim(0, vc.max() * 1.14)
    _finish(fig, ax, path, title, subtitle, xlabel, "", grid_axis="x")


def plot_reviews_per_year(df: pd.DataFrame, path: Path, basis: str) -> None:
    """Bar chart of reviews per calendar year."""
    c = reviews_per_year(df)
    fig, ax = _new()
    ax.bar(c.index.astype(int), c.values, color=BLUE, width=0.7)
    ax.set_xticks(c.index.astype(int))
    ax.yaxis.set_major_formatter(_thousands)
    first, last = df["date"].min().date(), df["date"].max().date()
    _finish(fig, ax, path, "Reviews per year",
            f"{len(df):,} reviews ({basis}), dated {first} to {last}; the first and last years are partial.",
            "Year of review", "Number of reviews")


def plot_rating_by_condition_box(df: pd.DataFrame, top_k: int, path: Path, basis: str) -> None:
    """Box plot of rating for the ``top_k`` most-reviewed conditions (catch-all labels excluded)."""
    conds = top_conditions(df, top_k)
    sub = df[df["condition"].isin(conds)]
    data = [sub.loc[sub["condition"] == c, "rating"].to_numpy() for c in conds]
    labels = [f"{c} (n={len(d):,})" for c, d in zip(conds, data)]
    fig, ax = _new((8.4, 0.5 * top_k + 1.9))
    bp = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False,
                    widths=0.55, medianprops={"color": INK, "linewidth": 1.8},
                    whiskerprops={"color": INK_2}, capprops={"color": INK_2},
                    boxprops={"edgecolor": INK_2})
    for box in bp["boxes"]:
        box.set_facecolor(BLUE)
        box.set_alpha(0.75)
    ax.set_yticks(range(1, len(labels) + 1), labels)   # set by hand: works on every matplotlib >= 3.7
    ax.invert_yaxis()
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks(range(1, 11))
    _finish(fig, ax, path, f"Rating by condition (top {top_k} conditions)",
            f"{len(sub):,} reviews ({basis}); 'Unknown' and 'Not Listed / Other' excluded. Box = middle 50% of ratings, line = median, "
            "whiskers = 1.5 x the box height, capped at 1 and 10.",
            "Rating (1-10)", "", grid_axis="x")


def plot_correlation_heatmap(df: pd.DataFrame, cols: list[str], path: Path, basis: str) -> pd.DataFrame:
    """Spearman correlation heat map (rank-based, so it suits skewed counts). Returns the matrix."""
    corr = df[cols].corr(method="spearman")
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, NEUTRAL, ORANGE])
    fig, ax = _new((1.3 * len(cols) + 3.2, 1.0 * len(cols) + 2.3))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=10, color=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman correlation (-1 to 1)", color=INK_2, fontsize=9)
    cbar.ax.tick_params(colors=INK_2, labelsize=8)
    _finish(fig, ax, path, "Spearman correlations between numeric columns",
            f"{len(df):,} reviews ({basis}). Blue = negative, orange = positive, grey = none.",
            "", "", grid_axis="none")
    return corr


def plot_polarity_by_rating(df: pd.DataFrame, path: Path, basis: str) -> None:
    """Box plot of TextBlob polarity for each rating 1-10 (Phase 6 sanity check of the sentiment score)."""
    d = df.dropna(subset=["polarity"])
    data = [d.loc[d["rating"] == r, "polarity"].to_numpy() for r in range(1, 11)]
    fig, ax = _new()
    bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6,
                    medianprops={"color": INK, "linewidth": 1.8}, whiskerprops={"color": INK_2},
                    capprops={"color": INK_2}, boxprops={"edgecolor": INK_2})
    for box in bp["boxes"]:
        box.set_facecolor(BLUE)
        box.set_alpha(0.75)
    ax.set_xticks(range(1, 11), [str(r) for r in range(1, 11)])
    ax.axhline(0, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)))
    _finish(fig, ax, path, "TextBlob polarity by rating",
            f"{len(d):,} reviews ({basis}). Polarity runs from -1 (negative) to +1 (positive). "
            "Box = middle 50%, line = median; the dashed line is 0.",
            "Rating (1-10)", "TextBlob polarity (-1 to 1)")


def plot_confusion(cm, path: Path, title: str, subtitle: str, row_label: str, col_label: str,
                   class_names=("no", "yes")) -> None:
    """2x2 count table as a plain blue-scale grid (counts printed in each cell)."""
    cm = np.asarray(cm)
    fig, ax = _new(figsize=(5.2, 4.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() * 0.55 else INK)
    ax.set_xticks([0, 1], list(class_names))
    ax.set_yticks([0, 1], list(class_names))
    _finish(fig, ax, path, title, subtitle, col_label, row_label, grid_axis="none")


def plot_residual_heatmap(resid: pd.DataFrame, path: Path, title: str, subtitle: str) -> None:
    """Heat map of chi-square standardized residuals (rows = conditions). Diverging blue-grey-orange, centred on 0."""
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, NEUTRAL, ORANGE])
    lim = max(3.0, float(np.abs(resid.to_numpy()).max()))
    fig, ax = _new((1.5 * resid.shape[1] + 4.5, 0.6 * resid.shape[0] + 2.6))
    im = ax.imshow(resid.to_numpy(), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(resid.shape[1]), [str(c) for c in resid.columns])
    ax.set_yticks(range(resid.shape[0]), [str(i) for i in resid.index])
    for i in range(resid.shape[0]):
        for j in range(resid.shape[1]):
            ax.text(j, i, f"{resid.iat[i, j]:.1f}", ha="center", va="center", fontsize=9.5, color=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Standardized residual", color=INK_2, fontsize=9)
    cbar.ax.tick_params(colors=INK_2, labelsize=8)
    _finish(fig, ax, path, title, subtitle, "", "", grid_axis="none")


def plot_signal_forest(top: pd.DataFrame, path: Path, title: str, subtitle: str) -> None:
    """Dot plot of ROR with its 95% interval (log axis), one row per drug-ADR pair (rows as given, bottom to top)."""
    fig, ax = _new((9.5, 0.42 * len(top) + 2.6))
    y = np.arange(len(top))
    ax.hlines(y, top["ROR_ci_low"], top["ROR_ci_high"], color=INK_2, linewidth=1.4)
    ax.scatter(top["ROR"], y, color=BLUE, s=40, zorder=3)
    ax.axvline(1, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_xscale("log")
    ax.set_yticks(y, [f"{d} - {a}  (n={int(n)})" for d, a, n in zip(top["drugName"], top["canonical_adr"], top["a"])], fontsize=8.5)
    _finish(fig, ax, path, title, subtitle, "Reporting odds ratio (log scale; 1 = same as other drugs)", "", grid_axis="x")


def plot_quadrants(q: pd.DataFrame, path: Path, cutoff: int, note: str) -> None:
    """Share of satisfied reviews (rating >= cutoff) among flagged vs not-flagged reviews, per group, with Wilson 95% CI."""
    q = q.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(q))
    fig, ax = _new((9, 0.62 * len(q) + 2.8))
    for off, col, lo, hi, color, label in ((-0.17, "share_satisfied_among_flagged_pct", "ci_low_flagged", "ci_high_flagged", ORANGE, "with potential-ADR flag"),
                                            (0.17, "share_satisfied_among_unflagged_pct", "ci_low_unflagged", "ci_high_unflagged", BLUE, "without flag")):
        ax.errorbar(q[col], y + off, xerr=[q[col] - q[lo], q[hi] - q[col]], fmt="o", color=color, ecolor=color, elinewidth=1.4,
                    capsize=2.5, markersize=5.5, label=label)
    ax.set_yticks(y, [str(g) for g in q["group"]])
    ax.set_xlim(0, 100)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _finish(fig, ax, path, "Many reviews that mention a possible side effect are still satisfied ones",
            f"Share of reviews rated {cutoff} or higher, with and without a potential-ADR flag, with 95% intervals. {note}",
            f"Share of reviews rated {cutoff}-10 (%)", "", grid_axis="x")


def plot_trend(tr: pd.DataFrame, path: Path, subtitle: str) -> None:
    """Share flagged per year: overall (blue, with band) and per condition (grey lines, labelled at the end)."""
    fig, ax = _new((9.5, 5.2))
    for g, part in tr[tr["group"] != "All conditions"].groupby("group"):
        part = part.sort_values("year")
        ax.plot(part["year"], part["share_pct"], color=INK_2, linewidth=1.1, alpha=0.8)
        ax.text(part["year"].iloc[-1] + 0.08, part["share_pct"].iloc[-1], g, fontsize=8.5, color=INK_2, va="center")
    a = tr[tr["group"] == "All conditions"].sort_values("year")
    ax.fill_between(a["year"], a["ci_low"], a["ci_high"], color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(a["year"], a["share_pct"], color=BLUE, linewidth=2.4)
    ax.text(a["year"].iloc[-1] + 0.08, a["share_pct"].iloc[-1], "All conditions", fontsize=9.5, color=BLUE, fontweight="bold", va="center")
    ax.set_xlim(tr["year"].min() - 0.2, tr["year"].max() + 2.2)
    ax.set_xticks(sorted(tr["year"].unique()))
    _finish(fig, ax, path, "Potential-ADR flags over time", subtitle, "Year of review", "Share of review texts flagged (%)", grid_axis="y")


def plot_top_coefficients(top: pd.DataFrame, path: Path, n_train: int) -> None:
    """Horizontal bars of the strongest logistic-regression terms: orange towards 'potential ADR', blue away."""
    pos = top[top["direction"].str.startswith("towards")].head(15).iloc[::-1]
    neg = top[top["direction"].str.startswith("away")].head(15)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
    fig.patch.set_facecolor(SURFACE)
    for ax, part, color, label in ((axes[0], neg, BLUE, "Away from potential ADR"), (axes[1], pos, ORANGE, "Towards potential ADR")):
        ax.set_facecolor(SURFACE)
        ax.barh(part["term"], part["coefficient"], color=color)
        ax.set_title(label, loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.tick_params(colors=INK_2, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    top_in, h_in = 0.95, fig.get_size_inches()[1]
    fig.text(0.01, 1 - 0.1 / h_in, "Words the classifier relies on", ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.4 / h_in, textwrap.fill(
        f"Logistic-regression coefficients, trained on {n_train:,} distinct training texts to copy the word-list flag. "
        "Longer bars = stronger push. It mostly learns the word list itself, which is why the human-labelled set is the real test.", 120),
        ha="left", va="top", fontsize=9, color=INK_2, linespacing=1.3)
    fig.tight_layout(rect=(0, 0, 1, 1 - top_in / h_in))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


def plot_pr_curves(curves: dict, path: Path, subtitle: str) -> None:
    """Precision-recall curves; ``curves`` maps a label to (precision, recall). First = blue, second = orange."""
    fig, ax = _new((7.2, 5.2))
    for (label, (p, r)), color in zip(curves.items(), (BLUE, ORANGE, INK_2)):
        ax.plot(r, p, color=color, linewidth=2, label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _finish(fig, ax, path, "Precision-recall curves", subtitle, "Recall", "Precision", grid_axis="both")
