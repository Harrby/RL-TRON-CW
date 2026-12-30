from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import PchipInterpolator
from matplotlib.ticker import MultipleLocator, FuncFormatter


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "report_figures" / "duelling"
OUTPUT.mkdir(parents=True, exist_ok=True)

SAVE_FORMATS = ("pdf", "png")
DPI = 300

CURVE_STYLE = "smooth"
POINTS_PER_INTERVAL = 18

SHOW_RAW_MARKERS = True
SHOW_FINAL_MARKERS = True

REFERENCE_COLOUR = "#202020"

COLOURS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "semibold",
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
})

STEPS = np.array([
    0, 1000, 5000, 10000, 20000, 30000,
    40000, 50000, 60000, 70000, 80000,
    90000, 100000, 110000
])


# ============================================================
# EXPERIMENT DIRECTORIES
# ============================================================

RUNS = {
    "DUEL-R1": "DUEL-ML-67-v2",
    "DUEL-R2": "DUEL-r02",
    "DUEL-R3": "DUEL-r03",

    "DUEL-S1": "DUEL-S1-ML-67",
    "DUEL-S2": "DUEL-S2-ML-67",
    "DUEL-S4": "DUEL-S4-ML-67",
    "DUEL-S2B": "DUEL-S2B-ML-67",

    "DUEL-CYC": "DUEL-CYC-ML-67",
    "DUEL-TAC": "DUEL-TAC-ML-67",

    "DUEL-LR50": "DUEL-LR50-ML-67",
    "DUEL-LR25": "DUEL-LR25-ML-67",

    "DUEL-N10": "DUEL-N10-ML-67",
    "DUEL-N5-R1": "DUEL-N5-ML-67",
    "DUEL-N5-R2": "DUEL-N5-ML-123",

    "DUEL-N5-DECAY": "DUEL-N5-DECAY-ML-67",
    "DUEL-N5-COMBO": "DUEL-N5-COMBO-ML-67",

    "REF-N5": "REF-N5-ML-67",
    "REF-N5-DECAY": "REF-N5-DECAY-ML-67",
}


# ============================================================
# REFERENCE DATA
#
# Taken from the supplied group spreadsheet.
# Only shared evaluation milestones are included.
#
# Values are total wins, discounted returns and episode lengths.
# ============================================================

REFERENCE_DATA = {

    "REF-R1": {
        "episodes": 30,

        "wins": [
            0, 0, 0, 0, 0, 0, 3,
            1, 3, 3, 4, 4, 7, 36
        ],

        "returns": [
            -238.779, -238.779, -230.038, -189.716,
            -189.716, -137.034, -65.7071, -111.034,
            -102.172, -62.1468, -72.4905, -75.3274,
            -88.4063, -205.507
        ],

        "lengths": [
            1800, 1800, 2100, 3720, 3720, 6841,
            22956, 10557, 16614, 32431, 20594,
            26675, 25181, 149843
        ],
    },

    "REF-R2": {
        "episodes": 50,

        "wins": [
            0, 0, 0, 0, 0, 6, 0,
            7, 2, 0, 0, 10, 1, 38
        ],

        "returns": [
            -397.9643347, -397.9643347, -320.5713632,
            -328.4481062, -341.3980036, -130.1776588,
            -292.6514609, -105.2211365, -142.043141,
            -205.007532, -259.2389752, -151.5886199,
            -257.2527659, -175.9867323
        ],

        "lengths": [
            3000, 3000, 6000, 5650, 5100, 32577,
            7350, 71159, 29013, 13407, 9250,
            35733, 11203, 98519
        ],
    },

    "REF-R3": {
        "episodes": 50,

        "wins": [
            0, 0, 0, 13, 0, 0, 6,
            0, 0, 0, 5, 0, 3, 13
        ],

        "returns": [
            -397.9643347, -397.9643347, -192.7780785,
            -175.3509672, -322.7937306, -278.6975168,
            -116.2618762, -218.2813256, -243.0129346,
            -209.7882538, -135.8402634, -227.9786246,
            -132.1473138, -209.47756
        ],

        "lengths": [
            3000, 3000, 14640, 6632, 5900, 8100,
            32784, 12303, 10324, 12971, 37001,
            11430, 32885, 153419
        ],
    },
}


# ============================================================
# METRICS
# ============================================================

METRICS = {
    "win_rate": {
        "title": "Evaluation win rate",
        "ylabel": "Win rate (%)",
        "filename": "win_rate",
    },

    "mean_return": {
        "title": "Discounted return",
        "ylabel": "Mean discounted return",
        "filename": "discounted_return",
    },

    "mean_length": {
        "title": "Episode length",
        "ylabel": "Mean episode length (decisions)",
        "filename": "episode_length",
    },
}


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_run(folder):

    path = ROOT / folder / "evaluation_batches.csv"

    if not path.exists():
        print(f"[MISSING] {folder}")
        return None

    df = pd.read_csv(path)

    if df.empty or "final" not in df["phase"].values:
        print(f"[INCOMPLETE] {folder}")
        return None

    if df["planned_step"].duplicated().any():
        raise ValueError(f"Duplicate checkpoints: {folder}")

    counts = df["wins"] + df["losses"] + df["draws"]

    if not (counts == df["n_episodes"]).all():
        raise ValueError(f"Invalid evaluation counts: {folder}")

    if not (df["opponent_iq"] == 40).all():
        raise ValueError(f"Unexpected opponent IQ: {folder}")

    final = df[df["phase"] == "final"]

    if (
        len(final) != 1
        or final.iloc[0]["n_episodes"] != 100
        or final.iloc[0]["planned_step"] != 110000
    ):
        raise ValueError(f"Unexpected final evaluation: {folder}")

    df["win_rate"] = (
        100 * df["wins"] / df["n_episodes"]
    )

    df["mean_return"] = (
        df["sum_discounted_return"] / df["n_episodes"]
    )

    df["mean_length"] = (
        df["sum_length_decisions"] / df["n_episodes"]
    )

    df = df.set_index("planned_step").sort_index()

    missing = set(STEPS) - set(df.index)

    if missing:
        raise ValueError(
            f"Missing checkpoints in {folder}: {sorted(missing)}"
        )

    print(f"[LOADED] {folder}")

    return df.loc[STEPS, list(METRICS)]


def load_reference(values):

    episodes = np.full(len(STEPS), values["episodes"])

    episodes[-1] = 100

    return pd.DataFrame(
        {
            "win_rate": (
                100 * np.array(values["wins"]) / episodes
            ),

            "mean_return": (
                np.array(values["returns"]) / episodes
            ),

            "mean_length": (
                np.array(values["lengths"]) / episodes
            ),
        },
        index=STEPS
    )


DATA = {}

for name, values in REFERENCE_DATA.items():
    DATA[name] = load_reference(values)

for name, folder in RUNS.items():

    df = load_run(folder)

    if df is not None:
        DATA[name] = df


# ============================================================
# AGGREGATE REPEATED EXPERIMENTS
#
# Each training run receives equal weight.
# ============================================================

REPEATS = {
    "REF": [
        "REF-R1",
        "REF-R2",
        "REF-R3",
    ],

    "DUEL": [
        "DUEL-R1",
        "DUEL-R2",
        "DUEL-R3",
    ],

    "DUEL-N5": [
        "DUEL-N5-R1",
        "DUEL-N5-R2",
    ],
}

RUN_COUNTS = {}

for label, names in REPEATS.items():

    available = [
        DATA[name]
        for name in names
        if name in DATA
    ]

    if not available:
        continue

    RUN_COUNTS[label] = len(available)

    DATA[label] = (
        pd.concat(available)
        .groupby(level=0)
        .mean()
    )

    print(f"[AVERAGED] {label}: {len(available)} runs")


# ============================================================
# EXPERIMENT GROUPS
#
# First entry is always the comparator.
# ============================================================

GROUPS = {

    "01_architecture": {
        "title": "Effect of the duelling architecture",

        "agents": {
            "REF": "REF",
            "DUEL": "DUEL",
        },
    },

    "02_success_replay": {
        "title": "Success-biased experience replay",

        "agents": {
            "DUEL": "DUEL",
            "DUEL-S1": "S1",
            "DUEL-S2": "S2",
            "DUEL-S4": "S4",
            "DUEL-S2B": "S2B",
        },
    },

    "03_exploration": {
        "title": "Exploration strategies",

        "agents": {
            "DUEL": "DUEL",
            "DUEL-CYC": "Cyclical",
            "DUEL-TAC": "Tactical",
        },
    },

    "04_learning_rate": {
        "title": "Learning rate sensitivity",

        "agents": {
            "DUEL": "DUEL",
            "DUEL-LR50": "LR50",
            "DUEL-LR25": "LR25",
        },
    },

    "05_nstep": {
        "title": "Multi-step return horizon",

        "agents": {
            "DUEL": "3-step",
            "DUEL-N5": "5-step",
            "DUEL-N10": "10-step",
        },
    },

    "06_decay": {
        "title": "Learning rate decay",

        "agents": {
            "DUEL-N5-R1": "DUEL-N5",
            "DUEL-N5-DECAY": "DUEL-N5-DECAY",
        },
    },

    "07_combined": {
        "title": "Combined modifications",

        "agents": {
            "DUEL-N5-R1": "N5",
            "DUEL-N5-DECAY": "N5 + decay",
            "DUEL-N5-COMBO": "N5 + decay + replay",
        },
    },

    "08_reference_nstep": {
        "title": "Double DQN with five-step returns",

        "agents": {
            "REF": "REF",
            "REF-N5": "REF-N5",
            "REF-N5-DECAY": "REF-N5-DECAY",
        },
    },

    "09_duelling_repeats": {
        "title": "Duelling DQN training variability",

        "agents": {
            "DUEL-R1": "Run 1",
            "DUEL-R2": "Run 2",
            "DUEL-R3": "Run 3",
        },
    },

    "10_reference_repeats": {
        "title": "Reference training variability",

        "agents": {
            "REF-R1": "Run 1",
            "REF-R2": "Run 2",
            "REF-R3": "Run 3",
        },
    },
}


# ============================================================
# SHAPE-PRESERVING CURVES
#
# Matches Daniel's interpolation approach.
# No rolling averages or statistical smoothing.
# ============================================================

def smooth_curve(x, y):

    if CURVE_STYLE == "straight" or len(x) < 2:
        return x, y

    interpolator = PchipInterpolator(x, y)

    smooth_x = np.concatenate([
        np.linspace(
            x[i],
            x[i + 1],
            POINTS_PER_INTERVAL,
            endpoint=False
        )
        for i in range(len(x) - 1)
    ])

    smooth_x = np.append(smooth_x, x[-1])

    return smooth_x, interpolator(smooth_x)


# ============================================================
# PLOTTING HELPERS
# ============================================================

def save_figure(fig, directory, filename):

    directory.mkdir(parents=True, exist_ok=True)

    for extension in SAVE_FORMATS:

        path = directory / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print(f"[SAVED] {directory.name}/{filename}")


def plot_series(
    ax,
    df,
    metric,
    label,
    colour,
    reference=False,
    compact=False
):

    x = df.index.to_numpy(dtype=float)
    y = df[metric].to_numpy(dtype=float)

    if not np.isfinite(y).all():
        raise ValueError(f"Invalid values in {label}")

    line_x, line_y = smooth_curve(x, y)

    linewidth = 2.5 if reference else 2.0

    if compact:
        linewidth *= 0.85

    ax.plot(
        line_x,
        line_y,
        label=label,
        color=colour,
        linewidth=linewidth,
        linestyle="--" if reference else "-",
        alpha=0.93
    )

    if SHOW_RAW_MARKERS:

        ax.scatter(
            x,
            y,
            s=12 if compact else 16,
            color=colour,
            alpha=0.70,
            zorder=3
        )

    if SHOW_FINAL_MARKERS:

        ax.scatter(
            x[-1],
            y[-1],
            marker="*",
            s=90 if compact else 120,
            color=colour,
            edgecolors="white",
            linewidths=0.7,
            zorder=5
        )


def format_axis(ax, metric, compact=False):

    settings = METRICS[metric]

    ax.set_title(
        settings["title"],
        fontweight="semibold"
    )

    ax.set_ylabel(settings["ylabel"])

    ax.set_xlabel("Cumulative training decisions")

    ax.set_xlim(-2000, 114000)

    ax.xaxis.set_major_locator(
        MultipleLocator(25000 if compact else 10000)
    )

    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x / 1000:g}k")
    )

    if metric == "win_rate":

        upper = max(53, ax.get_ylim()[1])

        ax.set_ylim(-3, upper)

        ax.yaxis.set_major_locator(
            MultipleLocator(10)
        )

    elif metric == "mean_return":

        lower, upper = ax.get_ylim()

        ax.set_ylim(
            min(-10, lower),
            max(0.5, upper)
        )

    elif metric == "mean_length":

        ax.set_ylim(bottom=0)

    ax.grid(True, alpha=0.23)
    ax.set_axisbelow(True)


def draw_group(ax, group, metric, compact=False):

    repeated_runs = group["title"].endswith(
        "training variability"
    )

    for i, (name, label) in enumerate(
        group["agents"].items()
    ):

        if name not in DATA:
            continue

        reference = i == 0 and not repeated_runs

        if reference:
            colour = REFERENCE_COLOUR
        else:
            index = i if repeated_runs else i - 1
            colour = COLOURS[index % len(COLOURS)]

        if name in RUN_COUNTS:

            label = (
                f"{label} (n={RUN_COUNTS[name]})"
            )

        plot_series(
            ax=ax,
            df=DATA[name],
            metric=metric,
            label=label,
            colour=colour,
            reference=reference,
            compact=compact
        )

    format_axis(ax, metric, compact)


# ============================================================
# INDIVIDUAL FIGURES
# ============================================================

def individual_figures(group_name, group):

    directory = OUTPUT / group_name

    for metric, settings in METRICS.items():

        fig, ax = plt.subplots(figsize=(11, 5.8))

        draw_group(ax, group, metric)

        ax.set_title(
            f"{group['title']}: {settings['title'].lower()}",
            fontweight="semibold"
        )

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.005, 1),
            frameon=False
        )

        fig.tight_layout()

        save_figure(
            fig,
            directory,
            settings["filename"]
        )


# ============================================================
# THREE-PANEL FIGURES FOR OVERLEAF
# ============================================================

def combined_figure(group_name, group):

    directory = OUTPUT / group_name

    with plt.rc_context({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    }):

        fig, axes = plt.subplots(
            1, 3,
            figsize=(15, 4.6)
        )

        for ax, metric in zip(axes, METRICS):

            draw_group(
                ax,
                group,
                metric,
                compact=True
            )

        handles, labels = (
            axes[0].get_legend_handles_labels()
        )

        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=len(labels),
            frameon=False,
            columnspacing=1.5,
            handlelength=2.5
        )

        fig.tight_layout(
            rect=[0, 0.12, 1, 1],
            w_pad=1.8
        )

        save_figure(
            fig,
            directory,
            "combined"
        )


# ============================================================
# OVERALL FINAL PERFORMANCE
# ============================================================

def overall_comparison():

    names = [
        "REF",
        "DUEL",
        "DUEL-S1",
        "DUEL-S2",
        "DUEL-S4",
        "DUEL-S2B",
        "DUEL-CYC",
        "DUEL-TAC",
        "DUEL-LR50",
        "DUEL-LR25",
        "DUEL-N5",
        "DUEL-N10",
        "DUEL-N5-DECAY",
        "DUEL-N5-COMBO",
        "REF-N5",
        "REF-N5-DECAY",
    ]

    scores = {
        name: DATA[name].loc[110000, "win_rate"]
        for name in names
        if name in DATA
    }

    scores = pd.Series(scores).sort_values()

    fig, ax = plt.subplots(figsize=(9, 6))

    colours = [
        REFERENCE_COLOUR if name == "REF"
        else COLOURS[1] if name == "DUEL"
        else COLOURS[0]
        for name in scores.index
    ]

    bars = ax.barh(
        scores.index,
        scores.values,
        color=colours,
        height=0.65
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=5,
        fontsize=10
    )

    ax.set_title("Final evaluation performance")

    ax.set_xlabel("Win rate (%)")

    ax.set_xlim(
        0,
        max(35, scores.max() + 6)
    )

    ax.grid(axis="x", alpha=0.23)
    ax.set_axisbelow(True)

    fig.tight_layout()

    save_figure(
        fig,
        OUTPUT,
        "overall_win_rates"
    )


# ============================================================
# RESULTS SUMMARY TABLE
# ============================================================

def export_summary():

    rows = []

    for name, df in DATA.items():

        final = df.loc[110000]

        late = df.loc[70000:110000]

        rows.append({
            "experiment": name,

            "training_runs": RUN_COUNTS.get(name, 1),

            "final_win_rate": final["win_rate"],

            "final_mean_return": final["mean_return"],

            "final_mean_length": final["mean_length"],

            "late_mean_win_rate": late["win_rate"].mean(),

            "late_std_win_rate": late["win_rate"].std(),

            "peak_win_rate": df["win_rate"].max(),

            "peak_step": df["win_rate"].idxmax(),
        })

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "final_win_rate",
        ascending=False
    )

    summary.to_csv(
        OUTPUT / "experiment_summary.csv",
        index=False,
        float_format="%.4f"
    )

    print("\nFINAL RESULTS\n")

    print(
        summary.round(2).to_string(index=False)
    )


# ============================================================
# GENERATE ALL FIGURES
# ============================================================

if __name__ == "__main__":

    for group_name, group in GROUPS.items():

        names = list(group["agents"])

        available = [
            name for name in names
            if name in DATA
        ]

        if names[0] not in DATA or len(available) < 2:

            print(f"[SKIPPED] {group_name}")

            continue

        individual_figures(group_name, group)

        combined_figure(group_name, group)

    overall_comparison()

    export_summary()

    print(f"\nAll figures saved to:\n{OUTPUT}")