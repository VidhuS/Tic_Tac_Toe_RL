"""
Plot the recorded Tic-Tac-Toe RL experiment results.

Run:
    python3 plot_rl_experiment_results.py

Requires:
    matplotlib

The script creates three separate figures and PNG files in the
current working directory, then displays the figures.
These are plots of recorded results, not new training runs.
"""

from pathlib import Path
import matplotlib.pyplot as plt


OUTPUT_DIR = Path.cwd()

# Recorded training outcomes: percentages.
training = {
    "V1": {"X wins": 92.39, "Draws": 2.89, "O wins": 4.72},
    "V2-A": {"X wins": 92.57, "Draws": 3.52, "O wins": 3.91},
    "V2-B": {"X wins": 40.41, "Draws": 45.00, "O wins": 14.59},
}

# Recorded frozen-policy evaluation outcomes: percentages.
# V1 and V2-A tactical evaluation was not performed.
evaluation = {
    "V1": {
        "Random": {"X wins": 97.76, "Draws": 1.55, "O wins": 0.69},
        "Tactical": None,
        "Minimax": {"X wins": 0.00, "Draws": 50.17, "O wins": 49.83},
    },
    "V2-A": {
        "Random": {"X wins": 96.99, "Draws": 2.52, "O wins": 0.49},
        "Tactical": None,
        "Minimax": {"X wins": 0.00, "Draws": 100.00, "O wins": 0.00},
    },
    "V2-B": {
        "Random": {"X wins": 94.41, "Draws": 5.59, "O wins": 0.00},
        "Tactical": {"X wins": 54.77, "Draws": 45.23, "O wins": 0.00},
        "Minimax": {"X wins": 0.00, "Draws": 100.00, "O wins": 0.00},
    },
}

target_values = {
    "V1": {3: 0.09265101, 6: 0.08338591, 7: 0.09265101},
    "V2-A": {3: 0.50000000, 6: 0.36450000, 7: 0.45500000},
    "V2-B": {3: 0.50000000, 6: 0.45000000, 7: 0.45000000},
}


def save_and_show(fig, filename):
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.show()
    plt.close(fig)


def plot_training_outcomes():
    agents = list(training.keys())
    categories = ["X wins", "Draws", "O wins"]

    fig, ax = plt.subplots(figsize=(9, 5))
    x_positions = list(range(len(agents)))
    width = 0.23

    for index, category in enumerate(categories):
        values = [training[agent][category] for agent in agents]
        offsets = [
            x + (index - 1) * width
            for x in x_positions
        ]
        bars = ax.bar(offsets, values, width, label=category)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)

    ax.set_title("Training outcomes by agent")
    ax.set_ylabel("Games (%)")
    ax.set_xlabel("Agent")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(agents)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_and_show(fig, "rl_training_outcomes.png")


def plot_frozen_evaluation():
    agents = list(evaluation.keys())
    opponents = ["Random", "Tactical", "Minimax"]
    categories = ["X wins", "Draws", "O wins"]

    fig, ax = plt.subplots(figsize=(12, 6))

    # Each agent/opponent combination gets a stacked bar.
    labels = []
    x_positions = []
    x = 0

    for agent in agents:
        for opponent in opponents:
            result = evaluation[agent][opponent]
            labels.append(f"{agent}\n{opponent}")
            x_positions.append(x)
            x += 1
        x += 0.5

    bottoms = [0.0] * len(labels)

    for category in categories:
        values = []
        for agent in agents:
            for opponent in opponents:
                result = evaluation[agent][opponent]
                values.append(
                    result[category] if result is not None else 0.0
                )

        bars = ax.bar(
            x_positions,
            values,
            bottom=bottoms,
            label=category,
        )

        for bar, value, bottom in zip(bars, values, bottoms):
            if value >= 4:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom + value / 2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7,
                )

        bottoms = [
            bottom + value
            for bottom, value in zip(bottoms, values)
        ]

    ax.set_title("Frozen-policy evaluation outcomes")
    ax.set_ylabel("Games (%)")
    ax.set_xlabel("Agent and evaluation opponent")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # V1 and V2-A tactical bars are intentionally empty because
    # those evaluations were not run.
    ax.text(
        0.5,
        -0.18,
        "Tactical evaluation was only performed for V2-B; "
        "empty V1/V2-A tactical bars mean not tested, not zero.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
    )

    fig.tight_layout()
    save_and_show(fig, "rl_frozen_evaluation.png")


def plot_target_state_values():
    agents = list(target_values.keys())
    actions = [3, 6, 7]

    fig, ax = plt.subplots(figsize=(9, 5))
    x_positions = list(range(len(agents)))
    width = 0.23

    for index, action in enumerate(actions):
        values = [target_values[agent][action] for agent in agents]
        offsets = [
            x + (index - 1) * width
            for x in x_positions
        ]

        bars = ax.bar(
            offsets,
            values,
            width,
            label=f"Action {action}",
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    ax.set_title("Learned action values at the diagnostic target state")
    ax.set_ylabel("Estimated state value")
    ax.set_xlabel("Agent")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(agents)
    ax.set_ylim(0, 0.62)
    ax.legend(title="X move")
    ax.grid(axis="y", alpha=0.25)

    ax.text(
        0.5,
        -0.18,
        "Minimax scores: action 3 = draw; actions 6 and 7 = loss.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
    )

    fig.tight_layout()
    save_and_show(fig, "rl_target_state_values.png")


def main():
    print("Generating plots from recorded experiment results...")
    print("No agents are trained and no new evaluation games are run.")
    print()

    plot_training_outcomes()
    plot_frozen_evaluation()
    plot_target_state_values()

    print("\nAll plots generated.")


if __name__ == "__main__":
    main()
