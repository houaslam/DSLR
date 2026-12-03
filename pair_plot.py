import numpy as np
import matplotlib.pyplot as plt
from plot_utils import HOUSES, COLORS, get_args, read_data_set, show_plot

# From this visualization, what features are you going to use for your logistic regression?
#
# dropped:
#   Arithmancy, Care of Magical Creatures -> same for every house (see histogram)
#   Defense Against the Dark Arts -> same info as Astronomy (see scatter_plot)
#   Potions -> houses overlap a lot

FEATURES = ["Astronomy", "Herbology", "Divination", "Muggle Studies", "Ancient Runes",
            "History of Magic", "Transfiguration", "Charms", "Flying"]

SHORT_NAMES = {
    "Defense Against the Dark Arts": "Defense Dark Arts",
    "Care of Magical Creatures": "Care Mag. Creatures",
}


def main():
    args = get_args("pair plot of every course")
    df, courses = read_data_set(args.dataset)
    n = len(courses)

    fig, axes = plt.subplots(n, n, figsize=(2 * n, 2 * n))
    for i, y_course in enumerate(courses):
        for j, x_course in enumerate(courses):
            ax = axes[i, j]
            if i == j:
                # diagonal: histogram of the course
                values = df[y_course].dropna()
                bins = np.linspace(values.min(), values.max(), 20)
                for house in HOUSES:
                    notes = df[df["Hogwarts House"] == house][y_course].dropna()
                    ax.hist(notes, bins=bins, alpha=0.5, color=COLORS[house])
            else:
                for house in HOUSES:
                    students = df[df["Hogwarts House"] == house]
                    ax.scatter(students[x_course], students[y_course], s=1, alpha=0.5,
                               color=COLORS[house])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == n - 1:
                ax.set_xlabel(SHORT_NAMES.get(x_course, x_course), fontsize=8, rotation=45, ha="right")
            if j == 0:
                ax.set_ylabel(SHORT_NAMES.get(y_course, y_course), fontsize=8, rotation=0,
                              ha="right", va="center")
            # grey = a course we don't use
            if y_course not in FEATURES or x_course not in FEATURES:
                ax.set_facecolor("#efefef")

    legend = [plt.Line2D([], [], marker="o", linestyle="", color=COLORS[h], label=h) for h in HOUSES]
    fig.legend(handles=legend, loc="upper right", fontsize=10)
    fig.suptitle("Which features do we use for the logistic regression?\n"
                 "white = kept, grey = dropped", fontsize=14)
    fig.subplots_adjust(left=0.12, bottom=0.10, top=0.94, wspace=0.05, hspace=0.05)

    print("features used:", ", ".join(FEATURES))
    print("dropped:", ", ".join(c for c in courses if c not in FEATURES))
    show_plot(fig, args.save)


if __name__ == "__main__":
    main()
