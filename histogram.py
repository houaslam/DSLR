import numpy as np
import matplotlib.pyplot as plt
from plot_utils import HOUSES, COLORS, get_args, read_data_set, show_plot

# Which Hogwarts course has a homogeneous score distribution between all four houses?


def separation(df, course):
    # how far apart the house averages are, compared to the spread of the course
    # close to 0 = all houses score the same
    house_means = df.groupby("Hogwarts House")[course].mean()
    return house_means.std() / df[course].std()


def main():
    args = get_args("histogram of every course per house")
    df, courses = read_data_set(args.dataset)

    scores = {c: separation(df, c) for c in courses}
    courses.sort(key=lambda c: scores[c])
    answer = courses[:2]

    cols = 4
    rows = (len(courses) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.4 * rows))
    axes = axes.flatten()

    for ax, course in zip(axes, courses):
        values = df[course].dropna()
        bins = np.linspace(values.min(), values.max(), 30)
        for house in HOUSES:
            notes = df[df["Hogwarts House"] == house][course].dropna()
            ax.hist(notes, bins=bins, alpha=0.5, color=COLORS[house], label=house)
        ax.set_title(f"{course}\nseparation = {scores[course]:.2f}", fontsize=10,
                     fontweight="bold" if course in answer else "normal")
        if course in answer:
            for spine in ax.spines.values():
                spine.set_linewidth(2)
        ax.tick_params(labelsize=7)

    for ax in axes[len(courses):]:
        ax.axis("off")

    axes[0].legend(fontsize=8)
    fig.suptitle("Which course has a homogeneous score distribution between the four houses?\n"
                 f"{answer[0]} and {answer[1]}", fontsize=13)
    fig.tight_layout()

    print("most homogeneous courses:")
    for c in courses[:3]:
        print(f"  {c:<32} {scores[c]:.3f}")
    show_plot(fig, args.save)


if __name__ == "__main__":
    main()
