import itertools
import matplotlib.pyplot as plt
from plot_utils import HOUSES, COLORS, get_args, read_data_set, show_plot

# What are the two features that are similar?


def main():
    args = get_args("scatter plot of the two most similar courses")
    df, courses = read_data_set(args.dataset)

    # correlation of every pair: +1 or -1 means they're on a straight line
    pairs = []
    for a, b in itertools.combinations(courses, 2):
        both = df[[a, b]].dropna()
        pairs.append((both[a].corr(both[b]), a, b))
    pairs.sort(key=lambda p: abs(p[0]), reverse=True)

    print("most similar courses:")
    for r, a, b in pairs[:5]:
        print(f"  {r:+.4f}  {a} / {b}")

    r, x, y = pairs[0]
    fig, ax = plt.subplots(figsize=(9, 7))
    for house in HOUSES:
        students = df[df["Hogwarts House"] == house]
        ax.scatter(students[x], students[y], s=12, alpha=0.6, color=COLORS[house], label=house)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"What are the two features that are similar?\n{x} / {y}: correlation = {r:+.4f}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    show_plot(fig, args.save)


if __name__ == "__main__":
    main()
