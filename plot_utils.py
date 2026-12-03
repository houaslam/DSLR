import sys
import argparse
import pandas as pd

HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
COLORS = {
    "Gryffindor": "#c0392b",
    "Hufflepuff": "#e1a400",
    "Ravenclaw": "#2e5fa8",
    "Slytherin": "#2a8a4a",
}


def log_error(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def get_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("dataset", nargs="?", default="data/dataset_train.csv")
    parser.add_argument("--save", help="save the plot to a png instead of showing it")
    return parser.parse_args()


def read_data_set(path):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        log_error(f"File not found: {path}")
    except IsADirectoryError:
        log_error(f"{path} is a directory")
    except PermissionError:
        log_error(f"Permission denied: {path}")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        log_error(f"Can't read {path}")

    if "Hogwarts House" not in df.columns:
        log_error("No 'Hogwarts House' column in the dataset")
    df = df[df["Hogwarts House"].isin(HOUSES)]
    if df.empty:
        log_error("No student has a house here, use the train dataset")

    courses = [c for c in df.select_dtypes("number").columns if c != "Index"]
    if not courses:
        log_error("No numeric course in the dataset")
    return df, courses


def show_plot(fig, save):
    import matplotlib.pyplot as plt
    if save:
        fig.savefig(save, dpi=110, bbox_inches="tight")
        print(f"saved to {save}")
    else:
        plt.show()
