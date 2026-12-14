from sklearn.metrics import accuracy_score
import sys
import argparse
import pandas as pd
import numpy as np


def log_error(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)

def read_data_set(dataset):
    try:
        df = pd.read_csv(dataset)
        return df
    except FileNotFoundError:
        log_error("File not found.")
    except pd.errors.EmptyDataError:
        log_error("No data")
    except pd.errors.ParserError:
        log_error("Parse error")
    except Exception:
        log_error("Some other exception")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="data/basic_logistic_regression.csv")
    parser.add_argument("prediction", help="houses.csv")
    args = parser.parse_args()

    df = read_data_set(args.dataset)
    p_df = read_data_set(args.prediction)
    print(df["Hogwarts House"].to_numpy())
    accuracy = accuracy_score(df["Hogwarts House"].to_numpy(), p_df["Hogwarts House"].to_numpy())
    print(f"accuracy = : {(accuracy * 100)}%")

        

if __name__ == "__main__":
    main()
