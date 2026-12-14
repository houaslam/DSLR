import  json
import argparse
import pandas as pd
import numpy as np
 

def read_data_set(dataset):
    try:
        df = pd.read_csv(dataset)
        return df
    except FileNotFoundError:
        print("File not found.")
    except pd.errors.EmptyDataError:
        print("No data")
    except pd.errors.ParserError:
        print("Parse error")
    except Exception:
        print("Some other exception")


def line(x, weight, bias):
    return weight * x + bias


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def loop(X, Y, learning_rate=0.01, iterations=4000, *, batch_size=None):
    X = np.asarray(X)
    Y = np.asarray(Y)
    n_samples, n_features = X.shape
    batch_size = n_samples if batch_size is None else min(batch_size, n_samples)
    weights = np.zeros(n_features)
    bias = 0
    rng = np.random.default_rng(42)

    for _ in range(iterations):
        if batch_size == n_samples:
            order = None
        else:
            order = rng.permutation(n_samples)

        for start in range(0, n_samples, batch_size):
            rows = slice(None) if order is None else order[start:start + batch_size]
            X_batch = X[rows]
            Y_batch = Y[rows]
            prediction = sigmoid(np.dot(X_batch, weights) + bias)
            error = prediction - Y_batch

            dw = np.dot(X_batch.T, error) / len(X_batch)
            db = np.mean(error)
            weights -= learning_rate * dw
            bias -= learning_rate * db

    return {"weights" : weights, "bias" : bias}


def normalize_dataset(X):
    mean = X.mean()
    std = X.std()
    std = std.replace(0, 1)
    
    return {
        "X" : (X - mean) / std,
        "mean": mean,
        "std": std
    }
    
def save_models(models_data):
    with open("model/models.json", "w") as file:
        json.dump(models_data, file, indent=2)
        

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="data/basic_logistic_regression.csv")
    parser.add_argument(
        "--learning-rate", type=float, default=0.01
    )
    parser.add_argument(
        "--optimizer", choices=("batch", "sgd", "mini-batch"), default="batch"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="rows per update with --optimizer mini-batch (default: 32)",
    )
    parser.add_argument(
        "--iterations", type=int,
        help="passes over the training data (default: 4000 for batch, 50 otherwise)",
    )
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")

    if args.iterations is not None and args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    learning_rate = args.learning_rate
    iterations = args.iterations or (4000 if args.optimizer == "batch" else 50)
    batch_size = {"batch": None, "sgd": 1, "mini-batch": args.batch_size}[args.optimizer]
    df = read_data_set(args.dataset)
    df = df[["Arithmancy", "Hogwarts House", "Herbology",
             "Defense Against the Dark Arts", "Ancient Runes"]]

    df = df.fillna(df.mean(numeric_only=True))

    X = df[["Arithmancy", "Herbology",
            "Defense Against the Dark Arts", "Ancient Runes"]]
    normalized_data = normalize_dataset(X)
    X = normalized_data["X"]
    houses = df["Hogwarts House"].unique()

    models = {}
    for house in houses:
        Y = (df["Hogwarts House"] == house).astype(int)
        model = loop(X, Y, learning_rate, iterations, batch_size=batch_size)
        
        models[house] = {
            "weights": model["weights"].tolist(),
            "bias": float(model["bias"]),
        }

    
    models_data = {
        "features": X.columns.tolist(),
        "mean": normalized_data["mean"].to_dict(),
        "std": normalized_data["std"].to_dict(),
        "models": models,
    }
    save_models(models_data)



if __name__ == "__main__":
    main()
