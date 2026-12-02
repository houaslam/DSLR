import sys, json
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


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

def loop(X, Y, learning_rate=0.01, iterations=4000):
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0
    for _ in range(iterations):
        linear_modal = np.dot(X, weights) + bias
        prediction = sigmoid(linear_modal)
        
        error = prediction - Y
        
        dw = (np.dot(X.T, error)) / n_samples
        db =  np.sum(error) / n_samples
        
        weights -= learning_rate *dw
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
        "--iterations", type=int, default=4000
    )
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")

    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    learning_rate = args.learning_rate
    iterations = args.iterations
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
        model = loop(X, Y, learning_rate, iterations)
        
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
