import sys, json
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

def get_models(path):
    try:
        file =  open(path)
        return json.load(file)
    except Exception as e:
        log_error(f"Error opening the models files : {e}") 
        
def predict(X, model):
    weights = np.array( model["weights"])
    bias = np.float64(model["bias"])
    z = np.dot(X, weights) + bias
    return sigmoid(z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="data/basic_logistic_regression.csv")
    parser.add_argument("model", help="model.json")
    args = parser.parse_args()

    models_data = get_models(args.model)
    df = read_data_set(args.dataset)
    models = models_data["models"]
    features = models_data["features"]
    mean = pd.Series(models_data["mean"])
    std = pd.Series(models_data["std"])

    X = df[features].fillna(mean)
    X = (X - mean) / std

    predicted_houses = []

    for _, row in X.iterrows():
        predictions = {}

        for house, model in models.items():
            predictions[house] = predict(row, model)

        predicted_houses.append(
            max(predictions, key=predictions.get)
        )

    output = pd.DataFrame({
        "Index": df["Index"].to_numpy(),
        "Hogwarts House": predicted_houses,
    })
    output.to_csv("houses.csv", index=False)
        

if __name__ == "__main__":
    main()
