import argparse
import pickle
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(description="Train the sign language classifier.")
    parser.add_argument("--dataset", default="./data.pickle")
    parser.add_argument("--output", default="./model.p")
    args = parser.parse_args()

    with open(args.dataset, "rb") as dataset_file:
        data_dict = pickle.load(dataset_file)

    data = np.asarray(data_dict["data"])
    labels = np.asarray(data_dict["labels"])
    counts = Counter(labels)

    if len(counts) < 2:
        raise SystemExit("At least two gesture labels are required.")
    if min(counts.values()) < 2:
        raise SystemExit("Each gesture label needs at least two usable samples.")

    x_train, x_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=0.2,
        random_state=42,
        shuffle=True,
        stratify=labels,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(
        classification_report(
            y_test,
            predictions,
            labels=sorted(counts.keys()),
            zero_division=0,
        )
    )

    with open(args.output, "wb") as model_file:
        pickle.dump(
            {
                "model": model,
                "labels": sorted(counts.keys()),
                "feature_count": data.shape[1],
            },
            model_file,
        )

    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
