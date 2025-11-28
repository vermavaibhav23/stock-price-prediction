import json
import os
import matplotlib.pyplot as plt
import argparse

def load_metrics(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        lines = f.readlines()
    metrics = {}
    for line in lines:
        if ":" in line:
            k, v = line.strip().split(":")
            metrics[k.strip()] = float(v.strip())
    return metrics

def main(symbol):
    base_path = "reports/figures"

    baseline_file = os.path.join(base_path, f"{symbol}_accuracy_baseline.txt")
    forest_file = os.path.join(base_path, f"{symbol}_accuracy_forest.txt")

    baseline = load_metrics(baseline_file)
    forest = load_metrics(forest_file)

    if baseline is None or forest is None:
        print("❌ Missing accuracy files. Run train.py for both baseline and forest first.")
        return

    # Prepare comparison table
    table_path = os.path.join(base_path, f"{symbol}_accuracy_table.txt")
    with open(table_path, "w") as f:
        f.write("Model\tAccuracy\tPrecision\tRecall\tF1\tROC-AUC\n")
        f.write(f"Baseline\t{baseline['Accuracy']:.4f}\t{baseline['Precision']:.4f}\t{baseline['Recall']:.4f}\t{baseline['F1']:.4f}\t{baseline['ROC-AUC']:.4f}\n")
        f.write(f"Improved\t{forest['Accuracy']:.4f}\t{forest['Precision']:.4f}\t{forest['Recall']:.4f}\t{forest['F1']:.4f}\t{forest['ROC-AUC']:.4f}\n")

    print("\n✅ Saved comparison table at:", table_path)

    # Create a bar graph of accuracies
    models = ["Baseline", "Improved"]
    accuracies = [baseline["Accuracy"], forest["Accuracy"]]

    plt.figure(figsize=(6, 4))
    plt.bar(models, accuracies)
    plt.title(f"{symbol} Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)

    graph_path = os.path.join(base_path, f"{symbol}_accuracy_comparison.png")
    plt.savefig(graph_path)
    plt.close()

    print("✅ Saved accuracy comparison graph at:", graph_path)

    # Print analysis
    print("\n---------- PERFORMANCE ANALYSIS ----------")
    print(f"Baseline Accuracy: {baseline['Accuracy']:.4f}")
    print(f"Improved Accuracy: {forest['Accuracy']:.4f}")
    print(f"Difference: {(forest['Accuracy'] - baseline['Accuracy']):.4f}")
    print("------------------------------------------")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, required=True)
    args = parser.parse_args()
    main(args.symbol)
