"""Baseline = mean and standard deviation of the MFCC + logistic regression."""
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import ROOT
from dataset import Windows, summarize


def main():
    train, val = Windows("train"), Windows("validation")
    x_train, x_val = summarize(train.mfcc()), summarize(val.mfcc())
    print(f"Train: {x_train.shape}, validation: {x_val.shape}\n")

    best = (-1, None, None)
    print("    C   weights    accuracy   macro F1   (on validation)")
    for weights in (None, "balanced"):
        for c in (0.01, 0.1, 1, 10):
            model = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=c, class_weight=weights, max_iter=5000))
            model.fit(x_train, train.y)
            pred = model.predict(x_val)
            f1 = f1_score(val.y, pred, average="macro", zero_division=0)
            print(f"{c:5}   {str(weights):9s}  {accuracy_score(val.y, pred):7.3f}   {f1:7.3f}")
            if f1 > best[0]:
                best = (f1, model, (c, weights))

    (ROOT / "models").mkdir(exist_ok=True)
    path = ROOT / "models/baseline.joblib"
    joblib.dump(best[1], path)
    print(f"\nChosen C={best[2][0]}, weights={best[2][1]} (macro F1 {best[0]:.3f}). Saved in {path}")


if __name__ == "__main__":
    main()
