"""Train Random Forest and XGBoost to predict UP / SIDEWAYS / DOWN over the next 24 hours."""
import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier

from config import ROOT
from trading.ml.features import CLASSES, FEATURES, dataset

MODELS = ROOT / "models"
JOBS = max(1, (os.cpu_count() or 2) // 2)


def main():
    (x, y, _), (xv, yv, _) = dataset("train"), dataset("val")
    print(f"Train {len(x):,} rows to {x.index.max():%Y-%m-%d} | validation {len(xv):,} rows to {xv.index.max():%Y-%m-%d}")
    print("Train classes:", {c: f"{(y == i).mean():.0%}" for i, c in enumerate(CLASSES)})
    MODELS.mkdir(exist_ok=True)

    best = None
    for leaf in (100, 400):                      # choose the leaf size on validation data
        m = RandomForestClassifier(200, max_depth=8, min_samples_leaf=leaf, n_jobs=JOBS, random_state=0).fit(x, y)
        loss = log_loss(yv, m.predict_proba(xv))
        print(f"Random Forest leaf {leaf}: validation log loss {loss:.4f}, accuracy {accuracy_score(yv, m.predict(xv)):.1%}")
        if best is None or loss < best[0]:
            best = loss, m
    joblib.dump(best[1], MODELS / "random_forest.joblib", compress=3)

    m = XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=4, min_child_weight=50, subsample=0.7,
                      colsample_bytree=0.7, early_stopping_rounds=40, eval_metric="mlogloss", n_jobs=JOBS, random_state=0)
    m.fit(x, y, eval_set=[(xv, yv)], verbose=False)
    print(f"XGBoost: stopped at {m.best_iteration + 1} trees, validation log loss {m.best_score:.4f}, "
          f"accuracy {accuracy_score(yv, m.predict(xv)):.1%}")
    m.save_model(MODELS / "xgboost.json")
    top = sorted(zip(m.feature_importances_, FEATURES), reverse=True)[:5]
    print("XGBoost top features:", ", ".join(f"{n} {v:.2f}" for v, n in top))


if __name__ == "__main__":
    main()
