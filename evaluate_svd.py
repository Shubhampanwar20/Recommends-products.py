import random
import numpy as np
from surprise import Dataset, SVD, BaselineOnly, accuracy
from surprise.model_selection import GridSearchCV

SEED = 42


def run(data, param_grid):
    random.seed(SEED)
    np.random.seed(SEED)

    raw = list(data.raw_ratings)
    random.shuffle(raw)
    cut = int(0.8 * len(raw))
    train_raw, test_raw = raw[:cut], raw[cut:]
    data.raw_ratings = train_raw
    testset = data.construct_testset(test_raw)

    print(f"Total ratings : {len(raw):,}")
    print(f"Train / test  : {len(train_raw):,} / {len(test_raw):,}\n")

    mean_rating = np.mean([r for (_, _, r, _) in train_raw])
    rmse_mean = float(np.sqrt(np.mean([(mean_rating - r) ** 2 for (_, _, r) in testset])))

    trainset = data.build_full_trainset()
    base = BaselineOnly(verbose=False)
    base.fit(trainset)
    rmse_base = accuracy.rmse(base.test(testset), verbose=False)

    default_svd = SVD(random_state=SEED)
    default_svd.fit(trainset)
    rmse_default = accuracy.rmse(default_svd.test(testset), verbose=False)

    print("Running GridSearchCV (5-fold CV). This can take a few minutes...")
    gs = GridSearchCV(SVD, param_grid, measures=["rmse"], cv=5, n_jobs=-1)
    gs.fit(data)
    best = gs.best_params["rmse"]
    cv_rmse = gs.best_score["rmse"]

    tuned = SVD(random_state=SEED, **best)
    tuned.fit(trainset)
    rmse_tuned = accuracy.rmse(tuned.test(testset), verbose=False)

    print("\n=== RESULTS (RMSE, lower is better; measured on the 20% held-out ratings) ===")
    print(f"Global mean baseline : {rmse_mean:.4f}")
    print(f"BaselineOnly         : {rmse_base:.4f}")
    print(f"Default SVD          : {rmse_default:.4f}")
    print(f"Tuned SVD            : {rmse_tuned:.4f}")
    print(f"\nBest parameters      : {best}")
    print(f"5-fold CV RMSE (train part): {cv_rmse:.4f}")
    print(f"Tuned SVD vs global mean   : {100 * (rmse_mean - rmse_tuned) / rmse_mean:.1f}% lower RMSE")
    print(f"Tuned SVD vs default SVD   : {100 * (rmse_default - rmse_tuned) / rmse_default:.1f}% lower RMSE")


if __name__ == "__main__":
    grid = {
        "n_factors": [50, 100],
        "n_epochs": [20, 30],
        "lr_all": [0.002, 0.005],
        "reg_all": [0.02, 0.1],
    }
    run(Dataset.load_builtin("ml-100k"), grid)
