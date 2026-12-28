import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

scores = []
for seed in range(10):
    X, y = make_moons(n_samples=200, noise=0.3, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )

    model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.1, 0.3, 1, 3]}
    search = GridSearchCV(model, grid, cv=5)
    search.fit(X_train, y_train)

    score = search.score(X_test, y_test)
    scores.append(score)
    print(seed, round(score, 3), search.best_params_)

print(f"mean {np.mean(scores):.3f}, std {np.std(scores, ddof=1):.3f}")