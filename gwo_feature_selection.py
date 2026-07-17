# =====================================================
# GREY WOLF OPTIMIZER (GWO)
# Feature Selection Module
# =====================================================

import numpy as np
from xgboost import XGBClassifier


# =====================================================
# FITNESS FUNCTION
# =====================================================

def fitness_function(
        X_train_selected,
        y_train,
        X_test_selected,
        y_test
):

    if X_train_selected.shape[1] == 0:
        return 0

    model = XGBClassifier(
        n_estimators=50,
        max_depth=3,
        random_state=42,
        eval_metric='logloss'
    )

    model.fit(
        X_train_selected,
        y_train
    )

    score = model.score(
        X_test_selected,
        y_test
    )

    return score


# =====================================================
# INITIALIZE WOLVES
# =====================================================

def initialize_wolves(
        n_wolves,
        n_features
):

    wolves = np.random.randint(
        0,
        2,
        size=(n_wolves, n_features)
    )

    for i in range(n_wolves):

        if np.sum(wolves[i]) == 0:

            idx = np.random.randint(
                0,
                n_features
            )

            wolves[i, idx] = 1

    return wolves


# =====================================================
# UPDATE LEADERS
# =====================================================

def update_leaders(
        wolves,
        fitness_scores
):

    sorted_idx = np.argsort(
        fitness_scores
    )[::-1]

    alpha = wolves[
        sorted_idx[0]
    ]

    beta = wolves[
        sorted_idx[1]
    ]

    delta = wolves[
        sorted_idx[2]
    ]

    return (
        alpha,
        beta,
        delta
    )


# =====================================================
# UPDATE POSITION
# =====================================================

def update_position(
        wolf,
        alpha,
        beta,
        delta,
        a
):

    new_wolf = np.zeros_like(
        wolf
    )

    for j in range(
            len(wolf)
    ):

        score = (

            alpha[j]

            +

            beta[j]

            +

            delta[j]

        ) / 3

        probability = (

            score * a

            +

            np.random.rand()
        )

        if probability > 0.5:

            new_wolf[j] = 1

    if np.sum(new_wolf) == 0:

        idx = np.random.randint(
            len(wolf)
        )

        new_wolf[idx] = 1

    return new_wolf


# =====================================================
# MAIN GWO FUNCTION
# =====================================================

def gwo_feature_selection(

        X_train,
        y_train,
        X_test,
        y_test,

        n_wolves=30,
        max_iter=20

):

    n_features = X_train.shape[1]

    wolves = initialize_wolves(
        n_wolves,
        n_features
    )

    for iteration in range(
            max_iter
    ):

        fitness_scores = []

        for wolf in wolves:

            selected = np.where(
                wolf == 1
            )[0]

            score = fitness_function(

                X_train[:, selected],

                y_train,

                X_test[:, selected],

                y_test

            )

            fitness_scores.append(
                score
            )

        fitness_scores = np.array(
            fitness_scores
        )

        alpha, beta, delta = update_leaders(
            wolves,
            fitness_scores
        )

        a = 2 - (

            iteration
            *
            (2 / max_iter)

        )

        for i in range(
                n_wolves
        ):

            wolves[i] = update_position(

                wolves[i],

                alpha,

                beta,

                delta,

                a

            )

        print(

            f"Iteration {iteration+1}",

            f"Best Fitness = {fitness_scores.max():.4f}",

            f"Alpha Features = {np.sum(alpha)}"

        )

    best_idx = np.argmax(
        fitness_scores
    )

    best_wolf = wolves[
        best_idx
    ]

    selected_features = np.where(
        best_wolf == 1
    )[0]

    return selected_features