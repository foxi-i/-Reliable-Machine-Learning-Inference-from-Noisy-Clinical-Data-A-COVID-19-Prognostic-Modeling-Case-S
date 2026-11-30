"""
Benchmark.py  (inner-validation version)

Benchmark six machine learning classifiers
with and without IFOSS preprocessing.

Protocol
--------
1. The training set (X_train, y_train) is split (stratified 80/20)
   into an inner-training set and an inner validation set.
2. IFOSS (best hyperparameters from IFOSS.py) is applied to the
   inner-training set only.
3. Each model is trained on the inner-training set
   (original or IFOSS-resampled).
4. The inner validation set is used for:
     - CatBoost early stopping
     - selecting the Youden-J decision threshold
5. The held-out test set (X_test, y_test) is used only once,
   for the final evaluation at the validation-selected threshold.

Outputs
-------
Table 1: Baseline Results (No IFOSS)
Table 2: Results with IFOSS
Table 3: Absolute % Point Change
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)

from imblearn import FunctionSampler
from imblearn.under_sampling import OneSidedSelection

import xgboost as xgb
import lightgbm as lgb
import catboost as cb


SEED = 42


# ============================================================
# INPUT DATA
# ============================================================

"""
Option 1
--------
Use datasets already in memory.
"""

try:

    X_train = Xl
    y_train = yl

    X_test = Xl_t
    y_test = yl_t

    print("Using datasets from memory.")

except NameError:

    """
    Option 2
    --------
    Load datasets from CSV files.
    """

    X_train = pd.read_csv("X_train.csv")
    y_train = pd.read_csv("y_train.csv").iloc[:, 0]

    X_test = pd.read_csv("X_test.csv")
    y_test = pd.read_csv("y_test.csv").iloc[:, 0]

    print("Loaded datasets from CSV files.")


y_train = np.asarray(y_train).reshape(-1)
y_test = np.asarray(y_test).reshape(-1)


# ============================================================
# BEST IFOSS HYPERPARAMETERS
# ============================================================

"""
Taken from IFOSS.py (variable `best_params`) if it is in memory.
Otherwise the values below are used -- replace them with your
Optuna result.
"""

try:

    IFOSS_PARAMS = dict(best_params)

    print("Using IFOSS parameters from memory:", IFOSS_PARAMS)

except NameError:

    IFOSS_PARAMS = {
        "max_samples": 2718,
        "contamination": 0.17628539386580175,
        "max_features": 0.3008788504656782,
        "n_neighbors": 3,
        "n_seeds_S": 153
    }

    print("Using fixed IFOSS parameters:", IFOSS_PARAMS)


# ============================================================
# INNER SPLIT (TRAIN -> INNER-TRAIN + VALIDATION)
# ============================================================

X_inner, X_val, y_inner, y_val = train_test_split(

    X_train,
    y_train,

    test_size=0.20,

    stratify=y_train,

    random_state=SEED

)

print(f"Inner-train: {len(X_inner)} | Validation: {len(X_val)} | Test: {len(X_test)}")


# ============================================================
# IFOSS (applied to inner-training data only)
# ============================================================

def apply_ifoss(

        X,
        y,

        max_samples,
        contamination,
        max_features,
        n_neighbors,
        n_seeds_S

):

    def remove_outliers(X_, y_):

        isolation = IsolationForest(

            max_samples=min(max_samples, len(X_)),

            contamination=contamination,

            max_features=max_features,

            bootstrap=True,

            random_state=SEED

        )

        isolation.fit(X_)

        mask = isolation.predict(X_) == 1

        return X_[mask], y_[mask]

    sampler = FunctionSampler(

        func=remove_outliers

    )

    X_clean, y_clean = sampler.fit_resample(

        X,
        y

    )

    oss = OneSidedSelection(

        sampling_strategy="majority",

        n_neighbors=n_neighbors,

        n_seeds_S=n_seeds_S,

        random_state=SEED,

        n_jobs=-1

    )

    X_resampled, y_resampled = oss.fit_resample(

        X_clean,
        y_clean

    )

    if isinstance(X_resampled, np.ndarray):

        X_resampled = pd.DataFrame(

            X_resampled,

            columns=X.columns

        )

    return X_resampled, np.asarray(y_resampled).reshape(-1)


X_ifoss, y_ifoss = apply_ifoss(

    X_inner,
    y_inner,

    **IFOSS_PARAMS

)

print(f"Inner-train after IFOSS: {len(X_ifoss)} "
      f"(class 1: {int(y_ifoss.sum())}, class 0: {int(len(y_ifoss) - y_ifoss.sum())})")


# ============================================================
# Detect categorical variables
# ============================================================

cat_cols = [

    c

    for c in X_train.columns

    if X_train[c].dtype == "object"

    or str(X_train[c].dtype) == "category"

]

num_cols = [

    c

    for c in X_train.columns

    if c not in cat_cols

]

cat_idx = [

    X_train.columns.get_loc(c)

    for c in cat_cols

]


# ============================================================
# SVM preprocessing
# ============================================================

svm_preprocessor = ColumnTransformer(

    transformers=[

        (

            "num",

            StandardScaler(),

            num_cols

        ),

        (

            "cat",

            OrdinalEncoder(

                handle_unknown="use_encoded_value",

                unknown_value=-1

            ),

            cat_cols

        )

    ],

    remainder="drop"

)


# ============================================================
# MODELS
# ============================================================

models = {

    "Logistic Regression":

        LogisticRegression(

            solver="liblinear",

            random_state=SEED,

            max_iter=2000

        ),

    "SVM (RBF)":

        Pipeline(

            steps=[

                (

                    "prep",

                    svm_preprocessor

                ),

                (

                    "clf",

                    SVC(

                        kernel="rbf",

                        probability=True,

                        C=1.0,

                        gamma="scale",

                        class_weight="balanced",

                        random_state=SEED

                    )

                )

            ]

        ),

    "Random Forest":

        RandomForestClassifier(

            n_estimators=1000,

            random_state=SEED,

            n_jobs=-1

        ),

    "XGBoost":

        xgb.XGBClassifier(

            n_estimators=1000,

            eval_metric="logloss",

            random_state=SEED,

            n_jobs=-1,

            enable_categorical=True,

            use_label_encoder=False

        ),

    "LightGBM":

        lgb.LGBMClassifier(

            n_estimators=1000,

            random_state=SEED,

            verbose=-1,

            n_jobs=-1

        ),

    "CatBoost":

        cb.CatBoostClassifier(

            iterations=1000,

            loss_function="Logloss",

            random_seed=SEED,

            verbose=0,

            task_type="CPU",

            thread_count=-1,

            early_stopping_rounds=200

        )

}


# ============================================================
# EVALUATION FUNCTIONS
# ============================================================

def youden_threshold(y_true, probability):

    """Youden-J threshold -- called on the VALIDATION set only."""

    fpr, tpr, thr = roc_curve(

        y_true,

        probability

    )

    J = tpr - fpr

    idx = np.argmax(J)

    return thr[idx]


def evaluate(y_true, probability, threshold):

    """Test-set metrics at a threshold fixed on the validation set."""

    prediction = (

        probability >= threshold

    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(

        y_true,

        prediction,

        labels=[0, 1]

    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {

        "AUC":

            roc_auc_score(

                y_true,

                probability

            ),

        "Weighted F1":

            f1_score(

                y_true,

                prediction,

                average="weighted",

                zero_division=0

            ),

        "Accuracy":

            accuracy_score(

                y_true,

                prediction

            ),

        "Balanced Accuracy":

            balanced_accuracy_score(

                y_true,

                prediction

            ),

        "G-Mean":

            np.sqrt(

                sensitivity *

                specificity

            ),

        "Sensitivity":

            sensitivity,

        "Specificity":

            specificity,

        "Threshold":

            threshold

    }


def fit_and_evaluate(name, model, X_fit, y_fit):

    """Train on inner-train, tune on validation, evaluate on test."""

    if name == "CatBoost":

        if len(cat_idx) > 0:

            model.fit(

                X_fit,
                y_fit,

                eval_set=(X_val, y_val),

                cat_features=cat_idx,

                use_best_model=True

            )

        else:

            model.fit(

                X_fit,
                y_fit,

                eval_set=(X_val, y_val),

                use_best_model=True

            )

    else:

        model.fit(

            X_fit,
            y_fit

        )

    # threshold selected on the validation set
    val_probability = model.predict_proba(

        X_val

    )[:, 1]

    threshold = youden_threshold(

        y_val,

        val_probability

    )

    # single evaluation on the held-out test set
    test_probability = model.predict_proba(

        X_test

    )[:, 1]

    return evaluate(

        y_test,

        test_probability,

        threshold

    )


# ============================================================
# BENCHMARK
# ============================================================

results_without_ifoss = {}
results_with_ifoss = {}

print("\n" + "=" * 60)
print("Running Benchmark (inner validation)")
print("=" * 60)

for name, model in models.items():

    print(f"\n{name}")

    # ========================================================
    # BASELINE (WITHOUT IFOSS)
    # ========================================================

    results_without_ifoss[name] = fit_and_evaluate(

        name,
        model,

        X_inner,
        y_inner

    )

    # ========================================================
    # WITH IFOSS
    # ========================================================

    results_with_ifoss[name] = fit_and_evaluate(

        name,
        model,

        X_ifoss,
        y_ifoss

    )

    print("Done")


# ============================================================
# RESULTS TABLES
# ============================================================

metrics_cols = [

    "AUC",

    "Weighted F1",

    "Accuracy",

    "Balanced Accuracy",

    "G-Mean"

]

extra_cols = [

    "Sensitivity",

    "Specificity",

    "Threshold"

]

df_base_all = pd.DataFrame(

    results_without_ifoss

).T

df_ifoss_all = pd.DataFrame(

    results_with_ifoss

).T

df_base = df_base_all[metrics_cols]

df_ifoss = df_ifoss_all[metrics_cols]

df_improvement = (

    df_ifoss -

    df_base

) * 100


# ============================================================
# PRINT TABLES
# ============================================================

print("\n===== Table 1: Baseline Results (No IFOSS) =====")

print(

    df_base.round(6).to_markdown()

)

print("\n===== Table 2: With IFOSS =====")

print(

    df_ifoss.round(6).to_markdown()

)

print("\n===== Table 3: Absolute % Point Change (With IFOSS − No IFOSS) =====")

print(

    df_improvement.round(2).to_markdown()

)

print("\n===== Operating point (threshold chosen on validation set) =====")

print(

    pd.concat(

        {

            "No IFOSS": df_base_all[extra_cols],

            "With IFOSS": df_ifoss_all[extra_cols]

        },

        axis=1

    ).astype(float).round(4).to_markdown()

)


# ============================================================
# SAVE RESULTS
# ============================================================

with pd.ExcelWriter(

    "Benchmark_Results.xlsx"

) as writer:

    df_base.to_excel(

        writer,

        sheet_name="Without IFOSS"

    )

    df_ifoss.to_excel(

        writer,

        sheet_name="With IFOSS"

    )

    df_improvement.to_excel(

        writer,

        sheet_name="Improvement"

    )

    pd.concat(

        {

            "No IFOSS": df_base_all[extra_cols],

            "With IFOSS": df_ifoss_all[extra_cols]

        },

        axis=1

    ).to_excel(

        writer,

        sheet_name="Operating Point"

    )


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("Benchmark Completed")
print("=" * 60)

print("\nResults saved to:")
print("  Benchmark_Results.xlsx")
