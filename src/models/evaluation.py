import pandas as pd
import joblib
import logging
import mlflow
import dagshub
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------
# DAGsHub + MLflow setup
# ---------------------------
dagshub.init(
    repo_owner="KaustavWayne",
    repo_name="swiggy-delivery-time-prediction",
    mlflow=True
)

mlflow.set_tracking_uri(
    "https://dagshub.com/KaustavWayne/swiggy-delivery-time-prediction.mlflow"
)

mlflow.set_experiment("DVC Pipeline")

TARGET = "time_taken"

# ---------------------------
# Logger
# ---------------------------
logger = logging.getLogger("model_evaluation")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
logger.addHandler(handler)

# ---------------------------
# Utils
# ---------------------------
def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def make_X_y(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def load_model(path: Path):
    return joblib.load(path)

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":

    root = Path(__file__).parent.parent.parent

    train_path = root / "data" / "processed" / "train_processed.csv"
    test_path = root / "data" / "processed" / "test_processed.csv"
    model_path = root / "models" / "model.joblib"

    # load data
    train_df = load_data(train_path)
    test_df = load_data(test_path)
    logger.info("Train & test data loaded")

    X_train, y_train = make_X_y(train_df)
    X_test, y_test = make_X_y(test_df)

    # load model
    model = load_model(model_path)
    logger.info("Model loaded")

    # predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    # cross-validation
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )
    mean_cv = -cv_scores.mean()

    # ---------------------------
    # MLflow logging
    # ---------------------------
    with mlflow.start_run():

        mlflow.set_tag(
            "model",
            "StackingRegressor + TransformedTargetRegressor"
        )

        # 🔑 SAFE use of model.get_params()
        model_params = model.get_params()

        filtered_params = {
            "cv": model_params.get("regressor__cv"),
            "meta_model": type(
                model_params.get("regressor__final_estimator")
            ).__name__,
            "base_models": "RandomForest + LightGBM"
        }

        mlflow.log_params(filtered_params)

        # metrics
        mlflow.log_metric("train_mae", train_mae)
        mlflow.log_metric("test_mae", test_mae)
        mlflow.log_metric("train_r2", train_r2)
        mlflow.log_metric("test_r2", test_r2)
        mlflow.log_metric("mean_cv_mae", mean_cv)

        # individual CV scores
        for i, score in enumerate(-cv_scores):
            mlflow.log_metric(f"cv_fold_{i}", score)

        # log datasets
        mlflow.log_input(
            mlflow.data.from_pandas(train_df, targets=TARGET),
            context="training"
        )
        mlflow.log_input(
            mlflow.data.from_pandas(test_df, targets=TARGET),
            context="validation"
        )

        # log model
        mlflow.sklearn.log_model(
            model,
            artifact_path="model"
        )

        logger.info("MLflow logging completed")
