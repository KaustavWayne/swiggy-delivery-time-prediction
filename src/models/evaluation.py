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

    stacking_path = root / "models" / "stacking_regressor.joblib"
    transformer_path = root / "models" / "power_transformer.joblib"
    preprocessor_path = root / "models" / "preprocessor.joblib"

    # Load data
    train_df = load_data(train_path)
    test_df = load_data(test_path)

    X_train, y_train = make_X_y(train_df)
    X_test, y_test = make_X_y(test_df)

    # Load model
    model = load_model(model_path)
    logger.info("Model loaded")

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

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
    with mlflow.start_run() as run:

        # 👇 THIS REPLACES REGISTRY STAGES
        mlflow.set_tag("stage", "staging")
        mlflow.set_tag("model_type", "StackingRegressor + TTR")

        mlflow.log_metrics({
            "train_mae": train_mae,
            "test_mae": test_mae,
            "train_r2": train_r2,
            "test_r2": test_r2,
            "mean_cv_mae": mean_cv
        })

        # Log model (MLflow 3.x correct way)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="delivery_time_predictor",
            input_example=X_test.iloc[:5]
        )

        # Extra artifacts
        mlflow.log_artifact(stacking_path)
        mlflow.log_artifact(transformer_path)
        mlflow.log_artifact(preprocessor_path)

        logger.info(
            f"Run {run.info.run_id} logged as STAGING model"
        )
