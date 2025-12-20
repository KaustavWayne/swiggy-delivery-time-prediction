import pandas as pd
import yaml
import joblib
import logging
from pathlib import Path

from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression

TARGET = "time_taken"

# ---------------------------
# Logger
# ---------------------------
logger = logging.getLogger("model_training")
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


def read_params(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_X_y(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def save_model(model, save_path: Path):
    joblib.dump(model, save_path)


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":

    root = Path(__file__).parent.parent.parent

    # paths
    train_data_path = root / "data" / "processed" / "train_processed.csv"
    params_path = root / "params.yaml"
    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)

    # ---------------------------
    # Load data
    # ---------------------------
    df = load_data(train_data_path)
    logger.info("Training data loaded")

    X_train, y_train = make_X_y(df)
    logger.info("X and y split completed")

    # ---------------------------
    # Read parameters
    # ---------------------------
    params = read_params(params_path)["Train"]

    rf_params = params["Random_Forest"]
    lgbm_params = params["LightGBM"]

    logger.info("Parameters loaded from params.yaml")

    # ---------------------------
    # Base models
    # ---------------------------
    rf = RandomForestRegressor(**rf_params)
    lgbm = LGBMRegressor(**lgbm_params)

    # ---------------------------
    # Meta model
    # ---------------------------
    meta_model = LinearRegression()

    # ---------------------------
    # Stacking Regressor
    # ---------------------------
    stacking_reg = StackingRegressor(
        estimators=[
            ("rf", rf),
            ("lgbm", lgbm)
        ],
        final_estimator=meta_model,
        cv=5,
        n_jobs=-1
    )

    logger.info("Stacking Regressor built")

    # ---------------------------
    # Target Transformer
    # ---------------------------
    ttr = TransformedTargetRegressor(
        regressor=stacking_reg,
        transformer=PowerTransformer()
    )

    logger.info("Target transformer wrapped")

    # ---------------------------
    # Train
    # ---------------------------
    ttr.fit(X_train, y_train)
    logger.info("Model training completed")

    # ---------------------------
    # Extract fitted components
    # ---------------------------
    fitted_stacking = ttr.regressor_
    fitted_transformer = ttr.transformer_

    # ---------------------------
    # Save artifacts
    # ---------------------------
    save_model(ttr, model_dir / "model.joblib")
    logger.info("Full model (TTR) saved")

    save_model(fitted_stacking, model_dir / "stacking_regressor.joblib")
    logger.info("Stacking regressor saved")

    save_model(fitted_transformer, model_dir / "power_transformer.joblib")
    logger.info("Power transformer saved")
