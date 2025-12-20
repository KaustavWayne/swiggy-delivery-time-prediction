import pandas as pd
import logging
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, OrdinalEncoder
from sklearn import set_config
import joblib

# sklearn output as pandas
set_config(transform_output="pandas")

# ---------------------------
# Columns
# ---------------------------
num_cols = ["age", "ratings", "pickup_time_minutes", "distance"]

nominal_cat_cols = [
    "weather",
    "type_of_order",
    "type_of_vehicle",
    "festival",
    "city_type",
    "is_weekend",
    "order_time_of_day"
]

ordinal_cat_cols = ["traffic", "distance_type"]

target_col = "time_taken"

traffic_order = ["low", "medium", "high", "jam"]
distance_type_order = ["short", "medium", "long", "very_long"]

# ---------------------------
# Logger
# ---------------------------
logger = logging.getLogger("data_preprocessing")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
logger.addHandler(handler)

# ---------------------------
# Helpers
# ---------------------------
def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def drop_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    logger.info(f"Before dropna: {df.shape}")
    df = df.dropna()
    logger.info(f"After dropna: {df.shape}")
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), num_cols),
            ("nominal", OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False
            ), nominal_cat_cols),
            ("ordinal", OrdinalEncoder(
                categories=[traffic_order, distance_type_order],
                encoded_missing_value=-999,
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ), ordinal_cat_cols)
        ],
        remainder="passthrough",
        n_jobs=-1,
        verbose_feature_names_out=False
    )


def split_X_y(df: pd.DataFrame):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def join_X_y(X: pd.DataFrame, y: pd.Series):
    return X.join(y)


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":

    root = Path.cwd()

    train_path = root / "data" / "interim" / "train.csv"
    test_path = root / "data" / "interim" / "test.csv"

    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_out = processed_dir / "train_processed.csv"
    test_out = processed_dir / "test_processed.csv"

    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    preprocessor_path = model_dir / "preprocessor.joblib"

    # load data
    train_df = drop_missing_values(load_data(train_path))
    test_df = drop_missing_values(load_data(test_path))

    # split X / y
    X_train, y_train = split_X_y(train_df)
    X_test, y_test = split_X_y(test_df)

    # build & fit preprocessor on TRAIN ONLY
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    logger.info("Preprocessor fitted on training data")

    # transform
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # join back y
    train_processed = join_X_y(X_train_trans, y_train)
    test_processed = join_X_y(X_test_trans, y_test)

    # save processed data
    train_processed.to_csv(train_out, index=False)
    test_processed.to_csv(test_out, index=False)

    logger.info("Processed train & test data saved")

    # save preprocessor
    joblib.dump(preprocessor, preprocessor_path)
    logger.info("Preprocessor saved")
