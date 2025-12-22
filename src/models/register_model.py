import mlflow
import dagshub
import logging
from mlflow.tracking import MlflowClient

logger = logging.getLogger("register_model")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
logger.addHandler(handler)

dagshub.init(
    repo_owner="KaustavWayne",
    repo_name="swiggy-delivery-time-prediction",
    mlflow=True
)

mlflow.set_tracking_uri(
    "https://dagshub.com/KaustavWayne/swiggy-delivery-time-prediction.mlflow"
)

if __name__ == "__main__":

    client = MlflowClient()

    model_name = "delivery_time_predictor"

    logger.info(f"Promoting latest version of {model_name} to STAGING")

    latest_versions = client.get_latest_versions(
        name=model_name,
        stages=["None"]
    )

    if not latest_versions:
        raise RuntimeError("No model version found to promote")

    version = latest_versions[0].version

    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Staging",
        archive_existing_versions=True
    )

    logger.info(
        f"Model {model_name} version {version} promoted to STAGING"
    )
