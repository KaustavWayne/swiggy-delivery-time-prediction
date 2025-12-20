######## DATA CLEANING #########
import numpy as np
import pandas as pd
from pathlib import Path
import logging

# create logger
logger = logging.getLogger("data_cleaning")
logger.setLevel(logging.INFO)

# console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# add handler to logger
logger.addHandler(handler)

# create a fomratter
formatter = logging.Formatter(fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# add formatter to handler
handler.setFormatter(formatter)

columns_to_drop =  ['rider_id',
                    'restaurant_latitude',
                    'restaurant_longitude',
                    'delivery_latitude',
                    'delivery_longitude',
                    'order_date',
                    "order_time_hour",
                    "order_day",
                    "city_name",
                    "order_day_of_week",
                    "order_month"]

def load_data(data_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(data_path)
    
    except FileNotFoundError:
        logger.error("The file to load does not exist")
    
    return df

def change_column_names(data: pd.DataFrame):

    data.columns = data.columns.str.lower()

    rename_map = {
        "delivery_person_id": "rider_id",
        "delivery_person_age": "age",
        "delivery_person_ratings": "ratings",
        "delivery_location_latitude": "delivery_latitude",
        "delivery_location_longitude": "delivery_longitude",
        "time_orderd": "order_time",
        "time_order_picked": "order_picked_time",
        "weatherconditions": "weather",
        "road_traffic_density": "traffic",
        "city": "city_type",
        "time_taken(min)": "time_taken"
    }

    data.rename(columns=rename_map, inplace=True)
    return data

def data_cleaning(data: pd.DataFrame):

    # -----------------------------------
    # 0. IDENTIFY ROWS TO DROP
    # -----------------------------------
    # minors
    minors_data = data.loc[data['age'].astype(float) < 18]
    minor_index = minors_data.index.tolist()

    # ratings = 6
    six_star_data = data.loc[data['ratings'] == "6"]
    six_star_index = six_star_data.index.tolist()

    # -----------------------------------
    # 1. DROP UNWANTED COLUMNS + ROWS
    # -----------------------------------
    data = data.drop(columns="id")
    data = data.drop(index=minor_index)
    data = data.drop(index=six_star_index)

    # -----------------------------------
    # 2. FIX GENERIC NaN STRINGS
    # -----------------------------------
    data = data.replace("NaN ", np.nan)

    # -----------------------------------
    # 3. CREATE new column: city_name
    # -----------------------------------
    data["city_name"] = data["rider_id"].str.split("RES").str.get(0)

    # -----------------------------------
    # 4. NUMERIC COLUMNS
    # -----------------------------------
    data["age"] = data["age"].astype(float)
    data["ratings"] = data["ratings"].astype(float)
    data["multiple_deliveries"] = data["multiple_deliveries"].astype(float)

    # -----------------------------------
    # 5. LOCATION COLUMNS → ABS VALUES
    # -----------------------------------
    data["restaurant_latitude"] = data["restaurant_latitude"].abs()
    data["restaurant_longitude"] = data["restaurant_longitude"].abs()
    data["delivery_latitude"] = data["delivery_latitude"].abs()
    data["delivery_longitude"] = data["delivery_longitude"].abs()

    # -----------------------------------
    # 6. ORDER DATE PROCESSING
    # -----------------------------------
    data["order_date"] = pd.to_datetime(data["order_date"], dayfirst=True)
    data["order_day"] = data["order_date"].dt.day
    data["order_month"] = data["order_date"].dt.month
    data["order_day_of_week"] = data["order_date"].dt.day_name().str.lower()
    data["is_weekend"] = data["order_date"].dt.day_name().isin(["Saturday", "Sunday"]).astype(int)

    # -----------------------------------
    # 7. TIME COLUMNS CLEANING
    # -----------------------------------
    data["order_time"] = pd.to_datetime(data["order_time"], format="mixed")
    data["order_picked_time"] = pd.to_datetime(data["order_picked_time"], format="mixed")

    # pickup time in minutes
    data["pickup_time_minutes"] = (data["order_picked_time"] - data["order_time"]).dt.seconds / 60

    # hour of the day
    data["order_time_hour"] = data["order_time"].dt.hour

    # time of day (vector function)
    data["order_time_of_day"] = time_of_day(data["order_time_hour"])

    # -----------------------------------
    # 8. CATEGORICAL COLUMN CLEANING
    # -----------------------------------

    # weather
    data["weather"] = data["weather"].str.replace("conditions ", "", regex=False).str.lower().replace("nan", np.nan)


    # traffic
    data["traffic"] = data["traffic"].str.rstrip().str.lower()

    # order type
    data["type_of_order"] = data["type_of_order"].str.rstrip().str.lower()

    # vehicle type
    data["type_of_vehicle"] = data["type_of_vehicle"].str.rstrip().str.lower()

    # festival
    data["festival"] = data["festival"].str.rstrip().str.lower()

    # city type
    data["city_type"] = data["city_type"].str.rstrip().str.lower()

    # -----------------------------------
    # 9. CLEAN TARGET COLUMN
    # -----------------------------------
    data["time_taken"] = data["time_taken"].str.replace("(min) ", "", regex=False).astype(int)

    # -----------------------------------
    # 10. DROP TEMPORARY TIME COLUMNS
    # -----------------------------------
    data = data.drop(columns=["order_time", "order_picked_time"])

    return data

def clean_lat_long(data, threshold=1):

    # Define the location columns (same as functional code)
    location_columns = [
        'restaurant_latitude',
        'restaurant_longitude',
        'delivery_latitude',
        'delivery_longitude'
    ]

    # Replace values < threshold with NaN
    for col in location_columns:
        data.loc[data[col] < threshold, col] = np.nan

    return data

def extract_datetime_features(ser):
    date_col = pd.to_datetime(ser, dayfirst=True)

    df_new = pd.DataFrame({
        "day": date_col.dt.day,
        "month": date_col.dt.month,
        "year": date_col.dt.year,
        "day_of_week": date_col.dt.day_name(),
        "is_weekend": date_col.dt.day_name().isin(["Saturday", "Sunday"]).astype(int)
    })

    return df_new

def time_of_day(ser):
    return pd.cut(
        ser,
        bins=[0,6,12,17,20,24],
        labels=["after_midnight","morning","afternoon","evening","night"],
        right=True
    )

def calculate_haversine_distance(df):

    # Exact column list used in functional code
    location_columns = [
        'restaurant_latitude',
        'restaurant_longitude',
        'delivery_latitude',
        'delivery_longitude'
    ]

    # Extract values
    lat1 = df[location_columns[0]]
    lon1 = df[location_columns[1]]
    lat2 = df[location_columns[2]]
    lon2 = df[location_columns[3]]

    # Convert degrees → radians
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )

    c = 2 * np.arcsin(np.sqrt(a))
    distance = 6371 * c  # radius of earth in km

    # assign column in 1 line (normal pandas)
    df["distance"] = distance

    return df

def create_distance_type(data: pd.DataFrame):

    data["distance_type"] = pd.cut(
        data["distance"],
        bins=[0, 5, 10, 15, 25],
        right=False,
        labels=["short", "medium", "long", "very_long"]
    )

    return data

def drop_columns(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    df = data.drop(columns=columns)
    return df

def perform_data_cleaning(data: pd.DataFrame, saved_data_path: Path) -> None:
    
    cleaned_data = (
        data
        .pipe(change_column_names)
        .pipe(data_cleaning)
        .pipe(clean_lat_long)
        .pipe(calculate_haversine_distance)
        .pipe(create_distance_type)
        .pipe(drop_columns,columns=columns_to_drop)
    )
    
    # save the data
    cleaned_data.to_csv(saved_data_path,index=False)

# if __name__ == "__main__":
#     # root path
#     root_path = Path(__file__).parent.parent.parent
#     # data save directory
#     cleaned_data_save_dir = root_path / "data" / "cleaned"
#     # make directory if not exits
#     cleaned_data_save_dir.mkdir(exist_ok=True,parents=True)
#     # cleaned data file name
#     cleaned_data_filename = "swiggy_cleaned.csv"
#     # data save path
#     cleaned_data_save_path = cleaned_data_save_dir / cleaned_data_filename
#     # data load path
#     data_load_path = root_path / "data" / "raw" / "swiggy.csv"
    
#     # load the data
#     df = load_data(data_load_path)
#     logger.info("Data read successfully")
    
#     # clean the data and save
#     perform_data_cleaning(data=df, saved_data_path=cleaned_data_save_path)
#     logger.info("Data cleaned and saved")

if __name__ == "__main__":
    # root path
    root_path = Path.cwd()
    # data save directory
    cleaned_data_save_dir = root_path / "data" / "cleaned"
    # make directory if not exits
    cleaned_data_save_dir.mkdir(exist_ok=True, parents=True)
    # cleaned data file name
    cleaned_data_save_path = cleaned_data_save_dir / "swiggy_cleaned.csv"
    # data save path
    data_load_path = root_path / "data" / "raw" / "swiggy.csv"

    # data load path
    df = load_data(data_load_path)
    logger.info("Data read successfully")

    # clean the data and save
    perform_data_cleaning(df, cleaned_data_save_path)
    logger.info("Data cleaned and saved")
