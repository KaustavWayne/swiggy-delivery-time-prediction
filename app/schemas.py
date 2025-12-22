from pydantic import BaseModel

class DeliveryRequest(BaseModel):
    # Numerical
    age: float
    ratings: float
    pickup_time_minutes: float
    distance: float

    # Ordinal / numerical
    vehicle_condition: int
    multiple_deliveries: int
    is_weekend: int

    # Nominal categorical
    weather: str
    traffic: str
    type_of_order: str
    type_of_vehicle: str
    festival: str
    city_type: str
    order_time_of_day: str
    distance_type: str


class DeliveryResponse(BaseModel):
    delivery_time_minutes: float
