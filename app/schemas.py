from typing import Literal, Optional
from pydantic import BaseModel, Field


class Passenger(BaseModel):
    age: Optional[float] = Field(None, ge=0, le=120)
    sibsp: int = Field(..., ge=0, le=10)
    parch: int = Field(..., ge=0, le=10)
    fare: float = Field(..., ge=0)
    pclass: Literal[1, 2, 3]
    sex: Literal["male", "female"]
    embarked: Optional[Literal["S", "C", "Q"]] = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"age": 29, "sibsp": 0, "parch": 0, "fare": 80.0,
                 "pclass": 1, "sex": "female", "embarked": "S"}
            ]
        }
    }


class Prediction(BaseModel):
    survival_probability: float
    survived: bool


class BatchRequest(BaseModel):
    passengers: list[Passenger] = Field(..., min_length=1, max_length=100)
