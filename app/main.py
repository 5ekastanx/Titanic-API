from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.model import MODEL_PATH, PREP_PATH, Predictor
from app.schemas import BatchRequest, Passenger, Prediction

THRESHOLD = 0.5


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor(MODEL_PATH, PREP_PATH)
    yield


app = FastAPI(title="Titanic API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(passenger: Passenger, request: Request):
    prob = request.app.state.predictor.predict_proba([passenger.model_dump()])[0]
    return Prediction(
        survival_probability=round(prob, 4),
        survived=prob >= THRESHOLD,
    )


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(body: BatchRequest, request: Request):
    rows = [p.model_dump() for p in body.passengers]
    probs = request.app.state.predictor.predict_proba(rows)
    return [
        Prediction(survival_probability=round(p, 4), survived=p >= THRESHOLD)
        for p in probs
    ]
