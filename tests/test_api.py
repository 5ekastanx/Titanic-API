import pytest
from fastapi.testclient import TestClient

from app.main import app

GOOD = {"age": 30, "sibsp": 0, "parch": 0, "fare": 10.0,
        "pclass": 3, "sex": "male", "embarked": "S"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_ok(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["survival_probability"] <= 1.0
    assert body["survived"] == (body["survival_probability"] >= 0.5)


def test_missing_age_and_embarked_ok(client):
    data = {**GOOD, "age": None, "embarked": None}
    assert client.post("/predict", json=data).status_code == 200


def test_bad_sex_422(client):
    assert client.post("/predict", json={**GOOD, "sex": "x"}).status_code == 422


def test_bad_pclass_422(client):
    assert client.post("/predict", json={**GOOD, "pclass": 5}).status_code == 422


def test_missing_field_422(client):
    data = {k: v for k, v in GOOD.items() if k != "fare"}
    assert client.post("/predict", json=data).status_code == 422


def test_batch_ok(client):
    data = {"passengers": [GOOD, {**GOOD, "sex": "female"}]}
    r = client.post("/predict/batch", json=data)
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_batch_empty_422(client):
    r = client.post("/predict/batch", json={"passengers": []})
    assert r.status_code == 422


def test_batch_too_many_422(client):
    r = client.post("/predict/batch", json={"passengers": [GOOD] * 101})
    assert r.status_code == 422


def test_batch_matches_single(client):
    single = client.post("/predict", json=GOOD).json()["survival_probability"]
    batch = client.post("/predict/batch", json={"passengers": [GOOD, GOOD]}).json()
    assert batch[0]["survival_probability"] == single


def test_woman_first_class_beats_man_third_class(client):
    woman = {"age": 29, "sibsp": 0, "parch": 0, "fare": 80.0,
             "pclass": 1, "sex": "female", "embarked": "S"}
    man = {"age": 25, "sibsp": 0, "parch": 0, "fare": 8.0,
           "pclass": 3, "sex": "male", "embarked": "S"}
    p_woman = client.post("/predict", json=woman).json()["survival_probability"]
    p_man = client.post("/predict", json=man).json()["survival_probability"]
    assert p_woman > p_man
