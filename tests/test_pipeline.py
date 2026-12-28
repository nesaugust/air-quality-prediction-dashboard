import joblib
import pytest

from air_quality.data import FEATURES, TARGET, load_clean, load_raw, validate
from train_model import MODEL_PATH


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_dataset_passes_every_check(raw):
    failed = [name for name, ok in validate(raw).items() if not ok]
    assert failed == []


def test_validation_catches_duplicates_and_negatives(raw):
    bad = raw.head(48).copy()
    bad.loc[1, "Timestamp"] = bad.loc[0, "Timestamp"]
    bad.loc[2, "PM10_ug_m3"] = -5
    checks = validate(bad)
    assert not checks["one row per city and hour"]
    assert not checks["pollutant readings are not negative"]


def test_fields_derived_from_the_target_are_not_inputs():
    assert not {"European_AQI", "Hazardous_Event", TARGET} & set(FEATURES)


def test_saved_model_uses_the_shared_features():
    df = load_clean().sample(200, random_state=0)
    model = joblib.load(MODEL_PATH)
    assert list(model.feature_names_in_) == FEATURES
    assert (model.predict(df[FEATURES]) >= 0).all()
