from openmed_ml.train import make_synthetic_patient_data, train_and_log


def test_synthetic_data_is_deterministic():
    x1, y1 = make_synthetic_patient_data(100, 7)
    x2, y2 = make_synthetic_patient_data(100, 7)
    assert (x1 == x2).all()
    assert (y1 == y2).all()
    assert x1.shape == (100, 5)


def test_training_logs_metrics(tmp_path):
    result = train_and_log(300, 42, tmp_path.as_uri())
    assert 0.5 <= result.roc_auc <= 1.0
    assert 0.5 <= result.accuracy <= 1.0
