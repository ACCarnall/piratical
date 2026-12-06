def pytest_configure(config):
    config.addinivalue_line(
        "markers", "uses_detector_prediction: runs the detector prediction "
        "(looks up reference files in CRDS)")
