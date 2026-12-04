def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: test needs the GPU")
    config.addinivalue_line("markers", "slow: slow test (downloads or long runs)")
