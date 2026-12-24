import pytest

from bulbula import config as cfg


def _has(path) -> bool:
    return path.exists()


needs_data = pytest.mark.skipif(not _has(cfg.RAW / "nifty50.csv"), reason="run `bulbula fetch` first")
needs_model = pytest.mark.skipif(not _has(cfg.ARTIFACTS / "model.joblib"), reason="run `bulbula train` first")
