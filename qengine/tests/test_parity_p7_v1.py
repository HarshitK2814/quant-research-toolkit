"""qengine.run_weights must reproduce P7 v1's backtest to machine precision on 2001-2017 (dev+val)."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

trend = pytest.importorskip("trend")
from trend import data, model  # noqa: E402

from qengine.costs import CostModel  # noqa: E402
from qengine.engine import run_weights  # noqa: E402

P7_DIR = os.environ.get("P7_PROJECT_DIR")
if not P7_DIR:
    pytest.skip("Set P7_PROJECT_DIR to run the optional external P7 parity test", allow_module_level=True)
P7 = Path(P7_DIR)


def test_reproduces_p7_v1_net_and_gross():
    R = model.prepare(pd.read_parquet(P7 / "data/processed/returns.parquet")).loc[:"2017-12-31"]
    inst = data.instrument_table()
    cfg = model.TrendConfig.from_yaml(yaml.safe_load((P7 / "configs/strategy.yaml").read_text()))
    v1 = model.backtest(R, inst, cfg)
    res = run_weights(v1["weights"], R, CostModel.from_instruments(inst), lag=cfg.lag)
    idx = v1["net"].index
    assert np.allclose(res.gross.loc[idx], v1["gross"], atol=1e-12)
    assert np.allclose(res.net.loc[idx], v1["net"], atol=1e-12)
