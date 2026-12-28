"""Regression tests for hypnograms consumed by batch.calc_elapsed_sleep."""
from types import ModuleType
from unittest.mock import patch

import pandas as pd
import pytest

# Only spindle analysis needs these optional plotting and signal modules.
with patch.dict("sys.modules", {name: ModuleType(name) for name in ("nrem", "sleepyplot")}):
    from sleepylyze.batch import calc_elapsed_sleep


@pytest.mark.parametrize("delimiter", [",", "\t"], ids=["export_hypstats", "tab"])
def test_elapsed_sleep_reads_both_hypnogram_formats(tmp_path, delimiter):
    # Four non-sleep epochs delay the first two-hour boundary by two minutes.
    times = pd.date_range("2000-01-01 21:00", periods=964, freq="30s")
    scores = pd.Series([0.0, 6.0, 0.0, 6.0] + [2.0] * 960, index=times)
    hyp = tmp_path / "synthetic_Hypnogram.txt"
    scores.to_csv(hyp, sep=delimiter, header=False)

    samples = times[0] + pd.to_timedelta([12, 121, 130, 250, 370], unit="min")
    eeg = pd.DataFrame([1, 2, 3, 4, 5], index=samples,
                       columns=pd.MultiIndex.from_tuples([("C3", "Raw")]))
    eeg.to_csv(tmp_path / "synthetic_s2_samples.csv")

    blocks = calc_elapsed_sleep("synthetic", str(hyp), str(tmp_path), None, export=False)

    assert [list(block.dropna().index) for block in blocks] == [
        list(samples[:2]), [samples[2]], [samples[3]], [samples[4]],
    ]
    assert blocks[-1].index[-1] == samples[-1] + pd.Timedelta(milliseconds=1)
    assert blocks[-1].iloc[-1].isna().all()
