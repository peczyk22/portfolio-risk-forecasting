"""Offline provenance regression tests, including the actual analysis entry point."""
import hashlib
import json
import sys
import pandas as pd
import pytest
from portfolio_risk.data import load_verified_prices, TICKERS, START, END
import exchange_calendars as xcals
from portfolio_risk.__main__ import main


@pytest.fixture
def raw_dataset(tmp_path):
    folder = tmp_path / "data/raw"
    folder.mkdir(parents=True)
    dates = xcals.get_calendar("XNYS", start=START, end=END).sessions
    dates = dates[(dates >= START) & (dates < END)]
    path = folder / "etf_prices.csv"
    pd.DataFrame(100., index=dates, columns=TICKERS).to_csv(path, index_label="Date")
    metadata = folder / "etf_prices.metadata.json"
    metadata.write_text(json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    return tmp_path, path, metadata


def test_matching_provenance_loads(raw_dataset):
    root, _, _ = raw_dataset
    prices, quality = load_verified_prices(root)
    assert list(prices.columns) == TICKERS
    assert quality["missing_sessions"] == []


def test_changed_csv_is_rejected(raw_dataset):
    root, path, _ = raw_dataset
    path.write_bytes(path.read_bytes().replace(b"100.0", b"101.0", 1))
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_verified_prices(root)


@pytest.mark.parametrize("contents", [None, "{broken", "{}", '[]', '{"sha256": "bad"}'])
def test_missing_or_invalid_metadata_rejected(raw_dataset, contents):
    root, _, metadata = raw_dataset
    if contents is None:
        metadata.unlink()
    else:
        metadata.write_text(contents)
    with pytest.raises(ValueError, match="provenance"):
        load_verified_prices(root)


def test_analysis_rejects_tampering_before_writing_outputs(raw_dataset, monkeypatch, capsys):
    root, path, _ = raw_dataset
    path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setattr(sys, "argv", ["portfolio_risk", "analyse", "--root", str(root)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "checksum mismatch" in capsys.readouterr().err
    assert not (root / "data/processed").exists()
    assert not (root / "reports").exists()
