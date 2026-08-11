import sys
import os
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from etl import transform, extract

def test_strips_html_tags():
    assert transform("Great movie<br /><br />") == "great movie"

def test_lowercases():
    assert transform("AMAZING Movie") == "amazing movie"

def test_strips_punctuation():
    assert transform("Wow!!! 10/10, would watch again.") == "wow 1010 would watch again"

def test_collapses_extra_whitespace():
    assert transform("too   many    spaces") == "too many spaces"

def make_csv(tmp_path):
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({
        "review": ["Great film", "Great film", "Terrible film"],
        "sentiment": ["positive", "positive", "negative"],
    }).to_csv(csv_path, index=False)
    return str(csv_path)

def test_extract_maps_sentiment_to_int(tmp_path):
    df = extract(make_csv(tmp_path))
    assert set(df["sentiment"].unique()) == {0, 1}

def test_extract_drops_duplicates(tmp_path):
    df = extract(make_csv(tmp_path))
    assert len(df) == 2
