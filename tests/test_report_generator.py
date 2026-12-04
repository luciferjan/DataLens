import pandas as pd

from modules import data_loader as dl
from modules import ml_engine as ml
from modules import report_generator as rg


def test_pdf_without_models_omits_ml():
    df = dl.load_sample(dl.SAMPLE_DATASETS[1])
    pdf = rg.build_pdf({"filename": "iris.csv", "original": df, "working": df, "history": [], "models": [], "ml_results": {}})
    assert pdf.startswith(b"%PDF") and len(pdf) > 5000


def test_excel_and_models_frame():
    assert rg.to_excel_bytes(pd.DataFrame({"a": ["x\x01y"]}))[:2] == b"PK"
    assert rg.models_to_frame([]).empty
