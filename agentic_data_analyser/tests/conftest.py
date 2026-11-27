import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


@pytest.fixture(scope="session")
def sample_df():
    """The synthetic sales dataset, built in memory (no file needed)."""
    from make_sample_data import build_dataset

    return build_dataset()


@pytest.fixture(scope="session")
def sample_xlsx_bytes(tmp_path_factory, sample_df):
    import pandas as pd

    path = tmp_path_factory.mktemp("data") / "sales_data.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        sample_df.to_excel(w, sheet_name="Sales", index=False)
        pd.DataFrame({"note": ["x"]}).to_excel(w, sheet_name="ReadMe", index=False)
    return path.read_bytes()
