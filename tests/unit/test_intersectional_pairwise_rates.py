"""``intersectional_disparity_analysis`` returns the per-pair rate matrices.

The heatmap of positive-prediction rates per pair of attributes (sex x race,
...) was computed by each caller from the raw columns. The library returns it
now, on the rows the analysis kept, with a cell below the size floor as None
(not measured), never 0.0.
"""

import numpy as np
import pandas as pd

from vfairness import intersectional_disparity_analysis


def _frame():
    rows = []
    # sex x race, with known rates per cell; F x B is a small cell (n=6).
    cells = {("F", "A"): (40, 30), ("F", "B"): (6, 1), ("M", "A"): (40, 20), ("M", "B"): (40, 10)}
    for (sex, race), (n, positives) in cells.items():
        for i in range(n):
            rows.append({"sex": sex, "race": race, "y_pred": int(i < positives)})
    df = pd.DataFrame(rows)
    df["y_true"] = df["y_pred"]
    return df


def test_pairwise_rates_match_the_cells():
    df = _frame()
    result = intersectional_disparity_analysis(
        df["y_true"].to_numpy(),
        df["y_pred"].to_numpy(),
        (df["sex"] + "_" + df["race"]).to_numpy(),
        single_attributes={"sex": df["sex"].to_numpy(), "race": df["race"].to_numpy()},
        min_group_size=30,
    )
    pairs = result["pairwise_rates"]
    assert len(pairs) == 1
    pair = pairs[0]
    assert (pair["x_attr"], pair["y_attr"]) == ("sex", "race")
    assert pair["matrix"]["A"]["F"] == 30 / 40
    assert pair["matrix"]["A"]["M"] == 20 / 40
    assert pair["matrix"]["B"]["M"] == 10 / 40
    # Below the floor: not measured, never a drawn zero; its n is kept.
    assert pair["matrix"]["B"]["F"] is None
    assert pair["counts"]["B"]["F"] == 6
    assert pair["n_cells_below_floor"] == 1
    assert pair["min_group_size"] == 30


def test_no_pairs_without_two_single_attributes():
    df = _frame()
    result = intersectional_disparity_analysis(
        df["y_true"].to_numpy(),
        df["y_pred"].to_numpy(),
        (df["sex"] + "_" + df["race"]).to_numpy(),
        single_attributes={"sex": df["sex"].to_numpy()},
    )
    assert result["pairwise_rates"] == []


def test_pairwise_rates_use_the_rows_the_analysis_kept():
    df = _frame()
    y_pred = df["y_pred"].to_numpy().astype(float)
    y_pred[0] = np.nan  # one row is dropped by missing-value handling
    result = intersectional_disparity_analysis(
        df["y_true"].to_numpy(),
        y_pred,
        (df["sex"] + "_" + df["race"]).to_numpy(),
        single_attributes={"sex": df["sex"].to_numpy(), "race": df["race"].to_numpy()},
        min_group_size=30,
    )
    pair = result["pairwise_rates"][0]
    # Row 0 is F x A and a positive: 39 rows remain, 29 of them positive.
    assert pair["counts"]["A"]["F"] == 39
    assert pair["matrix"]["A"]["F"] == 29 / 39
