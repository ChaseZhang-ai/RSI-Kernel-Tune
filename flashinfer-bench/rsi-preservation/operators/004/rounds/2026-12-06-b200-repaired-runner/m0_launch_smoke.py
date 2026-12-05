"""Launch each real card shape and exercise persistent output-slot reuse."""

import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


CARD_ROWS = (
    6, 1, 34, 17, 952, 16, 172, 16294, 12251, 64, 63, 2, 93,
    4, 289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128,
)


def launch(rows, offset=0):
    options = {"device": "cuda", "dtype": torch.float16}
    a = torch.zeros(rows * 2048 + offset, **options)[offset:].view(rows, 2048)
    b = torch.zeros(128 * 2048 + offset, **options)[offset:].view(128, 2048)
    c = torch.empty((rows, 128), **options)
    run(a, b, c)
    torch.cuda.synchronize()


if __name__ == "__main__":
    for rows in CARD_ROWS:
        launch(rows)
    for rows in (34, 93, 289, 952):
        launch(rows, offset=1)
    os.environ["FK_TARGET_SMS"] = "4"
    for rows in (8828, 16294):
        launch(rows)
    print("PROBE PASS max_diff=n/a")
