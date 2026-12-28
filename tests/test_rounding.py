# Copyright (c) 2026 Michael Medek
"""The state message rounds a whole array exactly as it rounds each of its numbers alone."""

import struct

import numpy as np

from skicore.state import r, rounded

# A double's eight bytes, so -0.0 and 0.0 tell apart.
_BITS = "<d"


def test_an_array_rounds_bit_for_bit_as_each_of_its_values_does() -> None:
    rng = np.random.default_rng(0)
    values = np.concatenate(
        (
            rng.uniform(-5000.0, 5000.0, 100_000),
            rng.uniform(-1.0, 1.0, 50_000),
            np.round(rng.uniform(-3000.0, 3000.0, 50_000), 3),  # decimals that look exact, many at a half
            np.round(rng.uniform(-50.0, 50.0, 50_000), 2) + 0.005,
            np.arange(-20_000, 20_000) / 1000.0,
            np.asarray([0.15, 0.25, 0.35, 2.675, 1.005, -0.05, -0.04, 0.0, -0.0, 1e17, 2.0**52 + 0.5]),
        )
    )
    for nd in (0, 1, 2, 3):
        got = [struct.pack(_BITS, x) for x in rounded(a=values, nd=nd)]
        want = [struct.pack(_BITS, r(x=x, nd=nd)) for x in values.tolist()]
        assert got == want, nd
