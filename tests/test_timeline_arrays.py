"""Check the timeline optimization against FastAPI, including its fallback types."""

from datetime import datetime, timezone
from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch

from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from diyrl.gb10.timeline import _encode_row


class TimelineEncodingTests(TestCase):
    def test_wire_bytes_and_cost(self):
        row = dict(
            tokens=[10, 12] * 32_768,
            full_loss_mask=[0, 1] * 32_768,
            full_logprobs=[0.0, -0.1473456789123] * 32_768,
            full_versions=["-1", "v"] * 32_768,
            label={
                "timestamp": datetime(2026, 12, 30, tzinfo=timezone.utc),
                "weight": Decimal("0.25"),
            },
            tools=[{"unicode": "from café ☕", "_sa_hidden": 1}],
            messages=[{"content": "a\nb"}],
        )
        expected = JSONResponse(jsonable_encoder(row)).body

        def watcher(obj, **kwargs):
            if isinstance(obj, list):
                self.assertLess(len(obj), 64)
            return jsonable_encoder(obj, **kwargs)

        saved = row.copy()
        with patch("fastapi.encoders.jsonable_encoder", side_effect=watcher):
            result = _encode_row(row)
        self.assertEqual(row, saved)
        for field in ("tokens", "full_logprobs", "full_loss_mask", "full_versions"):
            self.assertIs(result[field], row[field])
        self.assertEqual(expected, JSONResponse(result).body)

    def test_fast_path_is_only_for_the_four_known_arrays(self):
        row = {"tokens": [1], "label": [42], "extra_info": {"nested": ["x"]}}
        result = _encode_row(row)
        self.assertEqual(result, row)
        self.assertIsNot(result["label"], row["label"])
        self.assertIsNot(result["extra_info"]["nested"], row["extra_info"]["nested"])

    def test_fallbacks(self):
        for row in (
            dict(
                tokens=[0, Decimal("1234")],
                full_versions=None,
                full_loss_mask=[True, False],
            ),
            dict(full_logprobs={"layout": [Decimal(".4")]}, label={"ok": b"ok"}),
            dict(
                tokens=[], full_logprobs=[-0.125, 0, None], full_versions=("v1", "v2")
            ),
            dict(
                tokens=[2],
                full_loss_mask=[0.0, 1.0],
                full_versions=[{"_sa_key": 1, "k": "v"}],
            ),
        ):
            with self.subTest(keys=list(row)):
                self.assertEqual(
                    JSONResponse(jsonable_encoder(row)).body,
                    JSONResponse(_encode_row(row)).body,
                )

    def test_nonfinite_floats_are_still_rejected(self):
        for v in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ValueError):
                JSONResponse(_encode_row(dict(full_logprobs=[v])))
