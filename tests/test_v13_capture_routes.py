"""Offline tests: fixtures and clocks here are synthetic, not source receipts."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from urllib.error import HTTPError
from zipfile import ZipFile
import json
import tempfile
import unittest

import pandas as pd

from v13_breadth_capture import API, BASE, capture
from v13_breadth_fallback import NSE_ACTIONS, NSE_CALENDAR_URL, validate_receipt
from v13_breadth_primary import url
from v13_capture_routes import permitted_routes

DAY = "2026-09-17"
AFTER_CLOSE = datetime(2026, 9, 17, 15, tzinfo=timezone.utc)
REV = "a" * 40
ADJUSTED = BASE + REV + "/prices_adjusted/nse_2026.parquet?download=true"
ACTIONS = NSE_ACTIONS.format(day="17-09-2026")


class CaptureRoutesTest(unittest.TestCase):
    def setUp(self):
        d = pd.bdate_range("2026-01-01", DAY)
        stream = BytesIO()
        pd.DataFrame({"date": d}).to_parquet(stream)
        prices = stream.getvalue()
        self.prices = prices
        stream = BytesIO()
        with ZipFile(stream, "w") as z:
            z.writestr("bhavcopy.csv", "TradDt,BizDt,Sgmt,Src,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol\n"
            + f"{DAY},{DAY},CM,NSE,INE001A01001,DEMO,EQ,10,11,9,10,2000\n")
        self.bhavcopy = stream.getvalue()
        self.responses = {
            API: json.dumps([{"path": "prices_adjusted/nse_2026.parquet",
                  "lastCommit": {"id": REV, "date": "2026-09-17T13:30:00Z"},
                  "lfs": {"oid": sha256(prices).hexdigest()}, "size": len(prices)}]).encode(),
            permitted_routes(url(DAY))[1]: self.bhavcopy,
            permitted_routes(ADJUSTED)[1]: prices,
            permitted_routes(NSE_CALENDAR_URL)[1]: b'{"CM":[{"tradingDate":"26-Jan-2026"}]}',
            permitted_routes(ACTIONS)[1]: b"[]",
        }
        self.now = AFTER_CLOSE
        self.attempts = []

    def fetch(self, route, _):
        if route not in self.responses:
            raise HTTPError(route, 403, "Forbidden", {}, None)
        return self.responses[route]

    def run_capture(self, folder):
        return capture(DAY, folder, fetch=self.fetch, clock=lambda: self.now, attempts=self.attempts)

    def test_approved_routes_complete_when_all_preferred_transports_fail(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            receipt = self.run_capture(folder)
            self.assertEqual(receipt["retrieved_url"], permitted_routes(ADJUSTED)[1])
            self.assertEqual(receipt["nse_original"]["retrieved_url"], permitted_routes(url(DAY))[1])
            self.assertEqual(receipt["nse_calendar"]["retrieved_url"], permitted_routes(NSE_CALENDAR_URL)[1])
            self.assertEqual(receipt["nse_corporate_actions"]["retrieved_url"], permitted_routes(ACTIONS)[1])
            self.assertFalse(receipt["entry_or_outcome_certified"])
            self.assertFalse(receipt["nse_corporate_actions"]["no_action_interval_certified"])
            self.assertEqual({e["stage"] for e in receipt["failed_routes"]},
                             {"adjusted_price_bytes", "nse_bhavcopy", "nse_calendar", "nse_corporate_actions"})
            self.assertEqual(validate_receipt(receipt, folder/"nse_adjusted.parquet", DAY), pd.Timestamp(AFTER_CLOSE))
            for key in ("nse_original", "nse_calendar", "nse_corporate_actions"):
                receipt[key].pop("retrieved_url")
            receipt.pop("retrieved_url")
            validate_receipt(receipt, folder/"nse_adjusted.parquet", DAY)  # Legacy receipts still load.

    def test_stale_or_changed_mirror_preserves_primary_without_forecast_bundle(self):
        from pathlib import Path
        self.responses[permitted_routes(ADJUSTED)[1]] = self.prices + b"wrong"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "adjusted_price_bytes"):
                self.run_capture(folder)
            self.assertTrue((folder/"partial_primary"/"primary.json").is_file())
            self.assertFalse((folder/"receipt.json").exists())
            self.assertTrue(any(x["reason"] and "publisher hash" in x["reason"] for x in self.attempts))

    def test_unapproved_receipt_route_or_post_cutoff_open_is_rejected(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            receipt = self.run_capture(folder)
            receipt["nse_calendar"]["retrieved_url"] = NSE_CALENDAR_URL.replace("www.nseindia.com","nseindia.com.example.org")
            with self.assertRaisesRegex(ValueError, "Missing timed primary NSE source"):
                validate_receipt(receipt, folder/"nse_adjusted.parquet", DAY)
        self.now += timedelta(hours=2)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Wrong capture window"):
                self.run_capture(Path(tmp))

    def test_late_transfer_is_rejected_even_if_bytes_match(self):
        from pathlib import Path
        original = self.fetch
        def slow(route, limit):
            b = original(route, limit)
            if route == permitted_routes(ADJUSTED)[1]:
                self.now += timedelta(hours=2)
            return b
        self.fetch = slow
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "adjusted_price_bytes"):
                self.run_capture(folder)
            self.assertFalse((folder/"receipt.json").exists())

    def test_actions_failure_never_converts_to_empty_directory(self):
        from pathlib import Path
        del self.responses[permitted_routes(ACTIONS)[1]]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "nse_corporate_actions"):
                self.run_capture(folder)
            self.assertFalse((folder/"receipt.json").exists())
            self.assertFalse((folder/"nse_corporate_actions.json").exists())


if __name__ == "__main__":
    unittest.main()
