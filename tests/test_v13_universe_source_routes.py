"""Official master mirror fallback must retain validation and old accepted state."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from unittest import TestCase
from tempfile import TemporaryDirectory

import v13_collection as mod


HEADER = b"SYMBOL,NAME OF COMPANY,SERIES,DATE OF LISTING,ISIN NUMBER\n"
MAIN = HEADER + b"RELIANCE,Reliance Industries,EQ,29-Nov-1995,INE002A01018\n"
SME = HEADER + b"DEMO,Demo NSE SME,SM,01-Dec-2026,INE009A01021\n"
BAD = b"<!doctype html>\n<html>\nbody containing,more fields\n"
DAY = "2026-12-04"
SME_MIRROR = mod.NSE_SME_MASTER.replace("nseindia.com/", "nseindia.in/")


def use(responses):
    asks = []
    class Store:
        def __init__(self,root):
            self.root = root
        def get(self,url):
            asks.append((url,self.root))
            raw = responses[url]
            return raw, {"sha256":hashlib.sha256(raw).hexdigest(),
                         "first_retrieved_utc":"2026-12-04T12:00:00Z"}
    return asks, patch.object(mod, "Store", Store), patch.object(mod.time, "sleep")


class UniverseSourceRoutesTest(TestCase):
    def test_bad_sme_response_uses_official_mirror(self):
        asks,store,no_sleep=use({mod.NSE_MASTER:MAIN,mod.NSE_SME_MASTER:BAD,SME_MIRROR:SME})
        with TemporaryDirectory() as tmp,store,no_sleep:
            root=Path(tmp)
            out=mod.universe(root,DAY)
            a=json.loads((root/"evidence"/"universe_source_audit.json").read_text())
        self.assertEqual(list(out.nse_current_symbol),["RELIANCE","DEMO"])
        self.assertEqual([url for url,_ in asks],[mod.NSE_MASTER,mod.NSE_SME_MASTER,SME_MIRROR])
        self.assertEqual(a["attempts"][1]["status"],"REJECTED")
        self.assertEqual(a["attempts"][2]["url"],SME_MIRROR)
        self.assertEqual(a["attempts"][2]["canonical_url"],mod.NSE_SME_MASTER)
        self.assertFalse(a["identity_checks_relaxed"])
        self.assertFalse(a["previous_universe_used_as_current"])

    def check_rejected(self, mirror):
        asks,store,no_sleep=use({mod.NSE_MASTER:MAIN,mod.NSE_SME_MASTER:BAD,SME_MIRROR:mirror})
        with TemporaryDirectory() as tmp,store,no_sleep:
            root=Path(tmp)
            before=root/"universe.parquet"
            before.write_bytes(b"prior frozen universe")
            with self.assertRaises(ValueError):
                mod.universe(root,DAY)
            self.assertEqual(before.read_bytes(),b"prior frozen universe")
            a=json.loads((root/"evidence"/"universe_source_audit.json").read_text())
        self.assertEqual([url for url,_ in asks][-3:],[mod.NSE_SME_MASTER,SME_MIRROR,mod.NSE_SME_MASTER])
        self.assertEqual(len({str(path) for _,path in asks[-3:]}),3)
        self.assertEqual(a["status"],"INVALID_MASTER")

    def test_both_malformed_preserve_previous(self):
        self.check_rejected(BAD)

    def test_invalid_isin_preserves_previous(self):
        self.check_rejected(SME.replace(b"INE009A01021",b"NOT_AN_ISIN"))
