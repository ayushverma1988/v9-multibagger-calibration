import json
import tempfile
import unittest
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from zipfile import ZipFile

from v13_breadth_primary import late_reference, late_source_urls, read_primary, retain


def archive(day):
    f = BytesIO()
    with ZipFile(f, 'w') as z:
        z.writestr('session.csv',
                   'TradDt,BizDt,Sgmt,Src,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol\n'
                   f'{day},{day},CM,NSE,INE000A01010,TEST,EQ,10,11,9,10,50\n')
    return f.getvalue()


def http(url, code):
    return HTTPError(url, code, str(code), None, None)


class LateNseFailover(unittest.TestCase):
    target = '2026-12-11'
    now = datetime(2026, 12, 12, 8, 11, tzinfo=timezone.utc)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.routes = late_source_urls(self.target)

    def capture(self, fetch):
        return late_reference(self.path, fetch, clock=lambda: self.now)

    def test_reported_403_recovers_same_date_with_actual_route(self):
        def fetch(url, limit):
            if url == self.routes[0]:
                raise http(url, 403)
            self.assertEqual(url, self.routes[1])
            return archive(self.target)
        receipt = self.capture(fetch)
        self.assertEqual(receipt['retrieved_url'], self.routes[1])
        self.assertEqual(receipt['first_retrieved_utc'], self.now.isoformat())
        self.assertEqual(receipt['failed_source_attempts'][0]['reason'], 'HTTP_403')
        self.assertEqual(receipt['scope'], 'NSE_LATE_REFERENCE_ONLY')
        self.assertFalse(receipt['adjusted_prices_or_forecast_certified'])
        self.assertFalse(receipt['entry_or_outcome_certified'])
        self.assertFalse((self.path/'unavailable.json').exists())
        with self.assertRaises(ValueError):
            read_primary(self.target, self.path, clock=lambda: self.now)

    def test_403_plus_404_is_outage_not_permission_to_use_prior_day(self):
        seen = []
        def fetch(url, limit):
            seen.append(url)
            raise http(url, 403 if url == self.routes[0] else 404)
        receipt = self.capture(fetch)
        self.assertEqual(seen, list(self.routes))
        self.assertEqual(receipt['reason'], 'SAME_DAY_NSE_ROUTES_UNAVAILABLE')
        self.assertEqual(json.loads((self.path/'unavailable.json').read_text()), receipt)
        self.assertFalse((self.path/'primary.json').exists())
        self.assertFalse((self.path/'nse.zip').exists())

    def test_both_routes_missing_permits_prior_session(self):
        seen = []
        earlier = late_source_urls('2026-12-10')[0]
        def fetch(url, limit):
            seen.append(url)
            if url != earlier:
                raise http(url, 410)
            return archive('2026-12-10')
        self.assertEqual(self.capture(fetch)['source_asof'], '2026-12-10')
        self.assertEqual(seen, [*self.routes, earlier])

    def test_stale_archive_and_timeout_leave_diagnostics_only(self):
        def fetch(url, limit):
            if url == self.routes[0]:
                return archive('2026-12-10')
            raise TimeoutError()
        receipt = self.capture(fetch)
        self.assertEqual([r['reason'] for r in receipt['attempts']],
                         ['INVALID_EXCHANGE_RESPONSE', 'TimeoutError'])
        self.assertFalse((self.path/'primary.json').exists())

    def test_unexpected_storage_error_is_not_hidden(self):
        existing = self.path/'primary.json'
        existing.write_text('existing evidence')
        with self.assertRaisesRegex(ValueError, 'Refusing to replace'):
            self.capture(lambda url, limit: archive(self.target))
        self.assertEqual(existing.read_text(), 'existing evidence')

    def test_timely_receipt_keeps_original_contract(self):
        close = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
        clock = lambda: close
        raw, receipt = retain(self.target, self.path,
                              lambda url, limit: archive(self.target), clock=clock)
        self.assertEqual(receipt['source_url'], self.routes[0])
        self.assertNotIn('retrieved_url', receipt)
        self.assertEqual(read_primary(self.target, self.path, clock=clock), (raw, receipt))


if __name__ == '__main__':
    unittest.main()
