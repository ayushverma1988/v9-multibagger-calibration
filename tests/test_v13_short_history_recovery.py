import hashlib
import json
import unittest

import pandas as pd
from v13_short_history_recovery import prepare,SOURCE
from v13_registration_time import registration_time_gate

ISIN='INE194R01017'
SYMBOL='FREDUN'
DAY='2026-12-15'
CUT='2026-12-15T14:00:00Z'

def bar(day,vol=2000):
    return {'date':pd.Timestamp(day),'isin':ISIN,'symbol':SYMBOL,'series':'EQ','open':100.,
            'close':101.,'high':102.,'low':99.,'volume':vol,'source_status':'VALID_POSITIVE_VOLUME_SESSION',
            'source_sha256':'a'*64,'first_retrieved_utc':day+'T10:34:00Z'}

def fixture(short=True, finished=False):
    dates=pd.bdate_range(end=DAY,periods=81 if short else 140)+pd.Timedelta(hours=4,minutes=30)
    rows={k:[v]*len(dates) for k,v in dict(close=101.,open=100.,high=102.,low=99.,volume=2000,adjclose=101.).items()}
    if not finished:
        rows['adjclose'][-1]=None;rows['close'][-1]=None;rows['volume'][-1]=1990
    adj=rows.pop('adjclose')
    body={'chart':{'result':[{'meta':dict(symbol='FREDUN.NS',exchangeName='NSI',currency='INR',
            instrumentType='EQUITY',exchangeTimezoneName='Asia/Kolkata'),'timestamp':(dates.astype('int64')//10**9).tolist(),
            'indicators':{'quote':[rows],'adjclose':[{'adjclose':adj}]}}]}}
    return body, pd.DataFrame([bar('2026-12-14')]), pd.DataFrame([bar(DAY)]), {
        'venue_index':'equities','catalog_sha256':'c'*64,
        'requested_url':'https://www.nseindia.com/api/corporates-corporateActions?index=equities',
        'records':[],'start':'2026-11-17','end':DAY,'retrieved_at_utc':DAY+'T10:40:00Z'}

def run(body,prev,curr,actions,at='2026-12-15T11:00:00Z',review=CUT):
    raw=json.dumps(body).encode()
    return prepare(raw,{'sha256':hashlib.sha256(raw).hexdigest(),'first_retrieved_utc':at},
                   prev,curr,actions,SYMBOL,ISIN,DAY,review)

class ShortRecovery(unittest.TestCase):
    def test_incomplete_bar_uses_official_volume_only_in_scoring_view(self):
        b,proof=run(*fixture())
        self.assertEqual(len(b),81)
        self.assertEqual(b.iloc[-1].volume,2000)
        self.assertEqual(b.iloc[-1].adj_close,101.)
        self.assertEqual(proof['provider_valid_bars'],80)
        self.assertFalse(proof['entry_or_outcome_certified'])
        self.assertEqual(proof['status'],'UNFINISHED_PROVIDER_BAR_REPLACED_BY_OFFICIAL_FINAL')

    def test_short_complete_and_aligned(self):
        _,proof=run(*fixture(finished=True))
        self.assertEqual(proof['status'],'SHORT_SOURCE_DAY_FULLY_MATCHED')

    def test_mismatched_final_volume_is_not_spliced(self):
        x=list(fixture(finished=True))
        x[2].loc[0,'volume']=3000
        with self.assertRaisesRegex(ValueError,'Completed provider bar conflicts'):
            run(*x)

    def test_missing_one_field_does_not_mask_a_completed_conflict(self):
        x=fixture()
        x[0]['chart']['result'][0]['indicators']['quote'][0]['close'][-1]=105.
        with self.assertRaisesRegex(ValueError,'contradictory current provider'):
            run(*x)

    def test_action_and_earlier_provider_adjustment_block(self):
        x=fixture();x[3]['records']=[{'symbol':SYMBOL,'isin':ISIN,'exDate':'15-Dec-2026'}]
        with self.assertRaisesRegex(ValueError,'corporate action'):
            run(*x)
        x=fixture()
        x[0]['chart']['result'][0]['indicators']['adjclose'][0]['adjclose'][-2]=91.
        with self.assertRaisesRegex(ValueError,'Previous session exchange or adjustment conflict'):
            run(*x)

    def test_prior_identity_series_and_action_clock(self):
        x=fixture();x[1].loc[0,'series']='BE'
        with self.assertRaises(ValueError):run(*x)
        x=fixture();x[3]['retrieved_at_utc']=DAY+'T17:00:00Z'
        with self.assertRaises(ValueError):run(*x,review=DAY+'T18:00:00Z')

    def test_large_history_uses_original_path(self):
        with self.assertRaisesRegex(ValueError,'Standard history'):
            run(*fixture(short=False))

    def test_late_inputs_never_register(self):
        with self.assertRaisesRegex(ValueError,'Provider response late'):
            run(*fixture(),at='2026-12-15T21:23:00Z',review='2026-12-15T21:30:00Z')
        row=dict(date=DAY,information_cutoff_utc=CUT,official_source_sha256='a'*64,
                 official_first_retrieved_utc=DAY+'T11:00:00Z',source_sha256='b'*64,
                 scoring_price_history_source=SOURCE,scoring_fallback_source_sha256='e'*64,
                 scoring_fallback_provider_sha256='b'*64,scoring_fallback_provider_first_retrieved_utc=DAY+'T11:00:00Z',
                 scoring_short_recovery_ready_utc=DAY+'T11:10:00Z',scoring_short_recovery_nse_sha256='a'*64)
        self.assertTrue(registration_time_gate(pd.DataFrame([row]),observed_at=CUT)['passed'])
        row['scoring_short_recovery_ready_utc']=DAY+'T15:00:00Z'
        self.assertFalse(registration_time_gate(pd.DataFrame([row]),observed_at=CUT)['passed'])

if __name__=='__main__':
    unittest.main()
