"""One-session, close-bound paper scoring for short NSE histories.

This is an opt-in scoring view. No original provider history, entry evidence,
outcome, frozen model or archived registration is written by this module.
"""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd


SOURCE = 'NSE_FINAL_SHORT_HISTORY_SCORING_ONLY'
# 63 returns need 64 price observations. Longer features stay missing when
# the required observations (127/200/253) do not exist.
MIN_BARS = 64
PRICE_TOL = .011


def clock(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError('Unproven source clock')
    return t.tz_convert('UTC')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def hash_ok(value):
    return bool(re.fullmatch(r'[0-9a-f]{64}', str(value)))


def date_and_close(day):
    day = pd.Timestamp(day).normalize()
    return day, (day.tz_localize('Asia/Kolkata') + pd.Timedelta(hours=15, minutes=30)).tz_convert('UTC')


def official_row(frame, day, symbol, isin):
    d = frame.loc[frame['isin'].eq(isin)]
    if len(d) != 1:
        raise ValueError('Missing or ambiguous official ISIN')
    q = d.iloc[0]
    if (q.symbol != symbol or q.series != 'EQ' or pd.Timestamp(q.date) != day or
            q.source_status != 'VALID_POSITIVE_VOLUME_SESSION' or not hash_ok(q.source_sha256) or
            not all(math.isfinite(float(q[c])) and q[c] > 0 for c in ('open','high','low','close','volume')) or
            q.low > min(q.open,q.close) or q.high < max(q.open,q.close)):
        raise ValueError('Unverified ordinary NSE cash-equity session')
    return q


def provider_payload(raw, day):
    result = json.loads(raw)['chart']['result'][0]
    dates = pd.to_datetime(result['timestamp'], unit='s', utc=True).tz_convert('Asia/Kolkata').tz_localize(None).normalize()
    pos = np.flatnonzero(dates == day)
    quote = result['indicators']['quote'][0]
    adj = result['indicators']['adjclose'][0]['adjclose']
    raw_today = {k:quote[k][pos[0]] for k in ('open','high','low','close','volume')} if len(pos) else None
    if raw_today is not None:
        raw_today['adj_close'] = adj[pos[0]]
    # A source-day split, dividend or other provider action is never inferred
    # away. Future-dated provider events cannot support a current recovery.
    for events in result.get('events', {}).values():
        for event in events.values():
            stamp = pd.Timestamp(event['date'], unit='s', tz='UTC').tz_convert('Asia/Kolkata').tz_localize(None).normalize()
            if stamp == day:
                raise ValueError('Provider source-day action requires review')
    return raw_today


def action_clock(actions, day, symbol, isin):
    # Collection emits this envelope only after parsing the NSE catalogue.
    if (actions.get('venue_index') != 'equities' or not hash_ok(actions.get('catalog_sha256')) or
            not str(actions.get('requested_url','')).startswith(tuple('https://www.nseindia.'+domain+'/api/corporates-corporateActions?' for domain in ('com','in'))) or
            not isinstance(actions.get('records'),list) or pd.Timestamp(actions['end']) != day or
            not pd.Timestamp(actions['start']) <= day - pd.Timedelta(days=1)):
        raise ValueError('Missing original NSE action catalogue')
    for event in actions['records']:
        ticker = str(event.get('symbol') or event.get('SYMBOL') or '').strip().upper()
        code = str(event.get('isin') or event.get('ISIN') or '').strip().upper()
        if not ticker and not code:
            raise ValueError('Unidentified NSE action in catalogue')
        if symbol != ticker and isin != code:
            continue
        ex = event.get('exDate') or event.get('exdate') or event.get('ex_date')
        if not ex or pd.Timestamp(ex).normalize() == day:
            raise ValueError('NSE source-day corporate action requires review')
    return clock(actions['retrieved_at_utc'])


def prepare(raw, receipt, prev, official, actions, symbol, isin, asof, observed_at):
    from v12_public_history import parse_chart
    day, close = date_and_close(asof)
    prior, prior_close = date_and_close(day - pd.offsets.BDay(1))
    cap = close + pd.Timedelta(hours=6, minutes=30)
    provider_time = clock(receipt['first_retrieved_utc'])
    if (not close <= provider_time <= min(cap, clock(observed_at)) or
            digest(raw) != receipt.get('sha256')):
        raise ValueError('Provider response late or hash unproven')
    bars, info = parse_chart(raw, symbol, isin, asof, receipt, minimum_bars=MIN_BARS)
    # Keep the narrow case that is unsupported by the normal history parser.
    if len(bars) >= 127:
        raise ValueError('Standard history is handled by the original path')
    q = official_row(official, day, symbol, isin)
    last = official_row(prev, prior, symbol, isin)
    qt, lt, at = clock(q.first_retrieved_utc), clock(last.first_retrieved_utc), action_clock(actions,day,symbol,isin)
    ready = max(provider_time, qt, lt, at)
    if (not close <= qt <= cap or not close <= at <= cap or not prior_close <= lt <= cap or
            ready > clock(observed_at)):
        raise ValueError('Source evidence late or from unfinished session')
    previous = bars.loc[bars.date.eq(prior)]
    if len(previous) != 1:
        raise ValueError('Provider history does not reach the previous weekday session')
    previous = previous.iloc[0]
    fields = ('open','high','low','close')
    if (any(abs(float(previous[c])-float(last[c])) > PRICE_TOL for c in fields) or previous.volume != last.volume or
            abs(previous.adj_close / previous.close - 1) > 1e-5):
        raise ValueError('Previous session exchange or adjustment conflict')
    raw_today = provider_payload(raw, day)
    today = bars.loc[bars.date.eq(day)]
    if len(today) == 1:
        t = today.iloc[0]
        if (any(abs(float(t[c])-float(q[c])) > PRICE_TOL for c in fields) or t.volume != q.volume or
                abs(t.adj_close / t.close - 1) > 1e-5):
            raise ValueError('Completed provider bar conflicts with NSE')
        case = 'SHORT_SOURCE_DAY_FULLY_MATCHED'
    elif len(today) == 0 and raw_today and raw_today['close'] is None and raw_today['adj_close'] is None:
        # Explicitly unfinished bar: use exchange final OHLCV only when the
        # overlapping prices agree and interim volume cannot exceed the final.
        for c in ('open','high','low'):
            if raw_today[c] is None or not np.isfinite(raw_today[c]) or abs(float(raw_today[c])-float(q[c])) > PRICE_TOL:
                raise ValueError('Incomplete provider prices conflict with NSE')
        v = raw_today['volume']
        if v is None or not np.isfinite(v) or not 0 < v <= q.volume:
            raise ValueError('Incomplete provider volume conflicts with NSE')
        extra = {**{k:q[k] for k in (*fields,'volume')},
                 'date':day,'symbol':symbol,'isin':isin,'source_sha256':receipt['sha256'],'adj_close':q.close}
        bars = pd.concat([bars,pd.DataFrame([extra])],ignore_index=True)
        case = 'UNFINISHED_PROVIDER_BAR_REPLACED_BY_OFFICIAL_FINAL'
    else:
        raise ValueError('Missing or contradictory current provider payload')
    proof = {'source_asof':asof,'symbol':symbol,'isin':isin,'status':case,
             'provider_sha256':receipt['sha256'],'provider_first_retrieved_utc':provider_time.isoformat(),
             'nse_sha256':q.source_sha256,'nse_first_retrieved_utc':qt.isoformat(),
             'prior_nse_sha256':last.source_sha256,'prior_nse_first_retrieved_utc':lt.isoformat(),
             'nse_action_catalogue_sha256':actions['catalog_sha256'],'nse_action_catalogue_utc':at.isoformat(),
             'ready_utc':ready.isoformat(),'provider_valid_bars':info['valid_bars'],
             'action_interval_certified':False,'entry_or_outcome_certified':False}
    return bars, proof


def directory(root,asof):
    return Path(root)/'sources'/asof/'short_history_scoring'


def write(root,asof,bars,proof):
    folder = directory(root,asof)
    folder.mkdir(exist_ok=True,parents=True)
    name = proof['isin']+'_'+proof['provider_sha256']
    p = folder/(name+'.parquet')
    if not p.exists():
        temporary = p.with_suffix('.parquet.tmp')
        bars.to_parquet(temporary,index=False)
        temporary.replace(p)
    proof = {**proof,'bars_sha256':digest(p.read_bytes())}
    p = folder/(name+'.json')
    if not p.exists():
        t = p.with_suffix('.json.tmp')
        t.write_text(json.dumps(proof,sort_keys=True))
        t.replace(p)


def candidates(root,asof,blocked,official):
    day,close = date_and_close(asof)
    by_id={}
    local=directory(root,asof)
    public=directory(Path(root).parent/'v13_short_history_public',asof)
    for p in sorted([*local.glob('*.json'),*public.glob('*.json')]):
        try:
            raw = p.read_bytes()
            j = json.loads(raw)
            key=(j['isin'],j['symbol'])
            if key in blocked or j['source_asof'] != asof:continue
            q = official_row(official,day,j['symbol'],j['isin'])
            if q.source_sha256 != j['nse_sha256']:continue
            ready = clock(j['ready_utc'])
            if not close <= ready <= close+pd.Timedelta(hours=6,minutes=30):continue
            b = p.with_suffix('.parquet').read_bytes()
            if digest(b) != j['bars_sha256']:continue
            import io
            frame = pd.read_parquet(io.BytesIO(b))
            if set(frame['isin']) != {j['isin']} or set(frame.symbol) != {j['symbol']}:continue
            if p.parent==public:
                from v13_short_history_capture import market
                packed={}
                for name in ('current.zip','previous.zip','actions.json.raw','equity.csv'):
                    body=(public/name).read_bytes()
                    receipt=json.loads((public/(name+'.receipt')).read_text())
                    if digest(body)!=receipt['sha256']:raise ValueError('Original public input changed')
                    packed[name]=(body,receipt)
                primary,orig=packed['current.zip'];older,prev=packed['previous.zip'];actions,notice=packed['actions.json.raw']
                if orig['sha256']!=q.source_sha256 or packed['equity.csv'][1]['sha256']!=j['nse_master_sha256']:continue
                start=(day-pd.Timedelta(days=28)).date().isoformat(); prevday=str((day-pd.offsets.BDay(1)).date())
                actual,proof=prepare(p.with_suffix('.raw').read_bytes(),
                    {'sha256':j['provider_sha256'],'first_retrieved_utc':j['provider_first_retrieved_utc']},
                    market(prevday,older,prev),market(asof,primary,orig),
                    {'records':json.loads(actions),'venue_index':'equities','start':start,'end':asof,
                     'catalog_sha256':notice['sha256'],'requested_url':notice['requested_url'],
                     'retrieved_at_utc':notice['first_retrieved_utc']},j['symbol'],j['isin'],asof,pd.Timestamp.now(tz='UTC'))
                if any(j[k]!=v for k,v in proof.items() if k!='ready_utc') or not frame.equals(actual):continue
                if ready!=max(clock(proof['ready_utc']),clock(packed['equity.csv'][1]['first_retrieved_utc'])):continue
            by_id.setdefault(key,[]).append((frame,j,digest(raw)))
        except (KeyError,ValueError,TypeError,OSError):
            continue
    # Multiple different captured histories require review, not arbitrary
    # selection. Raw hashes can differ solely due to response metadata.
    for alternatives in by_id.values():
        base=alternatives[0][0].drop(columns='source_sha256')
        if all(base.equals(frame.drop(columns='source_sha256')) for frame,_,_ in alternatives):
            yield min(alternatives,key=lambda x:clock(x[1]['ready_utc']))
