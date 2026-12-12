"""Capture a public adjusted NSE file before the prospective cutoff.

No token or private account is used. Original bytes and the immutable public
publisher revision are retained together with the actual retrieval clock.
"""
from datetime import datetime,timezone
from pathlib import Path
from urllib.request import Request,urlopen
from zoneinfo import ZoneInfo
import hashlib,json,sys,time
import io,zipfile
from v13_breadth_primary import read_primary, retain, late_reference

import pandas as pd

API='https://huggingface.co/api/datasets/tejhq/indian-markets/tree/main/prices_adjusted?recursive=false&expand=true'
BASE='https://huggingface.co/datasets/tejhq/indian-markets/resolve/'
MAX_BYTES=60_000_000
NSE_ACTIONS='https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={day}&to_date={day}'


def get(url,limit,*,timeout=45):
    with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0 V13-public-research/1.0','Accept':'application/json,text/html,*/*'}),timeout=timeout) as r:
        raw=r.read(limit+1)
    if not raw or len(raw)>limit:raise ValueError('Empty or oversized public dataset response')
    return raw


def capture(asof,folder):
    name='prices_adjusted/nse_'+asof[:4]+'.parquet'
    tree=json.loads(get(API,2_000_000))
    matches=[x for x in tree if x.get('path')==name]
    if len(matches)!=1:raise ValueError('Public dataset year is unavailable or ambiguous')
    commit=matches[0].get('lastCommit',{})
    revision=str(commit.get('id',''))
    if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):raise ValueError('Invalid immutable source revision')
    published=pd.Timestamp(commit['date'])
    close=pd.Timestamp(asof).tz_localize('Asia/Kolkata')+pd.Timedelta(hours=15,minutes=30)
    ceiling=close.normalize()+pd.Timedelta(hours=22)
    if published.tzinfo is None or published>ceiling:
        raise ValueError('Public adjusted revision is not available before the cutoff')
    url=BASE+revision+'/'+name+'?download=true'
    raw=get(url,MAX_BYTES)
    captured=datetime.now(timezone.utc).isoformat()
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    temp=folder/'nse_adjusted.parquet.tmp';temp.write_bytes(raw)
    # Date-only scan, before the bytes are made eligible for the worker.
    dates=pd.read_parquet(temp,columns=['date'])['date']
    dates=pd.to_datetime(dates)
    adjusted_through=pd.Timestamp(dates.max()).normalize()
    if adjusted_through>pd.Timestamp(asof) or adjusted_through < pd.Timestamp(asof)-pd.Timedelta(days=10):
        temp.unlink(missing_ok=True);raise ValueError('Public adjusted file is future-dated or too stale')
    digest=hashlib.sha256(raw).hexdigest()
    receipt={'source_asof':asof,'source_url':url,'publisher_revision':revision,
      'publisher_commit_utc':published.isoformat(),'first_retrieved_utc':captured,
      'sha256':digest,'bytes':len(raw),'scope':'PUBLIC_ADJUSTED_PRICES_SCORING_ONLY',
      'adjusted_through_asof':str(adjusted_through.date()),
      'source_day_in_public_file':bool(adjusted_through==pd.Timestamp(asof)),
      'entry_or_outcome_certified':False}
    from v13_breadth_fallback import MIN_CURRENT_YEAR_SESSIONS
    if dates.nunique()<MIN_CURRENT_YEAR_SESSIONS:
        previous_year=int(asof[:4])-1
        old_name='prices_adjusted/nse_'+str(previous_year)+'.parquet'
        old_matches=[x for x in tree if x.get('path')==old_name]
        if len(old_matches)!=1:raise ValueError('Preceding-year public dataset unavailable')
        old_commit=old_matches[0].get('lastCommit',{});old_revision=str(old_commit.get('id',''))
        if len(old_revision)!=40 or any(c not in '0123456789abcdef' for c in old_revision):raise ValueError('Invalid preceding-year revision')
        old_url=BASE+old_revision+'/'+old_name+'?download=true'
        old_raw=get(old_url,MAX_BYTES)
        old_path=folder/'nse_adjusted_previous.parquet';old_path.write_bytes(old_raw)
        receipt['previous_year']={'year':previous_year,'source_url':old_url,'publisher_revision':old_revision,
          'publisher_commit_utc':old_commit['date'],'first_retrieved_utc':datetime.now(timezone.utc).isoformat(),
          'sha256':hashlib.sha256(old_raw).hexdigest(),'bytes':len(old_raw)}
    nse_url='https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_'+asof.replace('-','')+'_F_0000.csv.zip'
    # Reuse only a validated, same-session original with its actual capture time.
    primary=read_primary(asof,folder/'partial_primary')
    if primary is None:
        nse_raw=get(nse_url,10_000_000)
        nse_time=datetime.now(timezone.utc).isoformat()
    else:
        nse_raw,primary_receipt=primary
        nse_time=primary_receipt['first_retrieved_utc']
    if not zipfile.is_zipfile(io.BytesIO(nse_raw)):raise ValueError('Current NSE original is not a ZIP')
    with zipfile.ZipFile(io.BytesIO(nse_raw)) as archive:
        if archive.testzip() is not None or not any(n.lower().endswith('.csv') for n in archive.namelist()):
            raise ValueError('Current NSE original archive is invalid')
    (folder/'nse_source_session.zip').write_bytes(nse_raw)
    receipt['nse_original']={'source_url':nse_url,'first_retrieved_utc':nse_time,
      'sha256':hashlib.sha256(nse_raw).hexdigest(),'bytes':len(nse_raw)}
    from v13_breadth_fallback import NSE_CALENDAR_URL
    calendar_raw=get(NSE_CALENDAR_URL,2_000_000)
    calendar=json.loads(calendar_raw)
    if not isinstance(calendar,dict) or not isinstance(calendar.get('CM'),list):raise ValueError('Unexpected primary exchange calendar')
    holidays=[pd.to_datetime(r['tradingDate'],format='%d-%b-%Y') for r in calendar['CM']]
    if int(asof[:4]) not in {x.year for x in holidays}:raise ValueError('Primary exchange calendar lacks the source year')
    (folder/'nse_holiday_calendar.json').write_bytes(calendar_raw)
    receipt['nse_calendar']={'source_url':NSE_CALENDAR_URL,'first_retrieved_utc':datetime.now(timezone.utc).isoformat(),
      'sha256':hashlib.sha256(calendar_raw).hexdigest(),'bytes':len(calendar_raw)}
    action_day=pd.Timestamp(asof).strftime('%d-%m-%Y')
    actions_url=NSE_ACTIONS.format(day=action_day)
    actions_raw=get(actions_url,5_000_000)
    actions=json.loads(actions_raw)
    if not isinstance(actions,list):raise ValueError('Unexpected primary exchange corporate-action directory')
    (folder/'nse_corporate_actions.json').write_bytes(actions_raw)
    receipt['nse_corporate_actions']={'source_url':actions_url,
      'first_retrieved_utc':datetime.now(timezone.utc).isoformat(),
      'sha256':hashlib.sha256(actions_raw).hexdigest(),'bytes':len(actions_raw),
      'rows':len(actions),'no_action_interval_certified':False}
    from v13_breadth_fallback import validate_receipt
    validate_receipt(receipt,temp,asof)
    temp.replace(folder/'nse_adjusted.parquet')
    (folder/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def main():
    folder=Path('v13_public_breadth_snapshot')
    local=datetime.now(ZoneInfo('Asia/Kolkata'))
    asof=local.date().isoformat()
    start=pd.Timestamp(asof).tz_localize('Asia/Kolkata')+pd.Timedelta(hours=15,minutes=30)
    end=pd.Timestamp(asof).tz_localize('Asia/Kolkata')+pd.Timedelta(hours=21,minutes=58)
    # Reserve time to write failure evidence before the 25-minute job limit.
    end=min(end,pd.Timestamp.now(tz='Asia/Kolkata')+pd.Timedelta(minutes=12))
    last_error='Outside the post-close capture window'
    if pd.Timestamp.now(tz='Asia/Kolkata')<start:
        last_error='Exchange session has not closed'
    while start<=pd.Timestamp.now(tz='Asia/Kolkata')<end:
        try:
            retain(asof,folder/'partial_primary',get)
            receipt=capture(asof,folder)
            print(json.dumps({'status':'CAPTURED','source_asof':asof,'sha256':receipt['sha256'],'first_retrieved_utc':receipt['first_retrieved_utc']}),flush=True)
            return 0
        except Exception as exc:
            last_error=type(exc).__name__+': '+str(exc)[:200]
            print(json.dumps({'status':'NOT_YET_AVAILABLE','source_asof':asof,'reason':last_error}),flush=True)
            remaining=(end-pd.Timestamp.now(tz='Asia/Kolkata')).total_seconds()
            if remaining<=0:break
            time.sleep(min(120,remaining))
    folder.mkdir(exist_ok=True)
    (folder/'unavailable.json').write_text(json.dumps({'source_asof':asof,'status':'NO_TIMELY_PUBLIC_SNAPSHOT','reason':last_error,'checked_at_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
    print('No timely public adjusted snapshot; existing collection remains unchanged.',flush=True)
    return 0


if __name__=='__main__':
    if sys.argv[1:]==['--late-nse-reference']:
        obj=late_reference(Path('v13_late_nse_reference'),lambda url,limit:get(url,limit,timeout=12))
        if obj.get('status') == 'NO_LATE_NSE_REFERENCE':
            print(json.dumps(obj), flush=True)
        else:
            print(json.dumps({'scope':obj['scope'],'source_asof':obj['source_asof'],'rows':obj['nse_rows'],
                              'retrieved_url':obj['retrieved_url']}), flush=True)
    elif sys.argv[1:]:
        sys.exit('Unknown command')
    else:
        sys.exit(main())
