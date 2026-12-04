"""Capture a public adjusted NSE file before the prospective cutoff.

No token or private account is used. Original bytes and the immutable public
publisher revision are retained together with the actual retrieval clock.
"""
from datetime import datetime,timezone
from pathlib import Path
from urllib.request import Request,urlopen
from zoneinfo import ZoneInfo
import hashlib,json,sys,time
from v13_breadth_primary import retain, late_reference, window
from v13_capture_routes import fetch_routes, publisher_validator

import pandas as pd

API='https://huggingface.co/api/datasets/tejhq/indian-markets/tree/main/prices_adjusted?recursive=false&expand=true'
BASE='https://huggingface.co/datasets/tejhq/indian-markets/resolve/'
MAX_BYTES=60_000_000
NSE_ACTIONS='https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={day}&to_date={day}'


def get(url,limit):
    with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0 V13-public-research/1.0','Accept':'application/json,text/html,*/*'}),timeout=18) as r:
        raw=r.read(limit+1)
    if not raw or len(raw)>limit:raise ValueError('Empty or oversized public dataset response')
    return raw


def capture(asof,folder,*,fetch=None,clock=None,attempts=None):
    fetch=get if fetch is None else fetch
    clock=(lambda:datetime.now(timezone.utc)) if clock is None else clock
    attempts=[] if attempts is None else attempts
    folder=Path(folder)
    _, deadline=window(asof)
    def pull(stage,url,limit,validator):
        return fetch_routes(stage,url,limit,fetch,validate=validator,attempts=attempts,
                            clock=clock,deadline=deadline)
    def require_list(raw):
        if not isinstance(json.loads(raw),list):
            raise ValueError("Expected a JSON list")
    # Preserve the timely exchange original even when later dependencies fail.
    nse_raw,primary=retain(asof,folder/'partial_primary',fetch,clock=clock,attempts=attempts)
    name='prices_adjusted/nse_'+asof[:4]+'.parquet'
    tree=json.loads(pull('adjusted_revision_metadata',API,2_000_000,require_list)[0])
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
    raw, route, stamp=pull('adjusted_price_bytes',url,MAX_BYTES,publisher_validator(matches[0]))
    captured=stamp.isoformat()
    temp=folder/'nse_adjusted.parquet.tmp';temp.write_bytes(raw)
    # Date-only scan, before the bytes are made eligible for the worker.
    dates=pd.read_parquet(temp,columns=['date'])['date']
    dates=pd.to_datetime(dates)
    adjusted_through=pd.Timestamp(dates.max()).normalize()
    if adjusted_through>pd.Timestamp(asof) or adjusted_through < pd.Timestamp(asof)-pd.Timedelta(days=10):
        temp.unlink(missing_ok=True);raise ValueError('Public adjusted file is future-dated or too stale')
    digest=hashlib.sha256(raw).hexdigest()
    receipt={'source_asof':asof,'source_url':url,'retrieved_url':route,'publisher_revision':revision,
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
        old_raw, old_route, old_stamp=pull('preceding_year_price_bytes',old_url,MAX_BYTES,publisher_validator(old_matches[0]))
        old_path=folder/'nse_adjusted_previous.parquet';old_path.write_bytes(old_raw)
        receipt['previous_year']={'year':previous_year,'source_url':old_url,'retrieved_url':old_route,'publisher_revision':old_revision,
          'publisher_commit_utc':old_commit['date'],'first_retrieved_utc':old_stamp.isoformat(),
          'sha256':hashlib.sha256(old_raw).hexdigest(),'bytes':len(old_raw)}
    (folder/'nse_source_session.zip').write_bytes(nse_raw)
    receipt['nse_original']={k:primary[k] for k in
        ('source_url','first_retrieved_utc','sha256','bytes')}
    receipt['nse_original']['retrieved_url']=primary.get('retrieved_url',primary['source_url'])
    from v13_breadth_fallback import NSE_CALENDAR_URL

    def check_calendar(raw):
        calendar=json.loads(raw)
        if not isinstance(calendar,dict) or not isinstance(calendar.get('CM'),list):
            raise ValueError("Unexpected exchange calendar schema")
        holidays=[pd.to_datetime(r['tradingDate'],format='%d-%b-%Y') for r in calendar['CM']]
        if int(asof[:4]) not in {x.year for x in holidays}:
            raise ValueError("Exchange calendar omits source year")

    def save_exchange(stage,filename,url,limit,validator):
        original, route, stamp=pull(stage,url,limit,validator)
        (folder/filename).write_bytes(original)
        receipt[stage]={'source_url':url,'retrieved_url':route,'first_retrieved_utc':stamp.isoformat(),
                        'sha256':hashlib.sha256(original).hexdigest(),'bytes':len(original)}
        return original

    save_exchange('nse_calendar','nse_holiday_calendar.json',NSE_CALENDAR_URL,2_000_000,check_calendar)
    action_day=pd.Timestamp(asof).strftime('%d-%m-%Y')
    actions_url=NSE_ACTIONS.format(day=action_day)
    actions_raw=save_exchange('nse_corporate_actions','nse_corporate_actions.json',actions_url,5_000_000,require_list)
    receipt['nse_corporate_actions'].update(rows=len(json.loads(actions_raw)),no_action_interval_certified=False)
    receipt['failed_routes']=attempts[-30:]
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
    attempts=[]
    last_error='Outside the post-close capture window'
    if pd.Timestamp.now(tz='Asia/Kolkata')<start:
        last_error='Exchange session has not closed'
    while start<=pd.Timestamp.now(tz='Asia/Kolkata')<end:
        try:
            receipt=capture(asof,folder,attempts=attempts)
            print(json.dumps({'status':'CAPTURED','source_asof':asof,'sha256':receipt['sha256'],'first_retrieved_utc':receipt['first_retrieved_utc']}),flush=True)
            return 0
        except Exception as exc:
            last_error=type(exc).__name__+': '+str(exc)[:200]
            print(json.dumps({'status':'NOT_YET_AVAILABLE','source_asof':asof,'reason':last_error}),flush=True)
            remaining=(end-pd.Timestamp.now(tz='Asia/Kolkata')).total_seconds()
            if remaining<=0:break
            time.sleep(min(120,remaining))
    folder.mkdir(exist_ok=True)
    (folder/'unavailable.json').write_text(json.dumps({'source_asof':asof,'status':'NO_TIMELY_PUBLIC_SNAPSHOT','reason':last_error,'failed_routes':attempts[-30:],'checked_at_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
    print('No timely public adjusted snapshot; existing collection remains unchanged.',flush=True)
    return 0


if __name__=='__main__':
    if sys.argv[1:]==['--late-nse-reference']:
        obj=late_reference(Path('v13_late_nse_reference'),get)
        print(json.dumps({'scope':obj['scope'],'source_asof':obj['source_asof'],'rows':obj['nse_rows']}))
    elif sys.argv[1:]:
        sys.exit('Unknown command')
    else:
        sys.exit(main())
