"""Free, pre-cutoff alternate capture for recently listed NSE equities."""
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request,urlopen
import zipfile

import pandas as pd
from v13_breadth_primary import rows_in_original,url,window
from v13_short_history_recovery import prepare,write,directory


def retrieve(uri):
    with urlopen(Request(uri,headers={'User-Agent':'Mozilla/5.0','Accept':'*/*'}),timeout=8) as r:
        raw=r.read(10_000_001)
    if not raw or len(raw)>10_000_000:raise ValueError('Missing or oversized public evidence')
    return raw, {'requested_url':uri,'sha256':hashlib.sha256(raw).hexdigest(),
                 'first_retrieved_utc':datetime.now(timezone.utc).isoformat()}


def nse(uri):
    try:return retrieve(uri)
    except HTTPError as exc:
        if exc.code not in (403,404,410,500,502,503,504):raise
        return retrieve(uri.replace('.nseindia.com/','.nseindia.in/',1))


def market(day, raw, receipt):
    rows_in_original(raw,day)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        d=pd.read_csv(z.open(z.namelist()[0]),low_memory=False)
    d=d.loc[d.SctySrs.isin(['EQ','BE','BZ','SM','ST'])].rename(columns={
        'TradDt':'date','ISIN':'isin','TckrSymb':'symbol','SctySrs':'series','OpnPric':'open',
        'HghPric':'high','LwPric':'low','ClsPric':'close','TtlTradgVol':'volume','TtlNbOfTxsExctd':'trades'})
    d['source_status']='VALID_POSITIVE_VOLUME_SESSION'
    d.loc[d[['volume','trades']].min(axis=1).le(0)|d[['volume','trades']].isna().any(axis=1),'source_status']='UNKNOWN'
    d['source_sha256']=receipt['sha256']
    d['first_retrieved_utc']=receipt['first_retrieved_utc']
    return d


def recent_eligible(master,day):
    master.columns=master.columns.str.strip()
    master['listed']=pd.to_datetime(master['DATE OF LISTING'],format='mixed',dayfirst=True,errors='coerce')
    return (master.loc[master['SERIES'].str.strip().eq('EQ') & master.listed.le(day-pd.Timedelta(days=88)) &
                 master.listed.ge(day-pd.Timedelta(days=195)), ['SYMBOL','ISIN NUMBER','listed']]
          .drop_duplicates().sort_values(['listed','SYMBOL'],ascending=[False,True])
          .rename(columns={'SYMBOL':'symbol','ISIN NUMBER':'isin'}))


def capture(root,day):
    d=pd.Timestamp(day); prev=str((d-pd.offsets.BDay(1)).date())
    ts0,ts1=window(day)
    now=lambda:datetime.now(timezone.utc)
    if not ts0<=now()<=ts1:return {'status':'OUTSIDE_CAPTURE_WINDOW'}
    b,official_receipt=nse(url(day)); official=market(day,b,official_receipt)
    old,prior_receipt=nse(url(prev)); prior=market(prev,old,prior_receipt)
    start=d-pd.Timedelta(days=28)
    action_url=f'https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={start:%d-%m-%Y}&to_date={d:%d-%m-%Y}'
    c,cr=nse(action_url);items=json.loads(c)
    if not isinstance(items,list):raise ValueError('NSE actions response was not a row list')
    actions={'records':items,'venue_index':'equities','start':str(start.date()),'end':day,
             'catalog_sha256':cr['sha256'],'requested_url':cr['requested_url'],
             'retrieved_at_utc':cr['first_retrieved_utc']}
    mast,mr=nse('https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv')
    cohort=recent_eligible(pd.read_csv(io.BytesIO(mast),skipinitialspace=True),d)
    folder=directory(root,day);folder.mkdir(parents=True,exist_ok=True)
    for name,data,receipt in (('current.zip',b,official_receipt),('previous.zip',old,prior_receipt),
                              ('actions.json.raw',c,cr),('equity.csv',mast,mr)):
        (folder/name).write_bytes(data)
        (folder/(name+'.receipt')).write_text(json.dumps(receipt,indent=2))
    good=0; fail={}
    lo=int((d-pd.Timedelta(days=190)).tz_localize('Asia/Kolkata').timestamp())
    hi=int((d+pd.Timedelta(days=1)).tz_localize('Asia/Kolkata').timestamp())
    attempted=0
    for row in cohort.head(100).itertuples(index=False):
        if now()>=ts1:break
        s,i=str(row.symbol).strip(),str(row.isin).strip()
        attempted+=1
        provider=f'https://query1.finance.yahoo.com/v8/finance/chart/{quote(s,safe="")}.NS?interval=1d&period1={lo}&period2={hi}&events=div%2Csplits'
        try:
            raw, r=retrieve(provider)
            if pd.Timestamp(mr['first_retrieved_utc'])>ts1:break
            bars,proof=prepare(raw,r,prior,official,actions,s,i,day,now())
            proof.update(nse_master_sha256=mr['sha256'],nse_master_first_retrieved_utc=mr['first_retrieved_utc'],
                         ready_utc=max(pd.Timestamp(proof['ready_utc']),pd.Timestamp(mr['first_retrieved_utc'])).isoformat())
            (folder/(i+'_'+r['sha256']+'.raw')).write_bytes(raw)
            write(root,day,bars,proof);good+=1
        except (ValueError,KeyError,TypeError,OSError) as exc:
            fail[str(exc)[:150]]=fail.get(str(exc)[:150],0)+1
            if isinstance(exc,HTTPError) and exc.code in (401,403,429):break
    return {'status':'CAPTURED' if good else 'NO_QUALIFYING_SHORT_HISTORIES','source_asof':day,
            'recent_nse_listings':len(cohort),'attempted':attempted,'accepted':good,'blocked':fail,
            'forecasts_written':False}


if __name__=='__main__':
    import argparse
    from zoneinfo import ZoneInfo
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    day=datetime.now(ZoneInfo('Asia/Kolkata')).date().isoformat()
    try:r=capture(a.out,day)
    except (OSError,ValueError,KeyError,TypeError) as e:r={'status':'PUBLIC_SOURCE_UNAVAILABLE','reason':str(e)[:180],'source_asof':day}
    print(json.dumps(r,indent=2))
    if r.get('accepted'):
        import os
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:f.write(f'asof={day}\n')
