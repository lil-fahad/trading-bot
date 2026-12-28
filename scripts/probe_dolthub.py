import sys,time; sys.path.insert(0,'.')
from market_replay.dolt import DoltClient, DataError
c=DoltClient('/tmp/dc',attempts=2)
def q(db,s):
    t=time.time()
    try: r=c.query(db,s); print(f'--- {time.time()-t:.1f}s rows={len(r)}',s); [print(x) for x in r[:45]]
    except DataError as e: print(f'--- {time.time()-t:.1f}s ERR',e)
q('options',"SELECT date,count(*) n FROM option_chain WHERE date>='2026-12-01' GROUP BY date")
q('options',"SELECT count(distinct act_symbol) s,count(*) n FROM option_chain WHERE date='2026-12-18'")
for d in ('2026-12-01','2026-12-02','2026-12-18'): q('options',f"SELECT expiration,count(*) n,min(strike) lo,max(strike) hi FROM option_chain WHERE date='{d}' AND act_symbol='SPY' GROUP BY expiration")
for s in ('SPY','NVDA'): q('options',f"SELECT min(date) a,max(date) b,count(distinct date) d,count(*) n FROM option_chain WHERE act_symbol='{s}' AND date>='2019-01-01'")
q('options',"SELECT strike,call_put,bid,ask,delta,vol FROM option_chain WHERE date='2026-12-18' AND act_symbol='NVDA' ORDER BY expiration,strike")
q('options',"SELECT date,expiration,strike,call_put,bid,ask,delta FROM option_chain WHERE act_symbol='NVDA' AND date='2026-12-18' ORDER BY expiration,strike LIMIT 5000")
q('options',"SELECT count(distinct act_symbol) s,count(*) n FROM option_chain WHERE date='2022-06-15'")
q('stocks',"SELECT count(*) n,min(date) a,max(date) b FROM ohlcv WHERE act_symbol='NVDA'")
q('stocks',"show tables"); q('stocks',"SELECT * FROM split ORDER BY ex_date DESC LIMIT 5"); q('earnings',"show tables")
