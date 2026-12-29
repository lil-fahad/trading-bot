import sys, types
import market_replay.__main__ as m, market_replay.liquid as L, market_replay.costs as C
orig=m.build_liquid
def spy(plan, chains, raw, stock, ranks, split, log):
    import pandas as pd
    print("OUT dtypes", raw.dtypes.value_counts().to_dict(), "ranks shape", ranks.shape, "notna last", int(ranks.iloc[-1].notna().sum()))
    for _,d,x in plan[::12]:
        r=ranks.loc[d]; names=list(r.nsmallest(50).index); le=int((r<=50).sum())
        t=chains(d); e=chains(x); have=set(t.act_symbol)
        c=t[t.act_symbol.isin(names)].copy(); p=m.clean_chain(c) if hasattr(m,'clean_chain') else L.clean_chain(c); q=L.pick_candidates(p,d)
        e=L.clean_chain(e[e.act_symbol.isin(names)].copy()); tr=set(zip(e.act_symbol,e.expiration))
        print("OUT",d.date(),"rank<=50",le,"in chain",sum(n in have for n in names),"rows",len(c),"picked",len(q),"tracked",sum(k in tr for k in zip(q.act_symbol,q.expiration)),"| days open",sorted((p.expiration-d).dt.days.unique())[:8],"| days exit",sorted((e.expiration-x).dt.days.unique())[:8], names[:12])
    out=orig(plan,chains,raw,stock,ranks,split,log); print("OUT counts",dict(out[1])); return out
m.build_liquid=spy
m.main(sys.argv[1:])
