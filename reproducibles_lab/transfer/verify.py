"""Re-score saved observations. Python 3.10+, standard library only."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, found {actual}")


def chains(blocks):
    totals = Counter()
    for seed, panels in blocks.items():
        check(set(panels), {f"{layout}_{a}{b}" for layout in ("primary","alternate")
                            for a in (0,1) for b in (0,1)}, seed)
        for name, columns in panels.items():
            layout = name.split("_")[0]
            check(len(columns),8,name)
            check({len(c) for c in columns},{40},name)
            for a,b,x,incoming,y,held,end1,end2 in zip(*columns,strict=True):
                check(x,incoming,"emitted token transfer")
                ok = x==a and y==b and end1==end2=="1"
                totals[layout] += ok
                if layout=="primary" and held=="1":
                    totals["both"] += ok
                    totals["subset"] += 1
    check((totals["primary"],totals["alternate"],totals["both"],totals["subset"]),
          (1854,1870,518,532),"CAP605")
    print("CAP605  strict primary 1854/1920, alternate 1870/1920, both withheld 518/532")


def select(candidates, observations, limit):
    costs = [sum(x!=y for x,y in zip(row,observations,strict=True)) for row in candidates]
    best = min(costs)
    return costs.index(best) if best<=limit and costs.count(best)==1 else -1


def episodes(blocks):
    totals = Counter()
    for seed, group in blocks.items():
        check(len(group),12,seed)
        for kind,candidates,observations,recorded,queries in group:
            check(len(candidates),4,"candidate count")
            check(len(queries),4 if kind=="supported" else 0,kind)
            for i,(obs,decision) in enumerate(zip(observations,recorded,strict=True)):
                check(len(obs),4,"demonstrations")
                choice = select(candidates,obs,1)
                check(choice,decision,"selector replay")
                if kind!="supported":
                    totals[kind] += choice == -1
                    continue
                totals["n"] += 1
                totals["tolerant"] += choice==i
                totals["exact"] += select(candidates,obs,0)==i
                for key,n in zip(("oracle","q1","q0"),queries[i],strict=True):
                    if not 0<=n<=10:
                        raise ValueError("invalid episode count")
                    totals[key]+=n
    check(dict(totals),dict(n=192,tolerant=190,exact=172,oracle=1861,q1=1841,
          q0=1675,ambiguous=48,unsupported=48),"CAP606")
    print("CAP606  programs 190/192 vs exact 172/192, strict queries 1841/1920 vs 1675/1920")
    print("        48/48 ambiguous and 48/48 unsupported rejected")


def routes(data):
    labels=data["scope_labels"]
    check(Counter(labels),Counter({"0":96,"1":88,"2":200}),"CAP625 panel")
    check(len(data["scope_groups"]),384,"group count")
    expected={"S0":[563,943,2120,1455],"S1":[608,970,2124,1511],"S2":[627,983,2156,1539]}
    by_arm={k:Counter() for k in expected}
    cue=Counter()
    for fold in range(4):
        for seed in range(62501,62504):
            for arm,c in by_arm.items():
                pred,rec,spec,loc,identity,joint=data["routes"][f"{fold}_{seed}_{arm}"]
                c["joint"]+=joint
                for y,p in zip(labels,pred,strict=True):
                    if p not in "012":
                        raise ValueError("unknown route")
                    c[y]+=y==p
                    if y=="0" and p=="2":
                        c["false_reject"]+=1
                if arm=="S2":
                    cue.update(dict(recall=rec,specificity=spec,location=loc,identity=identity))
    check(dict(cue),dict(recall=2494,specificity=2112,location=2496,identity=2496),"cue")
    for arm,c in by_arm.items():
        counts=[c[x] for x in ("0","1","2","joint")]
        check(counts,expected[arm],arm)
        print(f"CAP625  {arm}: scope {sum(counts[:3])}/4608, temporal {c['0']}/1152, "
              f"route + program {c['joint']}/2208")
    check(by_arm["S2"]["false_reject"],524,"missed temporal")
    print("        S2 cue recall 2494/2496, valid temporal rejected 524/1152")


def main():
    data=json.loads((ROOT/"evidence.json").read_text())
    for key in ("chains","episodes"):
        check(set(data[key]),set(map(str,range(10500,10512))),key)
    chains(data["chains"])
    episodes(data["episodes"])
    routes(data)


if __name__=="__main__":
    main()
