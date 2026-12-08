import urllib.request, json, csv, sys

SYMBOL = sys.argv[1] if len(sys.argv) > 1 else "QQQ"
RANGE = sys.argv[2] if len(sys.argv) > 2 else "2y"
INTERVAL = sys.argv[3] if len(sys.argv) > 3 else "1d"

url = f"https://query1.finance.yahoo.com/v8/finance/chart/{SYMBOL}?range={RANGE}&interval={INTERVAL}&events=div,splits"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=30) as r:
    data = json.loads(r.read().decode())

res = data["chart"]["result"][0]
ts = res["timestamp"]
quote = res["indicators"]["quote"][0]
adjclose = res["indicators"].get("adjclose", [{}])[0].get("adjclose")

rows = []
for i, t in enumerate(ts):
    o, h, l, c, v = quote["open"][i], quote["high"][i], quote["low"][i], quote["close"][i], quote["volume"][i]
    if o is None or h is None or l is None or c is None:
        continue
    ac = adjclose[i] if adjclose else c
    rows.append([t, o, h, l, c, v, ac])

out = f"/home/geronimo/Projects/regime-classifier/data/{SYMBOL}_{INTERVAL}_{RANGE}.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["timestamp","open","high","low","close","volume","adjclose"])
    w.writerows(rows)

print(f"Wrote {len(rows)} rows to {out}")
