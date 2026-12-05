import json, urllib.request, urllib.parse, time, sys
DOIS = ["10.1214/22-AOS2244","10.1080/01621459.2018.1554485","10.1093/biomet/asaa027","10.1109/TKDE.2022.3159580","10.1109/ICDM50108.2020.00135",
"10.1016/0734-189X(86)90223-9","10.1016/0734-189X(87)90043-0","10.2307/3002019","10.1109/TCOM.1967.1089532","10.1002/9781119115151",
"10.1007/s10618-015-0444-8","10.1145/2594473.2594476","10.1109/CVPR.2019.00982","10.1007/b13794","10.1007/b106715","10.1201/9780429246593",
"10.1080/03610929708831995","10.2113/gsecongeo.58.8.1246","10.1007/978-1-4612-4946-7","10.1214/10-AOS839","10.1214/10-AOS817","10.1109/TKDE.2021.3118815"]
TITLES = ["AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2", "DINOv2: Learning Robust Visual Features without Supervision", "ADBench: Anomaly Detection Benchmark"]
out = {}
for d in DOIS:
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request("https://api.crossref.org/works/" + urllib.parse.quote(d), headers={"User-Agent": "refcheck/1.0"}), timeout=30))["message"]
        out[d] = dict(title=(r.get("title") or [""])[0], container=(r.get("container-title") or [""])[0], year=(r.get("issued", {}).get("date-parts") or [[None]])[0][0],
                      vol=r.get("volume"), issue=r.get("issue"), page=r.get("page"), authors=[[a.get("family"), a.get("given")] for a in r.get("author", [])], publisher=r.get("publisher"))
    except Exception as e:
        out[d] = dict(error=str(e))
    print(d, out[d].get("title", out[d].get("error")), out[d].get("year"), out[d].get("container"), out[d].get("vol"), out[d].get("page"))
    time.sleep(0.3)
for t in TITLES:
    q = "https://api.crossref.org/works?rows=3&query.bibliographic=" + urllib.parse.quote(t)
    r = json.load(urllib.request.urlopen(urllib.request.Request(q, headers={"User-Agent": "refcheck/1.0"}), timeout=30))["message"]["items"]
    for it in r:
        print("  Q:", t[:30], "->", it.get("DOI"), (it.get("title") or [""])[0][:90], (it.get("container-title") or [""])[0][:60], it.get("issued", {}).get("date-parts"))
json.dump(out, open("refs_crossref_dmkd.json", "w"), indent=1)
