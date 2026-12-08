import re
import time
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
import pandas as pd

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}

def get_recent_weekend_dates():
    today = datetime.now()
    dates = []
    for i in range(1, 8):
        d = today - timedelta(days=i)
        if d.weekday() in (5, 6):  # 5:土曜, 6:日曜
            dates.append(d.strftime("%Y%m%d"))
    return sorted(dates)

def get_main_race_ids(kaisai_date):
    url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={kaisai_date}"
    res = requests.get(url, headers=HEADERS, timeout=10)
    res.encoding = "UTF-8"
    soup = BeautifulSoup(res.text, "html.parser")
    race_ids = []
    for a in soup.select("a[href*='race_id=']"):
        m = re.search(r"race_id=(\d{12})", a.get("href", ""))
        if m:
            rid = m.group(1)
            r_num = int(rid[-2:])
            if r_num >= 9 and rid not in race_ids:
                race_ids.append(rid)
    return sorted(race_ids)

def parse_race_result(race_id):
    url = f"https://race.netkeiba.com/race/result.html?race_id={race_id}"
    res = requests.get(url, headers=HEADERS, timeout=10)
    res.encoding = "UTF-8"
    soup = BeautifulSoup(res.text, "html.parser")

    title_el = soup.select_one(".RaceName")
    race_name = title_el.get_text(strip=True) if title_el else ""
    data01 = soup.select_one(".RaceData01")
    course_info = data01.get_text(" ", strip=True) if data01 else ""

    pci = None
    lap_tds = soup.select(".Race_HaronTime tr:nth-of-type(3) td")
    if len(lap_tds) >= 6:
        try:
            laps = [float(td.get_text(strip=True)) for td in lap_tds if td.get_text(strip=True)]
            if len(laps) >= 6:
                f3 = sum(laps[:3])
                l3 = sum(laps[-3:])
                pci = round((l3 / f3) * 50, 1)
        except ValueError:
            pass

    rows = []
    for tr in soup.select("#All_Result_Table tbody tr"):
        tds = tr.select("td")
        if len(tds) < 13:
            continue
        rank_txt = tds[0].get_text(strip=True)
        if not rank_txt.isdigit():
            continue
        rank = int(rank_txt)
        waku = tds[1].get_text(strip=True)
        umaban = tds[2].get_text(strip=True)
        bamei = tds[3].get_text(strip=True)
        time_str = tds[7].get_text(strip=True)
        margin = tds[8].get_text(strip=True)
        pop = tds[9].get_text(strip=True)
        odds = tds[10].get_text(strip=True)
        l3f = tds[11].get_text(strip=True)
        corners = tds[12].get_text(strip=True)

        rows.append({
            "race_id": race_id,
            "race_name": race_name,
            "course": course_info,
            "pci": pci,
            "rank": rank,
            "waku": int(waku) if waku.isdigit() else 0,
            "umaban": int(umaban) if umaban.isdigit() else 0,
            "bamei": bamei,
            "pop": int(pop) if pop.isdigit() else 99,
            "odds": float(odds) if re.match(r"^\d+(\.\d+)?$", odds) else 0.0,
            "time": time_str,
            "margin": margin,
            "l3f": float(l3f) if re.match(r"^\d+(\.\d+)?$", l3f) else 99.9,
            "corners": corners,
        })
    return pd.DataFrame(rows)

place_map = {'01':'札幌','02':'函館','03':'福島','04':'新潟','05':'東京','06':'中山','07':'中京','08':'京都','09':'阪神','10':'小倉'}
target_dates = get_recent_weekend_dates()
print(f"=== 対象開催日: {target_dates} ===\n")

all_dfs = []
for dt in target_dates:
    rids = get_main_race_ids(dt)
    print(f"[{dt}] 対象レース数(9R〜12R): {len(rids)}件 取得中...")
    for rid in rids:
        df_r = parse_race_result(rid)
        if not df_r.empty:
            all_dfs.append(df_r)
        time.sleep(1.0)

if all_dfs:
    full_df = pd.concat(all_dfs, ignore_index=True)
    out_csv = f"review_{target_dates[-1]}.csv"
    full_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"\n=== 【回顧レポート（全{full_df['race_id'].nunique()}レース） / {out_csv} に保存完了】 ===\n")
    for rid, grp in full_df.groupby("race_id"):
        pl = place_map.get(rid[4:6], rid[4:6])
        rn = int(rid[-2:])
        rname = grp["race_name"].iloc[0]
        pci = grp["pci"].iloc[0]
        pace_lbl = "スロー後傾" if (pci and pci >= 54) else ("ハイ前傾" if (pci and pci <= 47) else "平均ペース")

        grp = grp.copy()
        grp["l3f_rank"] = grp["l3f"].rank(method="min")

        def flag_row(r):
            flags = []
            c_list = [int(x) for x in r["corners"].split("-") if x.isdigit()]
            last_c = c_list[-1] if c_list else 0
            if r["rank"] <= 3 and r["odds"] >= 15.0:
                flags.append("★穴好走")
            if pci and pci >= 54 and last_c >= 9 and r["l3f_rank"] <= 2 and r["rank"] <= 6:
                flags.append("★展開逆行差し")
            if pci and pci <= 47 and last_c <= 3 and r["rank"] <= 5:
                flags.append("★激流先行粘り")
            return " ".join(flags)

        grp["memo"] = grp.apply(flag_row, axis=1)
        print(f"■ {pl}{rn}R {rname} | PCI:{pci} ({pace_lbl})")
        show_df = grp[(grp["rank"] <= 5) | (grp["memo"] != "")][
            ["rank", "waku", "umaban", "bamei", "pop", "odds", "margin", "l3f", "corners", "memo"]
        ]
        print(show_df.to_string(index=False))
        print("-" * 75)
else:
    print("対象日のレース結果が取得できませんでした。")
