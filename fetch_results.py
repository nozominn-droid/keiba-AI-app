import os
import re
import sys
import datetime
import urllib.request
import pandas as pd
import numpy as np

def fetch_race_result(nk_rid, headers):
    url = f"https://race.netkeiba.com/race/result.html?race_id={nk_rid}"
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=12).read()
        enc = "euc-jp" if b"charset=euc-jp" in raw.lower() or b"charset=\"euc-jp\"" in raw.lower() else "utf-8"
        html = raw.decode(enc, errors="ignore")
    except Exception:
        return None

    trs = re.findall(r'<tr[^>]*class="HorseList[^"]*"[^>]*>(.*?)</tr>', html, flags=re.S)
    if not trs:
        return None

    horse_res = {}
    for tr in trs:
        tds = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", x)).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)]
        if len(tds) < 11:
            continue
        rank_s, uma_s, odds_s = tds[0], tds[2], tds[10]
        if not uma_s.isdigit():
            continue
        uma_i = int(uma_s)
        rank_i = int(rank_s) if rank_s.isdigit() else 99
        try:
            odds_f = float(odds_s)
        except Exception:
            odds_f = np.nan
        horse_res[uma_i] = {"actual_rank": rank_i, "actual_odds": odds_f, "place_odds": 0.0}

    if not horse_res:
        return None

    # 複勝払戻の抽出
    m_fuku = re.search(r'<tr[^>]*class="Fukusho"[^>]*>(.*?)</tr>', html, flags=re.S)
    if m_fuku:
        f_tds = re.findall(r"<td[^>]*>(.*?)</td>", m_fuku.group(1), flags=re.S)
        if len(f_tds) >= 2:
            umas = [int(x) for x in re.findall(r"\d+", re.sub(r"<[^>]+>", " ", f_tds[0]))]
            pays = [int(x.replace(",", "")) for x in re.findall(r"[\d,]+", re.sub(r"<[^>]+>", " ", f_tds[1])) if int(x.replace(",", "")) >= 100]
            for u_i, p_yen in zip(umas, pays):
                if u_i in horse_res:
                    horse_res[u_i]["place_odds"] = round(p_yen / 100.0, 2)

    # ワイド払戻の抽出 ("05-09:4.5|08-09:11.2" 形式)
    wide_segs = []
    m_wide = re.search(r'<tr[^>]*class="Wide"[^>]*>(.*?)</tr>', html, flags=re.S)
    if m_wide:
        w_tds = re.findall(r"<td[^>]*>(.*?)</td>", m_wide.group(1), flags=re.S)
        if len(w_tds) >= 2:
            pairs_txt = re.sub(r"<[^>]+>", " ", w_tds[0])
            pays_txt = re.sub(r"<[^>]+>", " ", w_tds[1])
            pair_nums = [int(x) for x in re.findall(r"\d+", pairs_txt)]
            pay_yens = [int(x.replace(",", "")) for x in re.findall(r"[\d,]+", pays_txt) if int(x.replace(",", "")) >= 100]
            for idx_p in range(min(len(pair_nums) // 2, len(pay_yens))):
                a, b = pair_nums[idx_p * 2], pair_nums[idx_p * 2 + 1]
                pk = f"{min(a, b):02d}-{max(a, b):02d}"
                wide_segs.append(f"{pk}:{round(pay_yens[idx_p] / 100.0, 2)}")

    return {"horses": horse_res, "wide_payouts": "|".join(wide_segs)}

def main():
    if not os.path.exists("weekend_features.csv"):
        print("weekend_features.csv が見つかりません")
        return

    wf = pd.read_csv("weekend_features.csv", dtype={"race_id": str})
    wf["ymd"] = wf["year"].astype(str) + wf["month_day"].astype(str).str.zfill(4)

    if len(sys.argv) > 1:
        target_ymds = sys.argv[1:]
    else:
        today_str = datetime.datetime.now().strftime("%Y%m%d")
        avail = sorted(wf["ymd"].unique())
        target_ymds = [d for d in avail if d <= today_str] or avail[-1:]

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    updated_dfs = []

    for ymd in target_ymds:
        sub_wf = wf[wf["ymd"] == ymd].copy()
        if len(sub_wf) == 0:
            continue

        list_url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={ymd}"
        try:
            l_html = urllib.request.urlopen(urllib.request.Request(list_url, headers=headers), timeout=12).read().decode("utf-8", errors="ignore")
        except Exception as e:
            print(f"{ymd} 一覧取得エラー: {e}")
            continue

        nk_rids = sorted(set(re.findall(r"race_id=(\d{12})", l_html)))
        # (place_code, race_num) -> nk_rid マップ
        nk_map = {(r[4:6], int(r[10:12])): r for r in nk_rids}

        res_rows = []
        for (p_code, r_num), grp in sub_wf.groupby(["place_code", "race_num"]):
            p_str = str(p_code).zfill(2)
            nk_rid = nk_map.get((p_str, int(r_num)))
            if not nk_rid:
                continue
            r_data = fetch_race_result(nk_rid, headers)
            if not r_data:
                continue
            g_copy = grp.copy()
            h_map = r_data["horses"]
            g_copy["actual_rank"] = g_copy["horse_num"].apply(lambda u: h_map.get(int(u), {}).get("actual_rank", np.nan))
            g_copy["actual_odds"] = g_copy["horse_num"].apply(lambda u: h_map.get(int(u), {}).get("actual_odds", np.nan))
            g_copy["place_odds"] = g_copy["horse_num"].apply(lambda u: h_map.get(int(u), {}).get("place_odds", 0.0))
            g_copy["wide_payouts"] = r_data["wide_payouts"]
            g_copy = g_copy[g_copy["actual_rank"].notna()].copy()
            if len(g_copy) > 0:
                res_rows.append(g_copy)

        if res_rows:
            day_df = pd.concat(res_rows, ignore_index=True)
            updated_dfs.append(day_df)
            print(f"{ymd}: {day_df['race_id'].nunique()}R の確定結果を取得しました")

    if not updated_dfs:
        print("確定済みの新規レース結果は見つかりませんでした")
        return

    new_rev = pd.concat(updated_dfs, ignore_index=True)
    if os.path.exists("review_results.csv"):
        old_rev = pd.read_csv("review_results.csv", dtype={"race_id": str})
        old_rev = old_rev[~old_rev["race_id"].isin(new_rev["race_id"])]
        final_rev = pd.concat([old_rev, new_rev], ignore_index=True)
    else:
        final_rev = new_rev

    final_rev.to_csv("review_results.csv", index=False, encoding="utf-8-sig")
    print(f"review_results.csv 保存完了（合計 {final_rev['race_id'].nunique()}R / {len(final_rev)}頭）")

if __name__ == "__main__":
    main()
