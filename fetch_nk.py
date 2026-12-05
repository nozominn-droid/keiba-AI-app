import os
import json
import time
import random
import urllib.request
import pandas as pd

STATE_FILE = "shared_app_state.json"
FEATURES_FILE = "weekend_features.csv"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

def to_nk_id(jra_rid):
    s = str(jra_rid).strip()
    if len(s) == 16:
        return s[0:4] + s[8:16]
    return s

def fetch_live_win_odds(nk_id):
    """netkeiba軽量オッズAPIから単勝オッズ辞書 {馬番(int): オッズ(float)} を取得"""
    time.sleep(random.uniform(2.0, 3.2))
    url = f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={nk_id}&type=1&action=init&output=json"
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Referer": f"https://race.netkeiba.com/race/shutuba.html?race_id={nk_id}"
    })
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            if resp.status != 200:
                print(f"  ⚠️ HTTP {resp.status}: 中断します。")
                return None
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as e:
        print(f"  ⚠️ 通信エラー ({nk_id}): {e}")
        return {}

    odds_dict = {}
    raw_odds = data.get("data", {}).get("odds", {}).get("1", {})
    if isinstance(raw_odds, dict):
        for umaban_str, vals in raw_odds.items():
            if umaban_str.isdigit() and isinstance(vals, list) and len(vals) > 0:
                try:
                    val = float(vals[0])
                    if val > 0:
                        odds_dict[int(umaban_str)] = val
                except ValueError:
                    pass
    return odds_dict

def update_upcoming_odds(target_ymd=None, max_requests=25):
    if not os.path.exists(FEATURES_FILE):
        print("❌ weekend_features.csv が見つかりません。")
        return

    df = pd.read_csv(FEATURES_FILE, dtype={"race_id": str, "month_day": str})
    if target_ymd is None:
        target_ymd = str(df["month_day"].max()).zfill(4)

    sub_rids = df[df["month_day"].str.zfill(4) == target_ymd]["race_id"].unique().tolist()
    if len(sub_rids) > max_requests:
        sub_rids = sub_rids[:max_requests]

    state = {}
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)

    odds_map = state.get("odds_map", {})
    print(f"🌐 対象日 {target_ymd} の全{len(sub_rids)}レースから最新単勝オッズを取得中...")
    updated_races = 0

    for idx, rid in enumerate(sub_rids, 1):
        nk_id = to_nk_id(rid)
        res = fetch_live_win_odds(nk_id)
        if res is None:
            break
        if res:
            odds_map[rid] = {str(k): v for k, v in res.items()}
            updated_races += 1
            sample = ", ".join([f"{k}番:{v}倍" for k, v in sorted(res.items())[:3]])
            print(f"  ✅ [{idx}/{len(sub_rids)}] {rid}: {len(res)}頭取得 ({sample}...)")
        else:
            print(f"  ⚠️ [{idx}/{len(sub_rids)}] {rid}: オッズ未発売または取得不可")

    state["odds_map"] = odds_map
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    print(f"🎉 完了: {updated_races}レースの最新オッズを '{STATE_FILE}' に保存しました。")

if __name__ == "__main__":
    update_upcoming_odds()