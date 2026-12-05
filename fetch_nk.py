import os
import re
import json
import time
import random
import urllib.request
import pandas as pd
import numpy as np

CACHE_FILE = "netkeiba_results_cache.csv"
STATE_FILE = "shared_app_state.json"
FEATURES_FILE = "weekend_features.csv"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

def to_nk_id(jra_rid):
    s = str(jra_rid).strip()
    if len(s) == 16:
        return s[0:4] + s[8:16]
    return s

def safe_get_html(url, encoding="euc-jp"):
    # 人間らしい間隔（2.5〜4.0秒ランダム待機）
    time.sleep(random.uniform(2.5, 4.0))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            if resp.status != 200:
                print(f"  ⚠️ HTTP {resp.status}: アクセス制限の可能性があるため中断します。")
                return None
            return resp.read().decode(encoding, errors="ignore")
    except Exception as e:
        print(f"  ⚠️ 通信スキップ ({url}): {e}")
        return None

def parse_shutuba(html):
    """出馬表ページから枠番・馬番・現在単勝オッズを安全に抽出"""
    rows = []
    for tr in re.findall(r"<tr[^>]*class=\"HorseList[^\"]*\"[^>]*>(.*?)</tr>", html, flags=re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)
        if len(tds) < 10:
            continue
        clean = [re.sub(r"<[^>]+>", "", x).strip() for x in tds]
        waku = int(clean[0]) if clean[0].isdigit() else 0
        umaban = int(clean[1]) if clean[1].isdigit() else 0
        if umaban == 0:
            continue
        odds = np.nan
        # オッズ列（通常インデックス9〜11付近の小数表記）を探索
        for c in clean[7:13]:
            if re.match(r"^\d+\.\d+$", c):
                odds = float(c)
                break
        rows.append({"horse_num": umaban, "frame_num": waku, "live_odds": odds})
    return rows

def update_upcoming_odds_and_draws(target_ymd=None, max_requests=25):
    if not os.path.exists(FEATURES_FILE):
        print("❌ weekend_features.csv が見つかりません。")
        return

    df = pd.read_csv(FEATURES_FILE, dtype={"race_id": str, "month_day": str})
    if target_ymd is None:
        target_ymd = str(df["month_day"].max()).zfill(4)

    sub_rids = df[df["month_day"].str.zfill(4) == target_ymd]["race_id"].unique().tolist()
    if not sub_rids:
        print(f"❌ 対象日 ({target_ymd}) のレースが見つかりません。")
        return

    if len(sub_rids) > max_requests:
        print(f"⚠️ 安全上限 ({max_requests}件) を超えるため先頭{max_requests}件のみ取得します。")
        sub_rids = sub_rids[:max_requests]

    # shared_app_state.json を読み込み
    state = {}
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)

    odds_map = state.get("odds_map", {})
    draws_map = state.get("manual_draws", {})

    print(f"🌐 対象日 {target_ymd} の全{len(sub_rids)}レースから最新オッズ・枠順を低負荷取得中（約{len(sub_rids)*3}秒）...")
    updated_races = 0

    for idx, rid in enumerate(sub_rids, 1):
        nk_id = to_nk_id(rid)
        url = f"https://race.netkeiba.com/race/shutuba.html?race_id={nk_id}"
        html = safe_get_html(url)
        if html is None:
            print("🛑 安全のため処理を停止しました。")
            break

        parsed = parse_shutuba(html)
        if not parsed:
            print(f"  [{idx}/{len(sub_rids)}] {rid}: データ未公開または解析スキップ")
            continue

        r_odds = odds_map.get(rid, {})
        r_draws = draws_map.get(rid, {})
        valid_o = 0
        for item in parsed:
            h_str = str(item["horse_num"])
            if not np.isnan(item["live_odds"]) and item["live_odds"] > 0:
                r_odds[h_str] = item["live_odds"]
                valid_o += 1
            if item["frame_num"] > 0:
                r_draws[h_str] = {"waku": item["frame_num"], "umaban": item["horse_num"]}

        odds_map[rid] = r_odds
        draws_map[rid] = r_draws
        updated_races += 1
        print(f"  ✅ [{idx}/{len(sub_rids)}] {rid}: {len(parsed)}頭取得（有効オッズ: {valid_o}頭）")

    state["odds_map"] = odds_map
    state["manual_draws"] = draws_map
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    print(f"🎉 完了: {updated_races}レースの最新オッズ・枠順を '{STATE_FILE}' に保存しました。")

if __name__ == "__main__":
    update_upcoming_odds_and_draws()