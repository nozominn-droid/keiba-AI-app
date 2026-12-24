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

    df = pd.read_csv(FEATURES_FILE, dtype={"race_id": str, "horse_id": str, "month_day": str})
    if target_ymd is None:
        target_ymd = str(df["month_day"].max()).zfill(4)

    sub_df = df[df["month_day"].str.zfill(4) == target_ymd].copy()
    sub_rids = sub_df["race_id"].unique().tolist()
    if len(sub_rids) > max_requests:
        sub_rids = sub_rids[:max_requests]

    # (race_id, horse_num) -> horse_id の対応表を作成
    # ※枠順確定前 (is_pre_draw == 1) の仮馬番ではオッズがズレるため除外する
    num_to_hid = {}
    pre_draw_rids = set()
    has_pre_draw_col = "is_pre_draw" in sub_df.columns
    for r in sub_df.itertuples():
        try:
            rid_str = str(r.race_id)
            if has_pre_draw_col and float(getattr(r, "is_pre_draw", 0) or 0) == 1.0:
                pre_draw_rids.add(rid_str)
                continue
            num_to_hid[(rid_str, int(r.horse_num))] = str(r.horse_id).strip()
        except Exception:
            pass

    state = {
        "odds_dict": {},
        "draw_dict": {},
        "place_conds": {},
        "place_bias": {},
        "custom_win5": {},
        "sync_version": 0
    }
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
            if isinstance(saved, dict):
                state.update(saved)

    odds_dict = state.setdefault("odds_dict", {})
    print(f"🌐 対象日 {target_ymd} の全{len(sub_rids)}レースから最新単勝オッズを取得中...")
    updated_horses = 0

    for idx, rid in enumerate(sub_rids, 1):
        if str(rid) in pre_draw_rids:
            print(f"  ⏭️ [{idx}/{len(sub_rids)}] {rid}: 枠順確定前のためスキップ（オッズズレ防止）")
            continue
        nk_id = to_nk_id(rid)
        res = fetch_live_win_odds(nk_id)
        if res is None:
            break
        if res:
            cnt = 0
            for umaban, val in res.items():
                hid = num_to_hid.get((rid, umaban))
                if hid:
                    odds_dict[f"{rid}_{hid}"] = float(val)
                    cnt += 1
                    updated_horses += 1
            sample = ", ".join([f"{k}番:{v}倍" for k, v in sorted(res.items())[:3]])
            print(f"  ✅ [{idx}/{len(sub_rids)}] {rid}: {cnt}頭同期完了 ({sample}...)")
        else:
            print(f"  ⚠️ [{idx}/{len(sub_rids)}] {rid}: オッズ未発売")

    state["sync_version"] = int(state.get("sync_version", 0)) + 1
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    print(f"🎉 完了: 計{updated_horses}頭分の最新オッズを '{STATE_FILE}' (odds_dict) に保存しました。")

if __name__ == "__main__":
    update_upcoming_odds()