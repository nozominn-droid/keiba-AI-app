import unicodedata
import pandas as pd
import numpy as np
import joblib
import urllib.request
import re
import time
import datetime
import warnings
from train import build_features

warnings.filterwarnings("ignore")

FEAT_JA = {
    "rel_adj_td": "実質タイム差(展開/不利補正)",
    "rel_true_lvl": "過去対戦メンバーレベル",
    "rel_hybrid_dist": "馬自身の距離適性(相対)",
    "rel_hybrid_cond": "馬自身の馬場・坂適性(相対)",
    "rel_hybrid_place": "馬自身の競馬場適性(相対)",
    "rel_clean_spd": "純粋スピード指数(相対)",
    "rel_best_adj_td": "ベスト実質タイム差(相対)",
    "age_capped": "馬齢(5歳上限)",
    "rel_sire_cond": "父コース/馬場適性(相対)",
    "rel_surf_speed": "同馬場スピード指数(相対)",
    "rel_avg3_speed": "近3走平均スピード(相対)",
    "rel_peak5_speed": "近5走ピーク指数(相対)",
    "avg3_adj_td": "近3走実質着差",
    "min3_adj_td": "近3走ベスト実質着差",
    "avg3_rank": "近3走平均着順",
    "prev1_rank": "前走着順",
    "prev1_adj_td": "前走実質着差",
    "class_diff": "クラス昇降級差",
    "class_proven_gap": "実績クラス余裕度",
    "is_class_up": "昇級戦壁",
    "surface_change": "芝ダ替わり",
    "sire_id": "父血統適性",
    "bms_id": "母父血統適性",
    "sire_cond_rate": "父馬場坂適性",
    "sire_dist_rate": "父距離適性",
    "age": "馬齢",
    "horse_weight": "馬体重",
    "days_since_last": "レース間隔",
    "run_since_layoff": "叩き戦目",
    "avg3_pos_ratio": "近3走位置取り",
    "race_front_ratio": "メンバー先行比率(展開)",
    "pace_fit_slow_kire": "スロー瞬発力適性",
    "pace_fit_slow_front": "スロー先行有利度",
    "senchoku_outer_score": "新潟千直外枠バイアス",
    "bracket_num": "枠順",
    "head_count": "頭数"
}

place_map = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"
}

def normalize_horse_id(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(10)

def calc_jra_bracket(umaban, head_cnt):
    if umaban <= 0 or head_cnt <= 0:
        return 4
    if head_cnt <= 8:
        return umaban
    rem = head_cnt - 8
    start_double = 9 - rem
    if umaban < start_double:
        return umaban
    return start_double + (umaban - start_double) // 2

def make_class_label(g_code, c_code):
    g = str(g_code).strip()
    if g == "A": return "G1"
    if g == "B": return "G2"
    if g == "C": return "G3"
    if g == "D": return "重賞"
    c = str(c_code).strip()
    if c == "999": return "OP/L"
    if c == "016": return "3勝"
    if c == "010": return "2勝"
    return "特別"

def fetch_netkeiba_weekend(past_df):
    jst = datetime.timezone(datetime.timedelta(hours=9))
    today = datetime.datetime.now(jst).date()
    days_to_sat = (5 - today.weekday()) % 7
    if today.weekday() == 6:
        sat = today - datetime.timedelta(days=1)
        sun = today
    else:
        sat = today + datetime.timedelta(days=days_to_sat)
        sun = sat + datetime.timedelta(days=1)
    target_ymds = [sat.strftime("%Y%m%d"), sun.strftime("%Y%m%d")]
    print(f"対象週末: {target_ymds}")

    def norm_hname(s):
        return re.sub(r"[\s \[\]（）()・･]+", "", unicodedata.normalize("NFKC", str(s))).strip()

    p_sorted = past_df.sort_values("race_id", ascending=False).copy()
    p_sorted["_h_norm"] = p_sorted["horse_name"].apply(norm_hname)
    um_sub = p_sorted[p_sorted["_h_norm"] != ""].drop_duplicates("_h_norm")[["_h_norm", "horse_id", "sex_code", "sire_id", "bms_id"]]
    um_map = um_sub.set_index("_h_norm").to_dict("index")

    # 過去DBの重賞実績から「レース名 -> グレード(A:G1, B:G2, C:G3, D:重賞)」辞書を構築
    grade_name_map = {}
    if "grade_code" in p_sorted.columns and "race_name" in p_sorted.columns:
        g_rows = p_sorted[p_sorted["grade_code"].astype(str).str.strip().isin(["A", "B", "C", "D"])]
        for _, gr in g_rows[["race_name", "grade_code"]].drop_duplicates("race_name").iterrows():
            raw_rn = str(gr["race_name"]).strip()
            g_v = str(gr["grade_code"]).strip()
            rn_clean = re.sub(r"^(?:第\d+回|農林水産省賞典|テレビ東京杯|日刊スポーツ賞|スポーツニッポン賞|ラジオＮＩＫＫＥＩ賞|サンケイスポーツ賞|関西テレビ放送賞|中日スポーツ賞|東京スポーツ杯|毎日杯|京都新聞杯|神戸新聞杯|朝日杯|産経賞)\s*", "", raw_rn)
            for cand in [raw_rn, rn_clean, raw_rn.replace("ステークス", "S"), rn_clean.replace("ステークス", "S")]:
                if cand:
                    grade_name_map[cand] = g_v

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    all_rows = []
    seen_place_race = set()

    for ymd in target_ymds:
        list_url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={ymd}"
        try:
            html = urllib.request.urlopen(urllib.request.Request(list_url, headers=headers), timeout=12).read().decode("utf-8", errors="ignore")
        except Exception as e:
            print(f"一覧取得エラー {ymd}: {e}")
            continue

        nk_rids = sorted(set(re.findall(r"race_id=(\d{12})", html)))
        for nk_rid in nk_rids:
            p_code = nk_rid[4:6]
            if p_code not in place_map:
                continue
            r_num = int(nk_rid[10:12])
            if r_num < 8:
                continue

            # 同一日付・競馬場・レース番号の重複を防止
            pr_key = (ymd, p_code, r_num)
            if pr_key in seen_place_race:
                continue

            shutuba_url = f"https://race.netkeiba.com/race/shutuba.html?race_id={nk_rid}"
            try:
                raw_bytes = urllib.request.urlopen(urllib.request.Request(shutuba_url, headers=headers), timeout=12).read()
                enc = "euc-jp" if b"charset=euc-jp" in raw_bytes.lower() or b"charset=\"euc-jp\"" in raw_bytes.lower() else "utf-8"
                s_html = raw_bytes.decode(enc, errors="ignore")
            except Exception:
                continue

            # レース名取得（h1 class="RaceName" または div class="RaceName" に対応）
            m_title = re.search(r'<(?:h1|div)[^>]*class="[^"]*RaceName[^"]*"[^>]*>(.*?)</(?:h1|div)>', s_html, flags=re.S)
            if m_title:
                r_name_raw = re.sub(r"<[^>]+>", "", m_title.group(1)).strip()
                r_name = re.sub(r"\s+", " ", r_name_raw).strip()
            else:
                m_og = re.search(r'<title>(.*?)[\s|｜]', s_html)
                r_name = m_og.group(1).strip() if m_og else "特別"

            m_data1 = re.search(r'<div[^>]*class="[^"]*RaceData01[^"]*"[^>]*>(.*?)</div>', s_html, flags=re.S)
            d1_txt = re.sub(r"<[^>]+>", " ", m_data1.group(1)) if m_data1 else ""
            m_data2 = re.search(r'<div[^>]*class="[^"]*RaceData02[^"]*"[^>]*>(.*?)</div>', s_html, flags=re.S)
            d2_txt = re.sub(r"<[^>]+>", " ", m_data2.group(1)) if m_data2 else ""

            # クラス判定（条件戦判定後、過去重賞辞書＆HTMLアイコンの両方でG1/G2/G3を確定）
            title_only = s_html.split("RaceData01")[0] if "RaceData01" in s_html else (m_title.group(0) if m_title else "")
            full_info = unicodedata.normalize("NFKC", r_name + " " + d2_txt)
            r_name_norm = unicodedata.normalize("NFKC", r_name).strip()

            # 過去重賞辞書との照合（「S」と「ステークス」の表記ゆれを吸収）
            r_name_st = re.sub(r"S$", "ステークス", r_name_norm)
            matched_grade = grade_name_map.get(r_name_norm) or grade_name_map.get(r_name_st, "")
            if not matched_grade:
                for g_key, g_val in grade_name_map.items():
                    if len(g_key) >= 4 and (g_key in r_name_norm or r_name_norm in g_key):
                        matched_grade = g_val
                        break

            if "3勝" in full_info or "1600万" in full_info:
                g_code, c_code = " ", "016"
            elif "2勝" in full_info or "1000万" in full_info:
                g_code, c_code = " ", "010"
            elif "1勝" in full_info or "500万" in full_info or "新馬" in full_info or "未勝利" in full_info:
                continue
            elif matched_grade in ["A", "B", "C", "D"]:
                g_code, c_code = matched_grade, "999"
            elif re.search(r"Icon_GradeType1", title_only) or "(G1)" in r_name_norm:
                g_code, c_code = "A", "999"
            elif re.search(r"Icon_GradeType2", title_only) or "(G2)" in r_name_norm:
                g_code, c_code = "B", "999"
            elif re.search(r"Icon_GradeType3", title_only) or "(G3)" in r_name_norm:
                g_code, c_code = "C", "999"
            elif re.search(r"Icon_GradeType5", title_only) or "オープン" in full_info or "リステッド" in full_info or "(L)" in r_name_norm:
                g_code, c_code = " ", "999"
            else:
                continue

            m_dist = re.search(r"(芝|ダ)(\d{4})m", d1_txt)
            if not m_dist:
                continue
            is_turf_str, dist_str = m_dist.group(1), m_dist.group(2)
            t_code = "11" if is_turf_str == "芝" else "23"
            m_time = re.search(r"(\d{2}):(\d{2})発走", d1_txt)
            post_t = f"{m_time.group(1)}{m_time.group(2)}" if m_time else "1500"

            odds_by_idx = {}
            for m_o in re.finditer(r'id="odds-1_(\d+)"[^>]*>(.*?)</span>', s_html, flags=re.S):
                idx_s = m_o.group(1).zfill(2)
                o_txt = re.sub(r"[^\d.]", "", re.sub(r"<[^>]+>", "", m_o.group(2)))
                if re.match(r"^\d+\.\d+$", o_txt) and float(o_txt) >= 1.0:
                    odds_by_idx[idx_s] = float(o_txt)

            trs = re.findall(r'<tr[^>]*class="HorseList[^"]*"[^>]*>(.*?)</tr>', s_html, flags=re.S)
            head_cnt = len(trs)
            if head_cnt == 0:
                continue

            seen_place_race.add(pr_key)
            jra_rid = f"{ymd}{nk_rid[4:12]}"

            for idx_row, tr in enumerate(trs, 1):
                m_h = re.search(r'class="HorseName"[^>]*>.*?<a[^>]*>(.*?)</a>', tr, flags=re.S)
                if not m_h:
                    continue
                bamei = re.sub(r"<[^>]+>", "", m_h.group(1)).strip()
                u_info = um_map.get(norm_hname(bamei), {})
                h_id = u_info.get("horse_id", f"9999{idx_row:06d}")

                tds = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)]
                raw_waku = int(tds[0]) if len(tds) > 0 and tds[0].isdigit() else 0
                raw_uma = int(tds[1]) if len(tds) > 1 and tds[1].isdigit() else 0

                m_barei = re.search(r'class="Barei[^"]*"[^>]*>(.*?)</td>', tr, flags=re.S)
                barei_txt = re.sub(r"<[^>]+>", "", m_barei.group(1)).strip() if m_barei else "牡4"
                sex_c = "2" if "牝" in barei_txt else ("3" if "セ" in barei_txt else str(u_info.get("sex_code", "1")))
                m_age = re.search(r"(\d+)", barei_txt)
                age_i = int(m_age.group(1)) if m_age else 4

                impost_f = 56.0
                for td_v in tds:
                    if re.match(r"^(4[8-9]|5[0-9]|6[0-3])\.0$", td_v):
                        impost_f = float(td_v)
                        break

                pred_odds = np.nan
                m_odds = re.search(r'id="odds-[^"]*"[^>]*>(.*?)</span>', tr, flags=re.S)
                if m_odds:
                    o_txt = re.sub(r"[^\d.]", "", re.sub(r"<[^>]+>", "", m_odds.group(1)))
                    if re.match(r"^\d+\.\d+$", o_txt) and float(o_txt) >= 1.0:
                        pred_odds = float(o_txt)
                if np.isnan(pred_odds):
                    m_cell = re.search(r'<td[^>]*class="[^"]*(?:Odds|Popular)[^"]*"[^>]*>(.*?)</td>', tr, flags=re.S)
                    if m_cell:
                        m_num = re.search(r"(\d+\.\d+)", re.sub(r"<[^>]+>", "", m_cell.group(1)))
                        if m_num and 1.0 <= float(m_num.group(1)) <= 999.9:
                            pred_odds = float(m_num.group(1))
                all_rows.append({
                    "race_id": jra_rid,
                    "year": ymd[:4],
                    "month_day": ymd[4:8],
                    "place_code": p_code,
                    "place_name": place_map.get(p_code, "不明"),
                    "kaisai_day": int(nk_rid[8:10]),
                    "course_kubun": "A",
                    "race_num": r_num,
                    "race_name": r_name,
                    "distance": int(dist_str),
                    "track_code": t_code,
                    "turf_cond": "1",
                    "dirt_cond": "1",
                    "weather": "1",
                    "grade_code": g_code,
                    "class_code": c_code,
                    "class_label": make_class_label(g_code, c_code),
                    "weight_type": "3",
                    "head_count": head_cnt,
                    "post_time": post_t,
                    "horse_id": str(h_id).zfill(10),
                    "horse_name": bamei,
                    "raw_bracket": raw_waku,
                    "raw_horse_num": raw_uma,
                    "sex_code": sex_c,
                    "age": age_i,
                    "impost": impost_f,
                    "jockey_id": "unknown",
                    "trainer_id": "unknown",
                    "horse_weight": np.nan,
                    "weight_diff": None,
                    "ijo_kubun_code": "0",
                    "sire_id": str(u_info.get("sire_id", "unknown")),
                    "bms_id": str(u_info.get("bms_id", "unknown")),
                    "nk_pred_odds": pred_odds
                })
            time.sleep(0.4)

    return pd.DataFrame(all_rows)

def main():
    past_df = pd.read_csv(
        "raw_data.csv",
        dtype={
            "race_id": str, "horse_id": str, "place_code": str, "track_code": str,
            "grade_code": str, "class_code": str, "course_kubun": str,
            "jockey_id": str, "trainer_id": str, "sire_id": str, "bms_id": str
        }
    )
    past_df["race_id"] = past_df["race_id"].astype(str).str.strip()
    past_df["horse_id"] = normalize_horse_id(past_df["horse_id"])

    target_df = fetch_netkeiba_weekend(past_df)
    if len(target_df) == 0:
        print("今週末の新規レースが取得できなかったため終了します。")
        return

    race_pre_flag = target_df.groupby("race_id")["raw_horse_num"].transform(lambda s: int((s == 0).any()))
    target_df["is_pre_draw"] = race_pre_flag
    target_df["seq_num"] = target_df.groupby("race_id").cumcount() + 1
    target_df["horse_num"] = np.where(target_df["is_pre_draw"] == 1, target_df["seq_num"], target_df["raw_horse_num"])
    target_df["bracket_num"] = [
        4 if int(r.is_pre_draw) == 1 else (int(r.raw_bracket) if int(r.raw_bracket) > 0 else calc_jra_bracket(int(r.horse_num), int(r.head_count)))
        for r in target_df.itertuples()
    ]

    race_meta = target_df[["race_id", "year", "month_day", "race_num", "post_time"]].drop_duplicates()
    race_meta["ymd"] = race_meta["year"].astype(str) + race_meta["month_day"].astype(str).str.zfill(4)
    race_meta["post_time_num"] = pd.to_numeric(race_meta["post_time"], errors="coerce").fillna(0)
    win5_ids = set()
    for _, grp in race_meta.groupby("ymd"):
        cand = grp[grp["race_num"].isin([10, 11])].sort_values(["post_time_num", "race_num"], ascending=[False, False])
        win5_ids.update(cand.head(5)["race_id"])
    target_df["is_win5"] = target_df["race_id"].isin(win5_ids).astype(int)

    artifacts = joblib.load("keiba_models.pkl")
    target_horses = set(target_df["horse_id"])
    past_sub = past_df[past_df["horse_id"].isin(target_horses) & (~past_df["race_id"].isin(set(target_df["race_id"])))].copy()
    past_sub["is_upcoming"] = 0
    target_df["is_upcoming"] = 1

    combined = pd.concat([past_sub, target_df], ignore_index=True)
    combined_feat, _ = build_features(combined, ref_stats=artifacts["ref_stats"])
    final_up = combined_feat[combined_feat["is_upcoming"] == 1].copy()

    feature_cols = artifacts["feature_cols"]
    X = final_up[feature_cols].copy()
    if (final_up["is_pre_draw"] == 1).any():
        pm = final_up["is_pre_draw"] == 1
        X.loc[pm, "bracket_num"] = 4
        X.loc[pm, "horse_num"] = (final_up.loc[pm, "head_count"] / 2.0).round().astype(int)

    cat_set = set(artifacts["cat_dtypes"].keys())
    for col in X.columns:
        if col in cat_set:
            X[col] = X[col].fillna("unknown").astype(artifacts["cat_dtypes"][col])
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

    raw_win_prob = artifacts["model_win"].predict_proba(X)[:, 1]
    _p_iso = artifacts["iso_cal"].transform(raw_win_prob) if artifacts.get("iso_cal") is not None else raw_win_prob
    if artifacts.get("platt_win") is not None:
        _p_platt = artifacts["platt_win"].predict_proba(raw_win_prob.reshape(-1, 1))[:, 1]
        _p_blend = 0.5 * _p_iso + 0.5 * _p_platt
    else:
        _p_blend = _p_iso
    if artifacts.get("ranker_win") is not None:
        _rk_raw = pd.Series(artifacts["ranker_win"].predict(X), index=final_up.index)
        _rk_exp = np.exp(_rk_raw - _rk_raw.groupby(final_up["race_id"]).transform("max"))
        _p_blend_s = pd.Series(_p_blend, index=final_up.index)
        _n_blend = _p_blend_s / _p_blend_s.groupby(final_up["race_id"]).transform("sum").replace(0, 1)
        _n_rank = _rk_exp / _rk_exp.groupby(final_up["race_id"]).transform("sum").replace(0, 1)
        raw_win = (0.40 * _n_blend + 0.60 * _n_rank).values
    else:
        raw_win = _p_blend
    raw_place = artifacts["model_place"].predict_proba(X)[:, 1]

    final_up["raw_win"] = raw_win
    final_up["raw_place"] = raw_place
    final_up["init_win_rate"] = final_up["raw_win"] / final_up.groupby("race_id")["raw_win"].transform("sum") * 100
    final_up["init_place_rate"] = final_up["raw_place"] / final_up.groupby("race_id")["raw_place"].transform("sum") * 300

    contribs = artifacts["model_win"].booster_.predict(X, pred_contrib=True)[:, :-1]
    plus_list, minus_list = [], []
    for row_c in contribs:
        idx_s = np.argsort(row_c)
        top_p = [f"{FEAT_JA.get(feature_cols[i], feature_cols[i])}(+{row_c[i]:.2f})" for i in idx_s[::-1][:3] if row_c[i] > 0.05]
        top_m = [f"{FEAT_JA.get(feature_cols[i], feature_cols[i])}({row_c[i]:.2f})" for i in idx_s[:2] if row_c[i] < -0.05]
        plus_list.append(" / ".join(top_p) if top_p else "特筆プラスなし")
        minus_list.append(" / ".join(top_m) if top_m else "特筆マイナスなし")
    final_up["plus_factors"] = plus_list
    final_up["minus_factors"] = minus_list

    for sc_col, rk_col in [
        ("init_win_rate", "rk_total"), ("score_speed", "rk_speed"), ("score_course", "rk_course"),
        ("score_pace", "rk_pace"), ("score_level", "rk_level"), ("score_blood", "rk_blood"),
    ]:
        final_up[rk_col] = final_up.groupby("race_id")[sc_col].rank(ascending=False, method="min")

    final_up["sort_sub"] = np.where(final_up["is_pre_draw"] == 1, -final_up["init_win_rate"], final_up["horse_num"])
    final_up = final_up.sort_values(["year", "month_day", "place_code", "race_num", "sort_sub"]).drop(columns=["sort_sub"])

    # 先週分（12/05・12/06など今週末より前の直近開催日）のみ残して、今回の重複した今週末データを完全に置き換える
    try:
        old_df = pd.read_csv("weekend_features.csv", dtype={"race_id": str, "horse_id": str, "year": str, "month_day": str})
        new_ymds = set(final_up["year"].astype(str) + final_up["month_day"].astype(str).str.zfill(4))
        old_ymds = old_df["year"].astype(str) + old_df["month_day"].astype(str).str.zfill(4)
        old_df = old_df[~old_ymds.isin(new_ymds)].copy()
        merged = pd.concat([old_df, final_up], ignore_index=True)
        merged["ymd_int"] = (merged["year"].astype(str) + merged["month_day"].astype(str).str.zfill(4)).astype(int)
        max_ymd = merged["ymd_int"].max()
        merged = merged[merged["ymd_int"] >= (max_ymd - 9)].drop(columns=["ymd_int"]).reset_index(drop=True)
    except Exception:
        merged = final_up.reset_index(drop=True)

    merged.to_csv("weekend_features.csv", index=False, encoding="utf-8-sig")
    print(f"完了！合計 {merged['race_id'].nunique()}R（日付: {sorted((merged['year'].astype(str) + merged['month_day'].astype(str).str.zfill(4)).unique())}）")

if __name__ == "__main__":
    main()
