
JP_FACTOR_LABELS = {'rel_hybrid_oneturn': 'ターン数適性(周回/ワンターン)', 'rel_hybrid_straight_type': '直線タイプ適性', 'rel_hybrid_cond': '馬場適性', 'rel_hybrid_dist': '距離適性', 'rel_hybrid_place': 'コース適性', 'rel_jockey_wr': '騎手勝率優位', 'rel_avg3_speed': '近3走平均指数', 'rel_max3_speed': '近3走最高指数', 'rel_peak5_speed': '近5走ピーク指数', 'rel_surf_speed': '芝ダ適性指数', 'rel_clean_spd': '安定スピード指数', 'rel_adj_td': '補正タイム差優位', 'rel_best_adj_td': 'ベスト補正タイム差', 'rel_content_td': '内容評価タイム差', 'rel_min3_content_td': '近3走最高内容差', 'rel_avg3_period_lvl': '近3走レースレベル', 'rel_max3_period_lvl': '近3走最高レベル', 'rel_true_lvl': '実質レースレベル', 'rel_impost': '斤量有利', 'rel_sire_cond': '父馬場適性', 'horse_hybrid_oneturn': 'ターン数実績(周回/ワンターン)', 'horse_hybrid_straight_type': '直線適性実績', 'horse_hybrid_cond': '馬場実績', 'horse_hybrid_dist': '距離実績', 'horse_hybrid_place': 'コース実績', 'horse_kire_score': '切れ味指数', 'horse_turn_speed': 'コーナー適性', 'horse_slope_speed': '坂適性', 'pace_fit_slow_kire': 'スロー瞬発力適性', 'pace_fit_slow_front': 'スロー先行力', 'senchoku_outer_score': '千直外枠適性', 'jockey_upgrade_diff': '騎手強化', 'class_proven_gap': '現級実績余裕', 'unlucky_gap': '前走不利見直し', 'avg3_unlucky': '近走不利見直し', 'pace_disadv_score': '前走展開不利', 'prev1_pace_disadv': '前走展開不利', 'dist_cut_plus': '距離短縮プラス', 'dist_ext_minus': '距離延長リスク', 'heavy_impost_jump': '斤量増リスク', 'dirt_inner_sand_risk': 'ダート内枠砂被りリスク', 'recent3_big_loss_cnt': '近3走大敗歴', 'layoff_spell': '休み明け', 'surface_change': '芝ダ替わり'}
def _tr_factor_str(s):
    if not isinstance(s, str): return s
    for k, v in JP_FACTOR_LABELS.items():
        s = s.replace(k, v)
    return s
import pandas as pd
import numpy as np
import psycopg2
import joblib
import os
import urllib.request
import re
import time
import warnings
from train import build_features
warnings.filterwarnings("ignore")

conn_params = {
    "host": "localhost",
    "port": 5432,
    "dbname": "pckeiba",
    "user": "postgres",
    "password": "Nozomi1125"
}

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

print("1. データベースから今週末（最新開催節）の出馬表を取得中（枠順確定前・仮登録にも対応）...")

sql_upcoming = """
WITH latest_date AS (
    SELECT MAX(kaisai_nen || kaisai_tsukihi) AS max_ymd
    FROM jvd_ra
    WHERE keibajo_code BETWEEN '01' AND '10'
)
SELECT
    ra.kaisai_nen || ra.kaisai_tsukihi || ra.keibajo_code || ra.kaisai_kai || ra.kaisai_nichime || ra.race_bango AS race_id,
    ra.kaisai_nen AS year,
    ra.kaisai_tsukihi AS month_day,
    ra.keibajo_code AS place_code,
    ra.kaisai_nichime::integer AS kaisai_day,
    ra.course_kubun AS course_kubun,
    ra.race_bango::integer AS race_num,
    ra.kyosomei_hondai AS race_name,
    ra.kyori::integer AS distance,
    ra.track_code AS track_code,
    ra.babajotai_code_shiba AS turf_cond,
    ra.babajotai_code_dirt AS dirt_cond,
    ra.tenko_code AS weather,
    ra.grade_code AS grade_code,
    ra.kyoso_joken_code AS class_code,
    ra.juryo_shubetsu_code AS weight_type,
    ra.shusso_tosu::integer AS head_count,
    ra.hasso_jikoku AS post_time,
    TRIM(se.ketto_toroku_bango) AS horse_id,
    TRIM(se.bamei) AS horse_name,
    CASE WHEN se.wakuban ~ '^[1-8]$' THEN se.wakuban::integer ELSE 0 END AS raw_bracket,
    CASE WHEN se.umaban ~ '^[0-9]+$' THEN se.umaban::integer ELSE 0 END AS raw_horse_num,
    se.seibetsu_code AS sex_code,
    se.barei::integer AS age,
    se.futan_juryo::numeric / 10.0 AS impost,
    NULLIF(TRIM(se.kishu_code), '') AS jockey_id,
    NULLIF(TRIM(se.chokyoshi_code), '') AS trainer_id,
    NULLIF(TRIM(se.bataiju), '')::integer AS horse_weight,
    se.zogen_fugo || NULLIF(TRIM(se.zogen_sa), '') AS weight_diff,
    se.ijo_kubun_code AS ijo_kubun_code,
    TRIM(um.ketto_joho_01a) AS sire_id,
    TRIM(um.ketto_joho_05a) AS bms_id
FROM jvd_ra ra
INNER JOIN jvd_se se
    ON ra.kaisai_nen = se.kaisai_nen
    AND ra.kaisai_tsukihi = se.kaisai_tsukihi
    AND ra.keibajo_code = se.keibajo_code
    AND ra.kaisai_kai = se.kaisai_kai
    AND ra.kaisai_nichime = se.kaisai_nichime
    AND ra.race_bango = se.race_bango
LEFT JOIN jvd_um um
    ON se.ketto_toroku_bango = um.ketto_toroku_bango
CROSS JOIN latest_date ld
WHERE
    (ra.kaisai_nen || ra.kaisai_tsukihi)::integer >= (ld.max_ymd::integer - 2)
    AND ra.keibajo_code BETWEEN '01' AND '10'
    AND ra.track_code < '50'
ORDER BY
    ra.kaisai_nen ASC, ra.kaisai_tsukihi ASC, ra.keibajo_code ASC, ra.race_bango ASC, raw_horse_num ASC, se.bamei ASC;
"""


def fetch_netkeiba_upcoming_weekend(conn_params):
    import datetime
    today = datetime.date.today()
    # 今週の土曜・日曜の日付を特定（金曜〜日曜ならその週末、月〜木なら次の週末）
    days_to_sat = (5 - today.weekday()) % 7
    if today.weekday() == 6:  # 日曜日の場合は前日土曜も含める
        sat = today - datetime.timedelta(days=1)
        sun = today
    else:
        sat = today + datetime.timedelta(days=days_to_sat)
        sun = sat + datetime.timedelta(days=1)
    target_ymds = [sat.strftime("%Y%m%d"), sun.strftime("%Y%m%d")]

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    place_rev = {
        "札幌": "01", "函館": "02", "福島": "03", "新潟": "04", "東京": "05",
        "中山": "06", "中京": "07", "京都": "08", "阪神": "09", "小倉": "10"
    }

    # DBから馬名->血統ID/性別、騎手名->騎手コードのマスタを引く
    with psycopg2.connect(**conn_params) as conn:
        um_df = pd.read_sql("SELECT TRIM(bamei) AS bamei, TRIM(ketto_toroku_bango) AS horse_id, seibetsu_code AS sex_code, TRIM(ketto_joho_01a) AS sire_id, TRIM(ketto_joho_05a) AS bms_id FROM jvd_um", conn)
        ks_df = pd.read_sql("SELECT TRIM(kishumei_ryakusho) AS kishumei, TRIM(kishu_code) AS jockey_id FROM jvd_ks", conn)

    um_map = um_df.drop_duplicates("bamei").set_index("bamei").to_dict("index")
    ks_map = ks_df.drop_duplicates("kishumei").set_index("kishumei")["jockey_id"].to_dict()

    all_rows = []
    for ymd in target_ymds:
        list_url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={ymd}"
        try:
            req = urllib.request.Request(list_url, headers=headers)
            html = urllib.request.urlopen(req, timeout=10).read().decode("euc-jp", errors="ignore")
        except Exception:
            continue

        nk_rids = sorted(set(re.findall(r"race_id=(\d{12})", html)))
        for nk_rid in nk_rids:
            p_code = nk_rid[4:6]
            if p_code not in [f"{i:02d}" for i in range(1, 11)]:
                continue
            r_num = int(nk_rid[10:12])
            if r_num < 8:
                continue

            shutuba_url = f"https://race.netkeiba.com/race/shutuba.html?race_id={nk_rid}"
            try:
                s_html = urllib.request.urlopen(urllib.request.Request(shutuba_url, headers=headers), timeout=10).read().decode("euc-jp", errors="ignore")
            except Exception:
                continue

            # レース名・条件判定
            m_title = re.search(r'<div class="RaceName"[^>]*>(.*?)</div>', s_html, flags=re.S)
            r_name = re.sub(r"<[^>]+>", "", m_title.group(1)).strip() if m_title else f"{r_num}R"
            m_data1 = re.search(r'<div class="RaceData01"[^>]*>(.*?)</div>', s_html, flags=re.S)
            d1_txt = re.sub(r"<[^>]+>", " ", m_data1.group(1)) if m_data1 else ""
            m_data2 = re.search(r'<div class="RaceData02"[^>]*>(.*?)</div>', s_html, flags=re.S)
            d2_txt = re.sub(r"<[^>]+>", " ", m_data2.group(1)) if m_data2 else ""

            # 2勝クラス以上判定
            full_info = r_name + " " + d2_txt
            if "G1" in s_html or "Icon_GradeType1" in s_html:
                g_code, c_code = "A", "999"
            elif "G2" in s_html or "Icon_GradeType2" in s_html:
                g_code, c_code = "B", "999"
            elif "G3" in s_html or "Icon_GradeType3" in s_html:
                g_code, c_code = "C", "999"
            elif "オープン" in full_info or "リステッド" in full_info or "(L)" in r_name:
                g_code, c_code = " ", "999"
            elif "3勝" in full_info or "1600万" in full_info:
                g_code, c_code = " ", "016"
            elif "2勝" in full_info or "1000万" in full_info:
                g_code, c_code = " ", "010"
            else:
                continue

            m_dist = re.search(r"(芝|ダ)(\d{4})m", d1_txt)
            if not m_dist:
                continue
            is_turf_str, dist_str = m_dist.group(1), m_dist.group(2)
            t_code = "11" if is_turf_str == "芝" else "23"
            m_time = re.search(r"(\d{2}):(\d{2})発走", d1_txt)
            post_t = f"{m_time.group(1)}{m_time.group(2)}" if m_time else "1500"

            jra_rid = f"{ymd}{nk_rid[4:12]}"
            trs = re.findall(r'<tr[^>]*class="HorseList[^"]*"[^>]*>(.*?)</tr>', s_html, flags=re.S)
            for tr in trs:
                m_h = re.search(r'class="HorseName"[^>]*>.*?<a[^>]*>(.*?)</a>', tr, flags=re.S)
                if not m_h:
                    continue
                bamei = re.sub(r"<[^>]+>", "", m_h.group(1)).strip()
                u_info = um_map.get(bamei, {})
                h_id = u_info.get("horse_id", "")
                if not h_id:
                    continue

                # 性齢
                m_barei = re.search(r'class="Barei[^"]*"[^>]*>(.*?)</td>', tr, flags=re.S)
                barei_txt = re.sub(r"<[^>]+>", "", m_barei.group(1)).strip() if m_barei else "牡4"
                sex_c = "2" if "牝" in barei_txt else ("3" if "セ" in barei_txt else u_info.get("sex_code", "1"))
                m_age = re.search(r"(\d+)", barei_txt)
                age_i = int(m_age.group(1)) if m_age else 4

                # 斤量
                tds = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)]
                impost_f = 56.0
                for td_v in tds:
                    if re.match(r"^(4[8-9]|5[0-9]|6[0-3])\.0$", td_v):
                        impost_f = float(td_v)
                        break

                # 騎手
                m_j = re.search(r'class="Jockey"[^>]*>.*?<a[^>]*>(.*?)</a>', tr, flags=re.S)
                j_name = re.sub(r"<[^>]+>", "", m_j.group(1)).strip() if m_j else ""
                j_id = ks_map.get(j_name, None)

                # 予想オッズ
                m_odds = re.search(r'id="odds-[^"]*"[^>]*>(.*?)</span>', tr, flags=re.S)
                pred_odds = np.nan
                if m_odds:
                    o_txt = re.sub(r"<[^>]+>", "", m_odds.group(1)).strip()
                    if re.match(r"^\d+\.\d+$", o_txt):
                        pred_odds = float(o_txt)

                all_rows.append({
                    "race_id": jra_rid,
                    "year": ymd[:4],
                    "month_day": ymd[4:8],
                    "place_code": p_code,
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
                    "weight_type": "3",
                    "head_count": len(trs),
                    "post_time": post_t,
                    "horse_id": h_id,
                    "horse_name": bamei,
                    "raw_bracket": 0,
                    "raw_horse_num": 0,
                    "sex_code": sex_c,
                    "age": age_i,
                    "impost": impost_f,
                    "jockey_id": j_id,
                    "trainer_id": None,
                    "horse_weight": np.nan,
                    "weight_diff": None,
                    "ijo_kubun_code": "0",
                    "sire_id": u_info.get("sire_id", "unknown"),
                    "bms_id": u_info.get("bms_id", "unknown"),
                    "nk_pred_odds": pred_odds
                })
            time.sleep(0.5)

    return pd.DataFrame(all_rows)

with psycopg2.connect(**conn_params) as conn:
    upcoming_df = pd.read_sql(sql_upcoming, conn)

import datetime as _dt
_today = _dt.date.today()
_days_to_sat = (5 - _today.weekday()) % 7
_target_sat = (_today - _dt.timedelta(days=1)) if _today.weekday() == 6 else (_today + _dt.timedelta(days=_days_to_sat))
_db_max_ymd = (upcoming_df["year"].astype(str) + upcoming_df["month_day"].astype(str).str.zfill(4)).max() if len(upcoming_df) > 0 else "00000000"

if _db_max_ymd < _target_sat.strftime("%Y%m%d"):
    print(f"   ※DBの最新開催日({_db_max_ymd})が今週末({_target_sat.strftime('%Y%m%d')})より前のため、netkeibaから枠順確定前データ＋予想オッズを取得します...")
    nk_upcoming = fetch_netkeiba_upcoming_weekend(conn_params)
    if len(nk_upcoming) > 0:
        upcoming_df = nk_upcoming
        print(f"   → netkeibaから今週末の対象 {upcoming_df['race_id'].nunique()}R（{len(upcoming_df)}頭）の仮出馬表・予想オッズを取得完了！")
else:
    upcoming_df["nk_pred_odds"] = np.nan


if len(upcoming_df) == 0:
    print("エラー: 出馬表データが見つかりませんでした。")
    exit()

target_df = upcoming_df[upcoming_df["class_code"].isin(["010", "016", "999"])].copy()
if len(target_df) == 0:
    target_df = upcoming_df[upcoming_df["race_num"] >= 9].copy()

race_pre_flag = target_df.groupby("race_id")["raw_horse_num"].transform(lambda s: int((s == 0).any()))
target_df["is_pre_draw"] = race_pre_flag

target_df["seq_num"] = target_df.groupby("race_id").cumcount() + 1
target_df["horse_num"] = np.where(target_df["is_pre_draw"] == 1, target_df["seq_num"], target_df["raw_horse_num"])
target_df["bracket_num"] = np.where(target_df["is_pre_draw"] == 1, 4, target_df["raw_bracket"])
target_df["head_count"] = np.where(
    target_df["head_count"].isna() | (target_df["head_count"] <= 0),
    target_df.groupby("race_id")["horse_id"].transform("count"),
    target_df["head_count"]
)

place_map = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"
}
target_df["place_name"] = target_df["place_code"].map(place_map).fillna("不明")

def make_class_label(row):
    g = str(row["grade_code"]).strip()
    if g == "A": return "G1"
    if g == "B": return "G2"
    if g == "C": return "G3"
    if g == "D": return "重賞"
    c = str(row["class_code"]).strip()
    if c == "999": return "OP/L"
    if c == "016": return "3勝"
    if c == "010": return "2勝"
    return "特別"

target_df["class_label"] = target_df.apply(make_class_label, axis=1)

race_meta = target_df[["race_id", "year", "month_day", "place_code", "race_num", "post_time"]].drop_duplicates()
race_meta["ymd"] = race_meta["year"].astype(str) + race_meta["month_day"].astype(str).str.zfill(4)
race_meta["post_time_num"] = pd.to_numeric(race_meta["post_time"], errors="coerce").fillna(0)
win5_race_ids = set()

wf_found_ymds = set()
try:
    with psycopg2.connect(**conn_params) as wf_conn:
        wf_df = pd.read_sql(
            "SELECT kaisai_nen, kaisai_tsukihi, race_joho_1, race_joho_2, race_joho_3, race_joho_4, race_joho_5 "
            "FROM jvd_wf WHERE kaisai_nen >= '2025'",
            wf_conn
        )
    for _, wrow in wf_df.iterrows():
        w_ymd = str(wrow["kaisai_nen"]).strip() + str(wrow["kaisai_tsukihi"]).strip().zfill(4)
        ids_5 = []
        for col_j in ["race_joho_1", "race_joho_2", "race_joho_3", "race_joho_4", "race_joho_5"]:
            rj = str(wrow[col_j]).strip()
            if len(rj) == 8 and rj != "00000000":
                ids_5.append(w_ymd + rj)
        if len(ids_5) == 5:
            win5_race_ids.update(ids_5)
            wf_found_ymds.add(w_ymd)
except Exception as e:
    print(f"   ※jvd_wf参照スキップ（フォールバック判定を使用）: {e}")

for ymd, grp in race_meta.groupby("ymd"):
    if str(ymd) in wf_found_ymds:
        continue
    cand_10_11 = grp[grp["race_num"].isin([10, 11])].sort_values(["post_time_num", "race_num"], ascending=[False, False])
    if len(cand_10_11) >= 5:
        top5 = cand_10_11.head(5)
    else:
        rem = grp[(~grp["race_id"].isin(cand_10_11["race_id"])) & (grp["race_num"] <= 11)].sort_values(["post_time_num", "race_num"], ascending=[False, False])
        top5 = pd.concat([cand_10_11, rem.head(5 - len(cand_10_11))])
    win5_race_ids.update(top5["race_id"])

target_df["is_win5"] = target_df["race_id"].isin(win5_race_ids).astype(int)

print("2. 過去データと結合してVer.4.1（純粋能力・展開予測・キャリブレーション）特徴量を計算中...")
past_df = pd.read_csv(
    "raw_data.csv",
    dtype={
        "race_id": str,
        "horse_id": str,
        "place_code": str,
        "track_code": str,
        "grade_code": str,
        "class_code": str,
        "course_kubun": str,
        "jockey_id": str,
        "trainer_id": str,
        "sire_id": str,
        "bms_id": str
    }
)
artifacts = joblib.load("keiba_models.pkl")

def normalize_horse_id(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(10)

target_df["race_id"] = target_df["race_id"].astype(str).str.strip()
target_df["horse_id"] = normalize_horse_id(target_df["horse_id"])
past_df["race_id"] = past_df["race_id"].astype(str).str.strip()
past_df["horse_id"] = normalize_horse_id(past_df["horse_id"])

target_horses = set(target_df["horse_id"])
past_sub = past_df[past_df["horse_id"].isin(target_horses)].copy()
past_sub = past_sub[~past_sub["race_id"].isin(set(target_df["race_id"]))].copy()
print(f"   → 対象馬 {len(target_horses)}頭 に対し、過去走データ {len(past_sub)}件 を正常に結合しました。")

past_sub["is_upcoming"] = 0
target_df["is_upcoming"] = 1

combined = pd.concat([past_sub, target_df], ignore_index=True)
combined_feat, _ = build_features(combined, ref_stats=artifacts["ref_stats"])

final_upcoming = combined_feat[combined_feat["is_upcoming"] == 1].copy()

feature_cols = artifacts["feature_cols"]
X = final_upcoming[feature_cols].copy()
if (final_upcoming["is_pre_draw"] == 1).any():
    pre_mask = final_upcoming["is_pre_draw"] == 1
    X.loc[pre_mask, "bracket_num"] = 4
    X.loc[pre_mask, "horse_num"] = (final_upcoming.loc[pre_mask, "head_count"] / 2.0).round().astype(int)

cat_set = set(artifacts["cat_dtypes"].keys())
for col in X.columns:
    if col in cat_set:
        X[col] = X[col].fillna("unknown").astype(artifacts["cat_dtypes"][col])
    else:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

raw_win_prob = artifacts["model_win"].predict_proba(X)[:, 1]
if "iso_cal" in artifacts and artifacts["iso_cal"] is not None:
    raw_win = artifacts["iso_cal"].transform(raw_win_prob)
else:
    raw_win = raw_win_prob

raw_place = artifacts["model_place"].predict_proba(X)[:, 1]
final_upcoming["raw_win"] = raw_win
final_upcoming["raw_place"] = raw_place
final_upcoming["init_win_rate"] = final_upcoming["raw_win"] / final_upcoming.groupby("race_id")["raw_win"].transform("sum") * 100
final_upcoming["init_place_rate"] = final_upcoming["raw_place"] / final_upcoming.groupby("race_id")["raw_place"].transform("sum") * 300

# SHAP（LightGBM pred_contrib）による評価根拠の自動分解
contribs = artifacts["model_win"].booster_.predict(X, pred_contrib=True)[:, :-1]
plus_list, minus_list = [], []
for row_c in contribs:
    idx_sorted = np.argsort(row_c)
    top_p = [f"{FEAT_JA.get(feature_cols[i], feature_cols[i])}(+{row_c[i]:.2f})" for i in idx_sorted[::-1][:3] if row_c[i] > 0.05]
    top_m = [f"{FEAT_JA.get(feature_cols[i], feature_cols[i])}({row_c[i]:.2f})" for i in idx_sorted[:2] if row_c[i] < -0.05]
    plus_list.append(" / ".join(top_p) if top_p else "特筆プラスなし")
    minus_list.append(" / ".join(top_m) if top_m else "特筆マイナスなし")
final_upcoming["plus_factors"] = plus_list
final_upcoming["minus_factors"] = minus_list

for sc_col, rk_col in [
    ("init_win_rate", "rk_total"),
    ("score_speed", "rk_speed"),
    ("score_course", "rk_course"),
    ("score_pace", "rk_pace"),
    ("score_level", "rk_level"),
    ("score_blood", "rk_blood"),
]:
    final_upcoming[rk_col] = final_upcoming.groupby("race_id")[sc_col].rank(ascending=False, method="min")

final_upcoming["sort_sub"] = np.where(final_upcoming["is_pre_draw"] == 1, -final_upcoming["init_win_rate"], final_upcoming["horse_num"])
final_upcoming = final_upcoming.sort_values(["month_day", "place_code", "race_num", "sort_sub"]).drop(columns=["sort_sub"]).reset_index(drop=True)

final_upcoming.to_csv("weekend_features.csv", index=False, encoding="utf-8-sig")
pre_cnt = final_upcoming[final_upcoming["is_pre_draw"] == 1]["race_id"].nunique()
fix_cnt = final_upcoming[final_upcoming["is_pre_draw"] == 0]["race_id"].nunique()
valid_spd = final_upcoming["avg3_speed"].notna().sum()
print(f"3. 'weekend_features.csv' を保存完了（確定: {fix_cnt}R / 枠順未定・仮予想: {pre_cnt}R / 近3走指数有効: {valid_spd}/{len(final_upcoming)}頭）")

confirmed_upcoming = final_upcoming[final_upcoming["is_pre_draw"] == 0].copy()
hist_cols = [
    "race_id", "year", "month_day", "place_name", "race_num", "race_name", "class_label", "is_win5",
    "horse_id", "horse_num", "horse_name", "init_win_rate", "init_place_rate",
    "rk_total", "rk_speed", "rk_course", "rk_pace", "rk_level", "rk_blood",
    "plus_factors", "minus_factors"
]
if len(confirmed_upcoming) > 0:
    new_hist = confirmed_upcoming[hist_cols].copy()
    if os.path.exists("prediction_history.csv"):
        old_hist = pd.read_csv("prediction_history.csv", dtype={"race_id": str, "horse_id": str})
        old_hist = old_hist[~old_hist["race_id"].isin(set(new_hist["race_id"]))].copy()
        merged_hist = pd.concat([old_hist, new_hist], ignore_index=True)
    else:
        merged_hist = new_hist
    merged_hist.to_csv("prediction_history.csv", index=False, encoding="utf-8-sig")

def to_netkeiba_race_id(jra_rid):
    s = str(jra_rid).strip()
    if len(s) == 16:
        return s[0:4] + s[8:16]
    return s

def fetch_netkeiba_result(jra_rid):
    nk_id = to_netkeiba_race_id(jra_rid)
    url = f"https://race.netkeiba.com/race/result.html?race_id={nk_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
        html = raw.decode("utf-8", errors="ignore")
    except Exception:
        return []

    rows = []
    for tr in re.findall(r"<tr[^>]*class=\"HorseList[^\"]*\"[^>]*>(.*?)</tr>", html, flags=re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)
        if len(tds) < 11:
            continue
        clean = [re.sub(r"<[^>]+>", "", x).strip() for x in tds]
        rank_s = clean[0]
        if not rank_s.isdigit():
            continue
        rank_i = int(rank_s)
        umaban_s = clean[2] if clean[2].isdigit() else (clean[1] if clean[1].isdigit() else "")
        if not umaban_s.isdigit():
            continue
        umaban_i = int(umaban_s)
        odds_f = np.nan
        for c in clean[6:13]:
            if re.match(r"^\d+\.\d+$", c):
                odds_f = float(c)
                break
        if np.isnan(odds_f):
            odds_f = 10.0
        rows.append({"race_id": jra_rid, "horse_num": umaban_i, "actual_rank": rank_i, "actual_odds": odds_f})
    return rows

if os.path.exists("prediction_history.csv"):
    all_hist = pd.read_csv("prediction_history.csv", dtype={"race_id": str, "horse_id": str})
    print("4. 過去の予測履歴と確定レース結果を自動照合中（DB＋netkeiba補完）...")
    sql_results = """
    SELECT
        kaisai_nen || kaisai_tsukihi || keibajo_code || kaisai_kai || kaisai_nichime || race_bango AS race_id,
        TRIM(ketto_toroku_bango) AS horse_id,
        kakutei_chakujun::integer AS actual_rank,
        tansho_odds::numeric / 10.0 AS actual_odds
    FROM jvd_se
    WHERE kaisai_nen >= '2026'
      AND kakutei_chakujun ~ '^[0-9]+$'
      AND kakutei_chakujun::integer >= 1;
    """
    with psycopg2.connect(**conn_params) as conn:
        res_df = pd.read_sql(sql_results, conn)

    merged_db = pd.merge(all_hist, res_df, on=["race_id", "horse_id"], how="inner")
    db_done_rids = set(merged_db["race_id"].unique())

    nk_cache_file = "netkeiba_results_cache.csv"
    if os.path.exists(nk_cache_file):
        nk_cache = pd.read_csv(nk_cache_file, dtype={"race_id": str})
    else:
        nk_cache = pd.DataFrame(columns=["race_id", "horse_num", "actual_rank", "actual_odds"])

    missing_rids = [r for r in all_hist["race_id"].unique() if r not in db_done_rids and r not in set(nk_cache["race_id"])]
    new_nk_rows = []
    for rid in missing_rids:
        fetched = fetch_netkeiba_result(rid)
        if fetched:
            new_nk_rows.extend(fetched)
        time.sleep(1.0)

    if new_nk_rows:
        nk_cache = pd.concat([nk_cache, pd.DataFrame(new_nk_rows)], ignore_index=True).drop_duplicates(["race_id", "horse_num"])
        nk_cache.to_csv(nk_cache_file, index=False, encoding="utf-8-sig")

    nk_only_cache = nk_cache[~nk_cache["race_id"].isin(db_done_rids)].copy()
    if len(nk_only_cache) > 0:
        all_hist["horse_num_int"] = pd.to_numeric(all_hist["horse_num"], errors="coerce").fillna(-1).astype(int)
        nk_only_cache["horse_num_int"] = pd.to_numeric(nk_only_cache["horse_num"], errors="coerce").fillna(-2).astype(int)
        merged_nk = pd.merge(
            all_hist[~all_hist["race_id"].isin(db_done_rids)],
            nk_only_cache[["race_id", "horse_num_int", "actual_rank", "actual_odds"]],
            on=["race_id", "horse_num_int"],
            how="inner"
        ).drop(columns=["horse_num_int"])
        merged_rev = pd.concat([merged_db, merged_nk], ignore_index=True)
    else:
        merged_rev = merged_db

    # 複勝・ワイド払戻金(jvd_hr)を結合（買い目印の回顧集計用）
    try:
        sql_hr = """
        SELECT
            kaisai_nen || kaisai_tsukihi || keibajo_code || kaisai_kai || kaisai_nichime || race_bango AS race_id,
            haraimodoshi_fukusho_1a, haraimodoshi_fukusho_1b,
            haraimodoshi_fukusho_2a, haraimodoshi_fukusho_2b,
            haraimodoshi_fukusho_3a, haraimodoshi_fukusho_3b,
            haraimodoshi_wide_1a, haraimodoshi_wide_1b,
            haraimodoshi_wide_2a, haraimodoshi_wide_2b,
            haraimodoshi_wide_3a, haraimodoshi_wide_3b
        FROM jvd_hr
        WHERE kaisai_nen >= '2026'
          AND keibajo_code BETWEEN '01' AND '10';
        """
        with psycopg2.connect(**conn_params) as conn:
            hr_df = pd.read_sql(sql_hr, conn)
        plc_map, wide_map = {}, {}
        for _, r in hr_df.iterrows():
            rid_h = str(r["race_id"]).strip()
            for idx_h in [1, 2, 3]:
                u = str(r.get(f"haraimodoshi_fukusho_{idx_h}a") or "").strip()
                p = str(r.get(f"haraimodoshi_fukusho_{idx_h}b") or "").strip()
                if u.isdigit() and p.isdigit():
                    plc_map[(rid_h, int(u))] = int(p) / 100.0
                wu = str(r.get(f"haraimodoshi_wide_{idx_h}a") or "").strip()
                wp = str(r.get(f"haraimodoshi_wide_{idx_h}b") or "").strip()
                if len(wu) == 4 and wu.isdigit() and wp.isdigit():
                    wide_map[(rid_h, f"{min(int(wu[:2]), int(wu[2:])):02d}-{max(int(wu[:2]), int(wu[2:])):02d}")] = int(wp) / 100.0
        merged_rev["place_odds"] = [
            plc_map.get((str(r["race_id"]), int(r["horse_num"])), 0.0) if pd.notna(r["horse_num"]) else 0.0
            for _, r in merged_rev.iterrows()
        ]
        # ワイド的中ペア文字列（例: "03-08:4.5|05-08:11.2"）をレース単位で保持
        race_wide_str = {}
        for (rid_w, pair_s), pay_v in wide_map.items():
            race_wide_str.setdefault(rid_w, []).append(f"{pair_s}:{pay_v}")
        merged_rev["wide_payouts"] = merged_rev["race_id"].map(lambda x: "|".join(race_wide_str.get(str(x), [])))
    except Exception:
        if "place_odds" not in merged_rev.columns:
            merged_rev["place_odds"] = 0.0
        if "wide_payouts" not in merged_rev.columns:
            merged_rev["wide_payouts"] = ""

    merged_rev.to_csv("review_results.csv", index=False, encoding="utf-8-sig")
    print(f"5. 回顧用照合データ 'review_results.csv' を更新完了（確定済: {merged_rev['race_id'].nunique()}レース / 内netkeiba補完: {merged_rev[~merged_rev['race_id'].isin(db_done_rids)]['race_id'].nunique()}R）")