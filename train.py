import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings("ignore")

def get_straight_length(row):
    p = str(row["place_code"])
    is_t = int(row["is_turf"]) == 1
    trk = str(row["track_code"])
    if not is_t:
        dirt_straight = {
            "01": 266.0, "02": 260.0, "03": 295.0, "04": 354.0, "05": 501.6,
            "06": 308.0, "07": 410.7, "08": 329.1, "09": 352.7, "10": 291.0
        }
        return dirt_straight.get(p, 330.0)
    if p == "04":
        return 658.7 if trk in ["12", "14", "16"] else 358.7
    if p == "08":
        return 403.7 if trk == "18" else 328.4
    if p == "09":
        return 473.6 if trk == "18" else 356.5
    turf_straight = {
        "01": 266.1, "02": 262.1, "03": 292.0, "05": 525.9,
        "06": 310.0, "07": 412.5, "10": 293.0
    }
    return turf_straight.get(p, 350.0)

def calc_class_tier(row):
    """JRA競走条件コード・グレードコードから明確なクラス序列（1〜8）を数値化"""
    g = str(row.get("grade_code", "")).strip()
    if g == "A": return 8.0  # G1
    if g == "B": return 7.5  # G2
    if g == "C": return 7.0  # G3
    if g == "D": return 6.5  # 重賞(格付なし)
    c = str(row.get("class_code", "")).strip()
    if c == "999": return 6.0  # OP / Listed
    if c == "016": return 5.0  # 3勝クラス
    if c == "010": return 4.0  # 2勝クラス
    if c == "005": return 3.0  # 1勝クラス
    if c in ["001", "002", "003", "004"]: return 2.0  # 未勝利・新馬
    return 3.0

def build_features(data, ref_stats=None):
    d = data.copy()
    d["date_str"] = d["year"].astype(str) + d["month_day"].astype(str).str.zfill(4)
    d["race_date"] = pd.to_datetime(d["date_str"], format="%Y%m%d", errors="coerce")

    # ① 京都競馬場改修（2023/04/22以降）の分離
    d["place_effective"] = np.where(
        (d["place_code"] == "08") & (d["race_date"] >= pd.Timestamp("2023-04-22")),
        "08_new",
        d["place_code"]
    )

    # ② コース物理特性（右左回り・小回り度・急坂度・直線距離）
    d["is_turf"] = (d["track_code"].astype(int) < 23).astype(int)
    d["is_left"] = d["place_code"].isin(["04", "05", "07"]).astype(int)
    small_places = d["place_code"].isin(["01", "02", "03", "10"])
    inner_tracks = d["place_code"].isin(["06", "08", "09"]) & (d["track_code"] == "17")
    d["is_small_turn"] = (small_places | inner_tracks).astype(int)
    slope_map = {"06": 2, "09": 2, "07": 2, "05": 1}
    d["slope_level"] = d["place_code"].map(slope_map).fillna(0).astype(int)
    d["straight_length"] = d.apply(get_straight_length, axis=1)

    def parse_time(t):
        if pd.isna(t):
            return np.nan
        t_str = str(t).strip().replace(".0", "").zfill(4)
        if not t_str.isdigit() or t_str == "0000":
            return np.nan
        return int(t_str[:-3]) * 60 + int(t_str[-3:]) / 10.0

    def parse_td(td):
        if pd.isna(td):
            return np.nan
        s = str(td).strip().replace(".0", "")
        if s in ["", "nan", "None"]:
            return np.nan
        try:
            return float(s) / 10.0
        except Exception:
            return np.nan

    d["finish_sec"] = d["finish_time_raw"].apply(parse_time) if "finish_time_raw" in d.columns else np.nan
    d["time_diff"] = d["time_diff_raw"].apply(parse_td) if "time_diff_raw" in d.columns else np.nan

    d["weight_diff_num"] = pd.to_numeric(d["weight_diff"], errors="coerce").fillna(0)
    d["ground_cond"] = np.where(d["is_turf"] == 1, d["turf_cond"], d["dirt_cond"])
    d["ground_cond"] = pd.to_numeric(d["ground_cond"], errors="coerce").fillna(1)
    d["is_heavy"] = (d["ground_cond"] >= 3).astype(int)
    d["kaisai_day"] = pd.to_numeric(d["kaisai_day"], errors="coerce").fillna(1)
    d["course_kubun"] = d["course_kubun"].fillna("A").astype(str).str.strip()
    d["dist_cat"] = pd.cut(d["distance"], bins=[0, 1399, 1799, 2199, 9999], labels=[0, 1, 2, 3]).astype(int)
    d["is_graded"] = d["grade_code"].astype(str).str.strip().isin(["A", "B", "C", "D"]).astype(int)
    d["class_tier"] = d.apply(calc_class_tier, axis=1)

    if ref_stats is None:
        cond_mean_map = d.groupby(["place_effective", "is_turf", "distance"])["finish_sec"].mean().to_dict()
    else:
        cond_mean_map = ref_stats["cond_mean_time"]

    d["cond_mean"] = d.set_index(["place_effective", "is_turf", "distance"]).index.map(cond_mean_map)
    # クラス補正を加味した真のスピード指数（上級条件ほど基準タイムが速いためクラス補正を加算）
    raw_spd = (d["cond_mean"] - d["finish_sec"]) * 10 + 50
    d["speed_index"] = raw_spd + (d["class_tier"] - 4.0) * 1.5

    c1 = pd.to_numeric(d.get("corner_1", np.nan), errors="coerce")
    c4 = pd.to_numeric(d.get("corner_4", np.nan), errors="coerce")
    d["pos_ratio"] = c4 / d["head_count"].clip(lower=1)
    d["pos_gain"] = (c1 - c4) / d["head_count"].clip(lower=1)  # 道中の押し上げ度

    f3 = pd.to_numeric(d.get("front_3f", np.nan), errors="coerce")
    l3_race = pd.to_numeric(d.get("race_last_3f", np.nan), errors="coerce")
    d["race_pace_diff"] = f3 - l3_race

    if "rank" in d.columns and d["rank"].notna().any():
        valid_res = d["rank"].notna()
        top3_pos = d[valid_res & (d["rank"] <= 3)].groupby("race_id")["pos_ratio"].mean()
        d["race_top3_pos"] = d["race_id"].map(top3_pos)
        d["pace_disadv_score"] = (d["pos_ratio"] - d["race_top3_pos"]).abs() * (1.0 / (d["rank"].fillna(10) + 1))

        d["last_3f_rank"] = d[valid_res].groupby("race_id")["last_3f"].rank(method="min")
        d["last_3f_rank_pct"] = d["last_3f_rank"] / d["head_count"].clip(lower=1)
        d["unlucky_gap"] = (d["rank"] - d["last_3f_rank"]).clip(lower=-5, upper=12)

        d["is_top3"] = (d["rank"] <= 3).astype(float)
        d["is_win"] = (d["rank"] == 1).astype(float)
        d["is_board"] = (d["rank"] <= 5).astype(float)
        d["is_big_loss"] = ((d["rank"] >= 10) | (d["time_diff"].fillna(0) >= 1.2)).astype(float)

        d["kire_perf"] = np.where(
            valid_res & (d["race_pace_diff"] > 0.3),
            (1.0 - d["last_3f_rank_pct"].fillna(0.5)) * 100.0 + (d["is_top3"] * 20.0),
            np.nan
        )
    else:
        d["pace_disadv_score"] = np.nan
        d["last_3f_rank"] = np.nan
        d["last_3f_rank_pct"] = np.nan
        d["unlucky_gap"] = np.nan
        d["is_top3"] = np.nan
        d["is_win"] = np.nan
        d["is_board"] = np.nan
        d["is_big_loss"] = np.nan
        d["kire_perf"] = np.nan

    # トラックバイアス（空データ・少量データでもKeyErrorにならない安全計算）
    d["is_front_pos"] = (d["pos_ratio"].fillna(0.5) <= 0.28).astype(int)
    d = d.sort_values(["place_code", "is_turf", "race_date", "race_id"]).reset_index(drop=True)
    valid_front = d[d["is_top3"].notna() & (d["is_front_pos"] == 1)]
    if len(valid_front) > 0:
        daily_bias = (
            valid_front.groupby(["place_code", "is_turf", "race_date"])["is_top3"]
            .mean()
            .reset_index(name="d_front_rate")
            .sort_values(["place_code", "is_turf", "race_date"])
        )
        daily_bias["bias_front_top3"] = daily_bias.groupby(["place_code", "is_turf"])["d_front_rate"].transform(
            lambda s: s.shift(1).rolling(4, min_periods=1).mean()
        )
        d = pd.merge(
            d,
            daily_bias[["place_code", "is_turf", "race_date", "bias_front_top3"]],
            on=["place_code", "is_turf", "race_date"],
            how="left"
        )
        d = d.sort_values(["place_code", "is_turf", "race_date", "race_id"]).reset_index(drop=True)
        d["bias_front_top3"] = d.groupby(["place_code", "is_turf"])["bias_front_top3"].ffill().fillna(0.28)
    else:
        d["bias_front_top3"] = 0.28

    # 馬ごとの時系列ソート
    sort_cols = ["horse_id", "race_date"] + (["is_upcoming"] if "is_upcoming" in d.columns else []) + ["race_id"]
    d = d.sort_values(sort_cols).reset_index(drop=True)
    g = d.groupby("horse_id")

    d["days_since_last"] = (d["race_date"] - g["race_date"].shift(1)).dt.days.fillna(60)
    d["impost_diff"] = d["impost"] - g["impost"].shift(1).fillna(d["impost"])
    d["dist_diff"] = d["distance"] - g["distance"].shift(1).fillna(d["distance"])
    d["jockey_change"] = (d["jockey_id"] != g["jockey_id"].shift(1)).astype(int)

    # ★ 新規精査1：クラス壁・昇級判定
    d["prev1_class_tier"] = g["class_tier"].shift(1).fillna(d["class_tier"])
    d["class_diff"] = d["class_tier"] - d["prev1_class_tier"]  # プラスなら昇級戦、マイナスなら降級・相手弱化
    d["is_class_up"] = (d["class_diff"] >= 0.5).astype(int)
    d["max_past_class"] = g["class_tier"].transform(lambda s: s.shift(1).expanding().max()).fillna(d["class_tier"])
    d["class_proven_gap"] = d["max_past_class"] - d["class_tier"]  # 過去に現クラス以上を経験済みか

    # ★ 新規精査2：異種馬場（芝⇄ダート替わり）判定
    d["prev1_is_turf"] = g["is_turf"].shift(1).fillna(d["is_turf"])
    d["surface_change"] = (d["is_turf"] != d["prev1_is_turf"]).astype(int)

    for i in [1, 2, 3]:
        d[f"prev{i}_rank"] = g["rank"].shift(i) if "rank" in d.columns else np.nan
        d[f"prev{i}_speed"] = g["speed_index"].shift(i)
        d[f"prev{i}_time_diff"] = g["time_diff"].shift(i)
        d[f"prev{i}_last_3f"] = g["last_3f"].shift(i) if "last_3f" in d.columns else np.nan
        d[f"prev{i}_last_3f_rank"] = g["last_3f_rank"].shift(i)
        d[f"prev{i}_pos_ratio"] = g["pos_ratio"].shift(i)
        d[f"prev{i}_pace_disadv"] = g["pace_disadv_score"].shift(i)
        d[f"prev{i}_unlucky"] = g["unlucky_gap"].shift(i)
        d[f"prev{i}_big_loss"] = g["is_big_loss"].shift(i)

    d["avg3_rank"] = d[["prev1_rank", "prev2_rank", "prev3_rank"]].mean(axis=1)
    d["best3_rank"] = d[["prev1_rank", "prev2_rank", "prev3_rank"]].min(axis=1)
    d["avg2_rank"] = d[["prev1_rank", "prev2_rank"]].mean(axis=1)
    d["avg3_speed"] = d[["prev1_speed", "prev2_speed", "prev3_speed"]].mean(axis=1)
    d["max3_speed"] = d[["prev1_speed", "prev2_speed", "prev3_speed"]].max(axis=1)
    d["avg3_time_diff"] = d[["prev1_time_diff", "prev2_time_diff", "prev3_time_diff"]].mean(axis=1)
    d["min3_time_diff"] = d[["prev1_time_diff", "prev2_time_diff", "prev3_time_diff"]].min(axis=1)
    d["avg3_last3f_rank"] = d[["prev1_last_3f_rank", "prev2_last_3f_rank", "prev3_last_3f_rank"]].mean(axis=1)
    d["avg3_pos_ratio"] = d[["prev1_pos_ratio", "prev2_pos_ratio", "prev3_pos_ratio"]].mean(axis=1)
    d["avg3_pace_disadv"] = d[["prev1_pace_disadv", "prev2_pace_disadv", "prev3_pace_disadv"]].mean(axis=1)
    d["avg3_unlucky"] = d[["prev1_unlucky", "prev2_unlucky", "prev3_unlucky"]].mean(axis=1)

    # ★ 新規精査3：近走の安定度・大敗ペナルティ・キャリア勝率/複勝率
    d["recent3_big_loss_cnt"] = d[["prev1_big_loss", "prev2_big_loss", "prev3_big_loss"]].sum(axis=1)
    d["career_races"] = g.cumcount()
    d["career_win_rate"] = g["is_win"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0.08)
    d["career_top3_rate"] = g["is_top3"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0.22)
    d["career_board_rate"] = g["is_board"].transform(lambda s: s.shift(1).expanding().mean()).fillna(0.35)

    # ★ 新規精査4：同馬場（芝/ダート別）での実績（ダート好走馬が芝で過大評価されるのを防止）
    d["horse_surf_speed"] = d.groupby(["horse_id", "is_turf"])["speed_index"].transform(lambda s: s.shift(1).expanding().mean())
    d["horse_surf_top3"] = d.groupby(["horse_id", "is_turf"])["is_top3"].transform(lambda s: s.shift(1).expanding().mean())

    d["horse_kire_score"] = g["kire_perf"].transform(lambda s: s.shift(1).expanding().mean()).fillna(50.0)

    race_level_map = d.groupby("race_id")["avg3_speed"].mean()
    d["curr_race_level"] = d["race_id"].map(race_level_map)
    d["prev1_race_level"] = g["curr_race_level"].shift(1)

    d["horse_turn_speed"] = d.groupby(["horse_id", "is_turf", "is_left"])["speed_index"].transform(lambda s: s.shift(1).expanding().mean())
    d["horse_slope_speed"] = d.groupby(["horse_id", "is_turf", "slope_level"])["speed_index"].transform(lambda s: s.shift(1).expanding().mean())
    d["horse_dist_top3"] = d.groupby(["horse_id", "is_turf", "dist_cat"])["is_top3"].transform(lambda s: s.shift(1).expanding().mean())
    d["horse_place_top3"] = d.groupby(["horse_id", "is_turf", "place_code"])["is_top3"].transform(lambda s: s.shift(1).expanding().mean())

    # レース全体のペース予測（先行馬割合）
    d["is_horse_front"] = (d["avg3_pos_ratio"].fillna(0.5) <= 0.28).astype(int)
    rg = d.groupby("race_id")
    d["race_front_runners"] = rg["is_horse_front"].transform("sum")
    d["race_front_ratio"] = d["race_front_runners"] / d["head_count"].clip(lower=1)

    slow_prob = (0.35 - d["race_front_ratio"]).clip(lower=0.0, upper=0.35) / 0.35
    d["pace_fit_slow_kire"] = slow_prob * d["horse_kire_score"]
    d["pace_fit_slow_front"] = slow_prob * (1.0 - d["avg3_pos_ratio"].fillna(0.5)) * 100.0

    if ref_stats is None:
        sire_cond_stats = d[d["is_top3"].notna()].groupby(["sire_id", "is_turf", "slope_level", "is_heavy"])["is_top3"].mean().to_dict()
        sire_dist_stats = d[d["is_top3"].notna()].groupby(["sire_id", "is_turf", "dist_cat"])["is_top3"].mean().to_dict()
    else:
        sire_cond_stats = ref_stats["sire_cond_stats"]
        sire_dist_stats = ref_stats["sire_dist_stats"]

    d["sire_cond_rate"] = d.set_index(["sire_id", "is_turf", "slope_level", "is_heavy"]).index.map(sire_cond_stats).fillna(0.22)
    d["sire_dist_rate"] = d.set_index(["sire_id", "is_turf", "dist_cat"]).index.map(sire_dist_stats).fillna(0.22)

    rg = d.groupby("race_id")
    d["rel_avg3_speed"] = d["avg3_speed"] - rg["avg3_speed"].transform("mean")
    d["rel_max3_speed"] = d["max3_speed"] - rg["max3_speed"].transform("mean")
    d["rel_surf_speed"] = d["horse_surf_speed"] - rg["horse_surf_speed"].transform("mean")
    d["rel_impost"] = d["impost"] - rg["impost"].transform("mean")
    d["rel_sire_cond"] = d["sire_cond_rate"] - rg["sire_cond_rate"].transform("mean")
    d["rel_top3_rate"] = d["career_top3_rate"] - rg["career_top3_rate"].transform("mean")

    # 6大要素の個別スコア（回顧タブ分析用）
    kire_rank_factor = (10.0 - d["avg3_last3f_rank"].fillna(6.0)).clip(lower=0)
    d["score_speed"] = d["horse_surf_speed"].fillna(d["avg3_speed"]).fillna(45) + (d["straight_length"] / 100.0) * kire_rank_factor * 0.4
    d["score_course"] = d["horse_turn_speed"].fillna(d["score_speed"]) * 0.4 + d["horse_slope_speed"].fillna(d["score_speed"]) * 0.4 + d["horse_dist_top3"].fillna(0.2) * 50.0
    d["score_pace"] = (
        d["pace_fit_slow_kire"] * 0.4
        + d["pace_fit_slow_front"] * 0.3
        + d["avg3_pace_disadv"].fillna(0) * 80.0
        + d["avg3_unlucky"].fillna(0) * 2.5
    )
    d["score_level"] = d["prev1_race_level"].fillna(45) - d["prev1_time_diff"].fillna(1.0) * 10.0 - d["is_class_up"] * 3.0
    d["score_blood"] = (d["sire_cond_rate"] + d["sire_dist_rate"]) * 50.0

    stats_out = {
        "cond_mean_time": cond_mean_map,
        "sire_cond_stats": sire_cond_stats,
        "sire_dist_stats": sire_dist_stats
    }
    return d, stats_out

def eval_model_metrics(df_val, m_win, m_place, cols, label_name):
    v = df_val.copy()
    p_win = m_win.predict_proba(v[cols])[:, 1]
    p_plc = m_place.predict_proba(v[cols])[:, 1]

    eps = 1e-15
    p_clip = np.clip(p_win, eps, 1 - eps)
    logloss = -np.mean(v["target_win"] * np.log(p_clip) + (1 - v["target_win"]) * np.log(1 - p_clip))

    v["raw_win"] = p_win
    v["raw_place"] = p_plc
    v["ai_win_rate"] = v["raw_win"] / v.groupby("race_id")["raw_win"].transform("sum") * 100.0
    v["ai_place_rate"] = v["raw_place"] / v.groupby("race_id")["raw_place"].transform("sum") * 300.0
    v["ev"] = (v["ai_win_rate"] / 100.0) * v["odds"]

    top_win = v.loc[v.groupby("race_id")["ai_win_rate"].idxmax()]
    win_hit = top_win["target_win"].mean() * 100.0
    win_roi = (top_win[top_win["target_win"] == 1]["odds"].sum() / len(top_win)) * 100.0
    top_plc = v.loc[v.groupby("race_id")["ai_place_rate"].idxmax()]
    plc_hit = top_plc["target_place"].mean() * 100.0

    graded_top = top_win[top_win["is_graded"] == 1]
    g_roi = (graded_top[graded_top["target_win"] == 1]["odds"].sum() / max(len(graded_top), 1)) * 100.0

    ev_plus = v[v["ev"] >= 1.0]
    ev_roi = (ev_plus[ev_plus["target_win"] == 1]["odds"].sum() / max(len(ev_plus), 1)) * 100.0

    return {
        "学習範囲": label_name,
        "LogLoss(低い程良)": round(logloss, 5),
        "1位勝率": f"{win_hit:.1f}%",
        "1位単回収": f"{win_roi:.1f}%",
        "重賞単回収": f"{g_roi:.1f}%",
        "期待値1.0+回収": f"{ev_roi:.1f}%",
        "複勝軸3着内": f"{plc_hit:.1f}%"
    }

if __name__ == "__main__":
    print("1. 生データ (raw_data.csv) を読み込み中...")
    df = pd.read_csv(
        "raw_data.csv",
        dtype={
            "race_id": str, "horse_id": str,
            "place_code": str, "track_code": str, "grade_code": str, "class_code": str, "course_kubun": str,
            "jockey_id": str, "trainer_id": str, "sire_id": str, "bms_id": str
        }
    )

    print("2. Ver.3.0（クラス壁・同馬場適性・近走安定度精査）特徴量を生成中...")
    df_feat, ref_stats = build_features(df)
    df_feat = df_feat[df_feat["rank"].notna() & (df_feat["rank"] >= 1)].copy()

    cat_cols = ["place_effective", "course_kubun", "sex_code", "grade_code", "class_code", "weight_type", "jockey_id", "trainer_id", "sire_id", "bms_id"]
    for c in cat_cols:
        df_feat[c] = df_feat[c].fillna("unknown").astype("category")

    feature_cols_v3 = [
        "place_effective", "kaisai_day", "course_kubun", "distance", "is_turf", "ground_cond", "is_heavy",
        "is_left", "is_small_turn", "slope_level", "dist_cat",
        "grade_code", "class_code", "class_tier", "weight_type", "head_count",
        "bracket_num", "horse_num", "sex_code", "age", "impost", "jockey_id", "trainer_id", "jockey_change",
        "horse_weight", "weight_diff_num", "sire_id", "bms_id",
        "days_since_last", "impost_diff", "dist_diff",
        "class_diff", "is_class_up", "class_proven_gap", "surface_change",
        "prev1_rank", "prev2_rank", "prev3_rank", "avg3_rank", "avg2_rank", "best3_rank",
        "prev1_speed", "prev2_speed", "avg3_speed", "max3_speed",
        "prev1_time_diff", "avg3_time_diff", "min3_time_diff", "prev1_last_3f", "avg3_last3f_rank", "avg3_pos_ratio",
        "prev1_pace_disadv", "avg3_pace_disadv", "prev1_unlucky", "avg3_unlucky",
        "recent3_big_loss_cnt", "career_races", "career_win_rate", "career_top3_rate", "career_board_rate",
        "horse_surf_speed", "horse_surf_top3",
        "prev1_race_level", "horse_turn_speed", "horse_slope_speed", "horse_dist_top3", "horse_place_top3",
        "sire_cond_rate", "sire_dist_rate",
        "rel_avg3_speed", "rel_max3_speed", "rel_surf_speed", "rel_impost", "rel_sire_cond", "rel_top3_rate"
    ]

    df_feat["target_win"] = (df_feat["rank"] == 1).astype(int)
    df_feat["target_place"] = (df_feat["rank"] <= 3).astype(int)

    is_new_kyoto = (df_feat["place_effective"] == "08_new")
    df_feat["sample_weight"] = np.where(
        is_new_kyoto, 1.5,
        np.where(df_feat["year"] >= 2025, 1.3, 1.0)
    )

    test_start = pd.Timestamp("2026-09-01")
    test_2026_df = df_feat[df_feat["race_date"] >= test_start].copy()

    train_old = df_feat[df_feat["year"] <= 2024].copy()
    train_new = df_feat[df_feat["race_date"] < test_start].copy()
    val_split = pd.Timestamp("2026-06-01")
    sub_tr_new = train_new[train_new["race_date"] < val_split]
    sub_va_new = train_new[train_new["race_date"] >= val_split]

    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.025,
        "num_leaves": 31,
        "min_child_samples": 40,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "random_state": 42,
        "verbose": -1
    }

    print(f"3. 2026年秋競馬（{test_start.strftime('%Y-%m-%d')}〜 / {test_2026_df['race_id'].nunique()}R）を共通テストとして精度検証中...")

    m_win_old = lgb.LGBMClassifier(**lgb_params, n_estimators=1200)
    m_win_old.fit(
        train_old[feature_cols_v3], train_old["target_win"],
        sample_weight=train_old["sample_weight"],
        eval_set=[(test_2026_df[feature_cols_v3], test_2026_df["target_win"])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    m_plc_old = lgb.LGBMClassifier(**lgb_params, n_estimators=1200)
    m_plc_old.fit(
        train_old[feature_cols_v3], train_old["target_place"],
        sample_weight=train_old["sample_weight"],
        eval_set=[(test_2026_df[feature_cols_v3], test_2026_df["target_place"])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    probe_win = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
    probe_win.fit(
        sub_tr_new[feature_cols_v3], sub_tr_new["target_win"],
        sample_weight=sub_tr_new["sample_weight"],
        eval_set=[(sub_va_new[feature_cols_v3], sub_va_new["target_win"])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    iter_w = max(150, int(probe_win.best_iteration_ * 1.1))

    probe_plc = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
    probe_plc.fit(
        sub_tr_new[feature_cols_v3], sub_tr_new["target_place"],
        sample_weight=sub_tr_new["sample_weight"],
        eval_set=[(sub_va_new[feature_cols_v3], sub_va_new["target_place"])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    iter_p = max(150, int(probe_plc.best_iteration_ * 1.1))

    m_win_new = lgb.LGBMClassifier(**lgb_params, n_estimators=iter_w)
    m_win_new.fit(train_new[feature_cols_v3], train_new["target_win"], sample_weight=train_new["sample_weight"])

    m_plc_new = lgb.LGBMClassifier(**lgb_params, n_estimators=iter_p)
    m_plc_new.fit(train_new[feature_cols_v3], train_new["target_place"], sample_weight=train_new["sample_weight"])

    res_old = eval_model_metrics(test_2026_df, m_win_old, m_plc_old, feature_cols_v3, "旧範囲 (〜2024年学習)")
    res_new = eval_model_metrics(test_2026_df, m_win_new, m_plc_new, feature_cols_v3, "新範囲 (〜2026年8月学習)")
    comp_df = pd.DataFrame([res_old, res_new])

    print("\n=========== 【2026年秋レース 学習範囲比較テスト (2026/09〜)】 ===========")
    print(comp_df.to_string(index=False))
    print("==========================================================================")

    max_date = df_feat["race_date"].max()
    print(f"\n4. 本番用モデルを全期間データ（〜{max_date.strftime('%Y-%m-%d')} / {len(df_feat):,}行）でフル学習中...")
    m_win_prod = lgb.LGBMClassifier(**lgb_params, n_estimators=iter_w)
    m_win_prod.fit(df_feat[feature_cols_v3], df_feat["target_win"], sample_weight=df_feat["sample_weight"])

    m_plc_prod = lgb.LGBMClassifier(**lgb_params, n_estimators=iter_p)
    m_plc_prod.fit(df_feat[feature_cols_v3], df_feat["target_place"], sample_weight=df_feat["sample_weight"])

    artifacts = {
        "model_win": m_win_prod,
        "model_place": m_plc_prod,
        "feature_cols": feature_cols_v3,
        "ref_stats": ref_stats,
        "cat_dtypes": {c: df_feat[c].dtype for c in cat_cols}
    }
    joblib.dump(artifacts, "keiba_models.pkl")
    print("5. 完了！過去走精査を強化した最新モデル 'keiba_models.pkl' を保存しました。")