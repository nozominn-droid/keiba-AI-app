import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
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
    g = str(row.get("grade_code", "")).strip()
    if g == "A": return 8.0
    if g == "B": return 7.5
    if g == "C": return 7.0
    if g == "D": return 6.5
    c = str(row.get("class_code", "")).strip()
    if c == "999": return 6.0
    if c == "016": return 5.0
    if c == "010": return 4.0
    if c == "005": return 3.0
    if c in ["001", "002", "003", "004"]: return 2.0
    return 3.0

def build_features(data, ref_stats=None):
    d = data.copy()
    d["date_str"] = d["year"].astype(str) + d["month_day"].astype(str).str.zfill(4)
    d["race_date"] = pd.to_datetime(d["date_str"], format="%Y%m%d", errors="coerce")

    d["place_effective"] = np.where(
        (d["place_code"] == "08") & (d["race_date"] >= pd.Timestamp("2023-04-22")),
        "08_new",
        d["place_code"]
    )

    d["is_turf"] = (d["track_code"].astype(int) < 23).astype(int)
    d["is_left"] = d["place_code"].isin(["04", "05", "07"]).astype(int)
    small_places = d["place_code"].isin(["01", "02", "03", "10"])
    inner_tracks = d["place_code"].isin(["06", "08", "09"]) & (d["track_code"] == "17")
    d["is_small_turn"] = (small_places | inner_tracks).astype(int)
    slope_map = {"06": 2, "09": 2, "07": 2, "05": 1}
    d["slope_level"] = d["place_code"].map(slope_map).fillna(0).astype(int)
    d["straight_length"] = d.apply(get_straight_length, axis=1)

    p = d["place_code"].astype(str)
    trk = d["track_code"].astype(str)
    dist = pd.to_numeric(d["distance"], errors="coerce").fillna(1600)
    is_t = d["is_turf"] == 1

    # ワンターン vs 複数ターン
    turf_oneturn = is_t & (
        ((p == "05") & dist.between(1400, 1800)) |
        ((p == "04") & (trk.isin(["12", "14", "16"])) & dist.between(1400, 1800)) |
        ((p.isin(["08", "09"])) & (trk == "18") & dist.between(1400, 1800)) |
        (dist <= 1200)
    )
    dirt_oneturn = (~is_t) & (
        ((p == "05") & dist.between(1300, 1600)) |
        ((p.isin(["07", "08", "09"])) & (dist == 1400)) |
        ((p == "04") & (dist == 1200))
    )
    d["is_oneturn"] = (turf_oneturn | dirt_oneturn).astype(int)

    # 直線3分類（0:ショート / 1:急坂×ロング / 2:平坦・緩坂超ロング）
    long_flat = is_t & (
        (p == "05") |
        ((p == "04") & (trk.isin(["12", "14", "16"]))) |
        ((p == "08") & (trk == "18"))
    )
    long_slope = (
        (is_t & ((p == "07") | ((p == "09") & (trk == "18")))) |
        ((~is_t) & (p.isin(["05", "07"])))
    )
    d["straight_type"] = np.where(long_flat, 2, np.where(long_slope, 1, 0)).astype(int)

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
    d["age_capped"] = pd.to_numeric(d["age"], errors="coerce").fillna(4).clip(upper=5)

    if ref_stats is None:
        cond_mean_map = d.groupby(["place_effective", "is_turf", "distance"])["finish_sec"].mean().to_dict()
    else:
        cond_mean_map = ref_stats["cond_mean_time"]

    d["cond_mean"] = d.set_index(["place_effective", "is_turf", "distance"]).index.map(cond_mean_map)
    raw_spd = (d["cond_mean"] - d["finish_sec"]) * 10 + 50
    d["speed_index"] = raw_spd + (d["class_tier"] - 4.0) * 1.5

    c1 = pd.to_numeric(d.get("corner_1", np.nan), errors="coerce")
    c4 = pd.to_numeric(d.get("corner_4", np.nan), errors="coerce")
    d["pos_ratio"] = c4 / d["head_count"].clip(lower=1)
    d["pos_gain"] = (c1 - c4) / d["head_count"].clip(lower=1)

    f3 = pd.to_numeric(d.get("front_3f", np.nan), errors="coerce")
    l3_race = pd.to_numeric(d.get("race_last_3f", np.nan), errors="coerce")
    d["race_pace_diff"] = f3 - l3_race
    d["pci"] = np.where((f3 > 0) & (l3_race > 0), (l3_race / f3) * 50.0, 50.0)

    # 【第1階層】同時期（直前28日間・同場・同芝ダ・同距離・同馬場状態）の基準時計レベル指数
    valid_t = d[d["finish_sec"].notna() & (d["rank"] <= 3)].copy()
    if len(valid_t) > 0:
        race_summary = (
            valid_t.groupby(["race_id", "place_effective", "is_turf", "distance", "ground_cond", "race_date", "class_tier"])
            ["finish_sec"].mean()
            .reset_index(name="top3_avg_sec")
            .sort_values("race_date")
        )
        race_summary["op_equiv_sec"] = race_summary["top3_avg_sec"] - (6.5 - race_summary["class_tier"]) * 0.35
        ref_op_map = {}
        for (pe, it, dist_v, gc), grp in race_summary.groupby(["place_effective", "is_turf", "distance", "ground_cond"]):
            dates = grp["race_date"].values
            op_secs = grp["op_equiv_sec"].values
            rids = grp["race_id"].values
            for i in range(len(grp)):
                dt_diff = (dates[i] - dates) / np.timedelta64(1, "D")
                mask = (dt_diff >= 0) & (dt_diff <= 28) & (rids != rids[i])
                if mask.any():
                    ref_op_map[rids[i]] = float(np.median(op_secs[mask]))
        d["period_op_ref_sec"] = d["race_id"].map(ref_op_map)
    else:
        d["period_op_ref_sec"] = np.nan

    d["period_level_sec_diff"] = np.where(
        d["period_op_ref_sec"].notna() & d["finish_sec"].notna(),
        d["period_op_ref_sec"] - d["finish_sec"],
        (d["cond_mean"] - d["finish_sec"]) - (6.5 - d["class_tier"]) * 0.35
    )
    front_overpace = np.clip(-d["race_pace_diff"].fillna(0) - 1.2, 0.0, 3.0)
    d["true_period_level_idx"] = np.where(
        d["finish_sec"].notna(),
        50.0 + d["period_level_sec_diff"] * 10.0 - front_overpace * 1.5,
        np.nan
    )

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

        slow_back_bonus = np.where(
            valid_res & (d["pci"] >= 54.0) & (d["pos_ratio"] >= 0.65) & (d["last_3f_rank"] <= 2),
            0.25, 0.0
        )
        fast_front_bonus = np.where(
            valid_res & (d["pci"] <= 47.0) & (d["pos_ratio"] <= 0.25) & (d["rank"] <= 5),
            0.20, 0.0
        )
        winner_l3f = d[valid_res & (d["rank"] == 1)].set_index("race_id")["last_3f"].to_dict()
        d["winner_l3f"] = d["race_id"].map(winner_l3f)
        blocked_bonus = np.where(
            valid_res & (d["rank"] >= 2) & (d["time_diff"] <= 0.4) & ((d["winner_l3f"] - d["last_3f"]) >= 0.4),
            0.15, 0.0
        )
        total_bonus = np.maximum.reduce([slow_back_bonus, fast_front_bonus, blocked_bonus])
        d["adj_time_diff"] = np.where(
            ~valid_res,
            np.nan,
            np.where(d["rank"] == 1, 0.0, (d["time_diff"] - total_bonus).clip(lower=-0.05, upper=2.5))
        )

        # 【第2階層】当日トラックバイアス逆行補正（content_adj_td）
        day_bias_pos = (
            d[valid_res & (d["rank"] <= 3)]
            .groupby(["place_code", "is_turf", "race_date"])["pos_ratio"]
            .mean()
            .reset_index(name="day_winner_pos_mean")
        )
        d = pd.merge(d, day_bias_pos, on=["place_code", "is_turf", "race_date"], how="left")
        bias_counter = np.zeros(len(d), dtype=float)
        v_mask = d["rank"].notna() & d["day_winner_pos_mean"].notna() & d["pos_ratio"].notna()
        front_day = v_mask & (d["day_winner_pos_mean"] <= 0.33)
        back_day = v_mask & (d["day_winner_pos_mean"] >= 0.50)

        bias_counter += np.where(front_day & (d["pos_ratio"] >= 0.55) & (d["time_diff"].fillna(9) <= 0.7), 0.25, 0.0)
        bias_counter += np.where(back_day & (d["pos_ratio"] <= 0.25) & (d["time_diff"].fillna(9) <= 0.7), 0.22, 0.0)
        bias_counter -= np.where(front_day & (d["pos_ratio"] <= 0.20) & (d["bracket_num"] <= 3) & (d["rank"] <= 3), 0.18, 0.0)

        d["content_adj_td"] = np.where(
            ~d["rank"].notna(),
            np.nan,
            (d["adj_time_diff"] - bias_counter).clip(lower=-0.25, upper=2.5)
        )

        vr = d[valid_res & (d["rank"] >= 1)].copy().sort_values(["horse_id", "race_date", "race_id"])
        hg_vr = vr.groupby("horse_id")
        vr["cum_runs"] = hg_vr.cumcount() + 1
        vr["cum_fuku"] = hg_vr["is_top3"].cumsum()
        race_member_lvl = vr.groupby("race_id").apply(
            lambda g: (g["cum_fuku"].sum() / g["cum_runs"].sum()) if g["cum_runs"].sum() > 0 else 0.22
        ).to_dict()
        vr["race_true_level"] = vr["race_id"].map(race_member_lvl).fillna(0.22)
        vr["next_fuku"] = hg_vr["is_top3"].shift(-1)
        r_sorted = vr.sort_values(["race_id", "rank"])
        _nf_s = r_sorted.groupby("race_id")["next_fuku"].shift(1)
        _nf_c = _nf_s.notna().groupby(r_sorted["race_id"]).cumsum()
        _nf_sum = _nf_s.fillna(0.0).groupby(r_sorted["race_id"]).cumsum()
        r_sorted["beaten_next_fuku"] = np.where(_nf_c > 0, _nf_sum / _nf_c, np.nan)
        lvl_map = r_sorted.set_index(["race_id", "horse_id"])[["beaten_next_fuku", "race_true_level"]]
        d = d.set_index(["race_id", "horse_id"])
        for col in ["beaten_next_fuku", "race_true_level"]:
            if col in d.columns:
                d.drop(columns=[col], inplace=True)
        d = d.join(lvl_map, how="left").reset_index()
    else:
        for col in ["pace_disadv_score", "last_3f_rank", "last_3f_rank_pct", "unlucky_gap",
                    "is_top3", "is_win", "is_board", "is_big_loss", "kire_perf",
                    "adj_time_diff", "content_adj_td", "beaten_next_fuku", "race_true_level"]:
            d[col] = np.nan

    # トラックバイアス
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
        _db_s = daily_bias.groupby(["place_code", "is_turf"])["d_front_rate"].shift(1)
        daily_bias["bias_front_top3"] = _db_s.groupby([daily_bias["place_code"], daily_bias["is_turf"]]).rolling(4, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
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

    # 騎手勝率（累積過去成績：リークなし）
    d = d.sort_values(["jockey_id", "race_date", "race_id"]).reset_index(drop=True)
    _jw_s = d["is_win"].groupby(d["jockey_id"]).shift(1)
    _jc = _jw_s.notna().groupby(d["jockey_id"]).cumsum()
    _jw_sum = _jw_s.fillna(0.0).groupby(d["jockey_id"]).cumsum()
    d["jockey_win_rate"] = (_jw_sum + 30.0 * 0.075) / (_jc + 30.0)

    # 馬ごとの時系列ソート
    sort_cols = ["horse_id", "race_date"] + (["is_upcoming"] if "is_upcoming" in d.columns else []) + ["race_id"]
    d = d.sort_values(sort_cols).reset_index(drop=True)
    g = d.groupby("horse_id")

    d["days_since_last"] = (d["race_date"] - g["race_date"].shift(1)).dt.days.fillna(60)
    is_fresh = (d["days_since_last"] >= 60).astype(int)
    d["layoff_spell"] = is_fresh.groupby(d["horse_id"]).cumsum()
    d["run_since_layoff"] = d.groupby(["horse_id", "layoff_spell"]).cumcount() + 1

    d["impost_diff"] = d["impost"] - g["impost"].shift(1).fillna(d["impost"])
    d["dist_diff"] = d["distance"] - g["distance"].shift(1).fillna(d["distance"])

    d["prev1_class_tier"] = g["class_tier"].shift(1).fillna(d["class_tier"])
    d["class_diff"] = d["class_tier"] - d["prev1_class_tier"]
    d["is_class_up"] = (d["class_diff"] >= 0.5).astype(int)
    _cls_s = g["class_tier"].shift(1)
    d["max_past_class"] = _cls_s.groupby(d["horse_id"]).cummax().fillna(d["class_tier"])
    d["class_proven_gap"] = d["max_past_class"] - d["class_tier"]

    d["prev1_is_turf"] = g["is_turf"].shift(1).fillna(d["is_turf"])
    d["surface_change"] = (d["is_turf"] != d["prev1_is_turf"]).astype(int)

    # 鞍上強化・条件替わり特徴量
    prev1_jockey_wr = g["jockey_win_rate"].shift(1).fillna(d["jockey_win_rate"])
    d["jockey_upgrade_diff"] = d["jockey_win_rate"] - prev1_jockey_wr
    d["is_jockey_change"] = (d["jockey_id"] != g["jockey_id"].shift(1).fillna(d["jockey_id"])).astype(int)

    prev1_brk = g["bracket_num"].shift(1).fillna(5)
    prev2_brk = g["bracket_num"].shift(2).fillna(5)
    d["dirt_inner_sand_risk"] = np.where(
        (d["is_turf"] == 0) & (d["bracket_num"] <= 2) & (prev1_brk >= 4) & (prev2_brk >= 4),
        1, 0
    )

    prev1_pci = g["pci"].shift(1).fillna(50.0)
    prev1_pos = g["pos_ratio"].shift(1).fillna(0.5)
    d["dist_cut_plus"] = np.where((d["dist_diff"] <= -200) & (prev1_pci <= 48.5) & (prev1_pos <= 0.35), 1, 0)
    d["dist_ext_minus"] = np.where((d["dist_diff"] >= 200) & (prev1_pci >= 52.5) & (prev1_pos <= 0.25), 1, 0)
    d["heavy_impost_jump"] = (d["impost_diff"] >= 2.0).astype(int)

    for i in [1, 2, 3]:
        d[f"prev{i}_rank"] = g["rank"].shift(i) if "rank" in d.columns else np.nan
        d[f"prev{i}_speed"] = g["speed_index"].shift(i)
        d[f"prev{i}_time_diff"] = g["time_diff"].shift(i)
        d[f"prev{i}_adj_td"] = g["adj_time_diff"].shift(i)
        d[f"prev{i}_content_td"] = g["content_adj_td"].shift(i)
        d[f"prev{i}_period_lvl"] = g["true_period_level_idx"].shift(i)
        d[f"prev{i}_last_3f"] = g["last_3f"].shift(i) if "last_3f" in d.columns else np.nan
        d[f"prev{i}_last_3f_rank"] = g["last_3f_rank"].shift(i)
        d[f"prev{i}_pos_ratio"] = g["pos_ratio"].shift(i)
        d[f"prev{i}_pace_disadv"] = g["pace_disadv_score"].shift(i)
        d[f"prev{i}_unlucky"] = g["unlucky_gap"].shift(i)
        d[f"prev{i}_big_loss"] = g["is_big_loss"].shift(i)
        d[f"prev{i}_true_lvl"] = g["race_true_level"].shift(i)
        d[f"prev{i}_beaten_fuku"] = g["beaten_next_fuku"].shift(i)

    d["avg3_rank"] = d[["prev1_rank", "prev2_rank", "prev3_rank"]].mean(axis=1)
    d["best3_rank"] = d[["prev1_rank", "prev2_rank", "prev3_rank"]].min(axis=1)
    d["avg2_rank"] = d[["prev1_rank", "prev2_rank"]].mean(axis=1)
    d["avg3_speed"] = d[["prev1_speed", "prev2_speed", "prev3_speed"]].mean(axis=1)
    d["max3_speed"] = d[["prev1_speed", "prev2_speed", "prev3_speed"]].max(axis=1)
    _spd_s = g["speed_index"].shift(1)
    d["peak5_speed"] = _spd_s.groupby(d["horse_id"]).rolling(5, min_periods=1).max().reset_index(level=0, drop=True)

    clean_spd = pd.Series(np.where(d["time_diff"].fillna(0) < 1.5, d["speed_index"], np.nan), index=d.index)
    _cs_s = clean_spd.groupby(d["horse_id"]).shift(1)
    _cs_c = _cs_s.notna().groupby(d["horse_id"]).cumsum()
    _cs_sum = _cs_s.fillna(0.0).groupby(d["horse_id"]).cumsum()
    d["clean_avg_speed"] = np.where(_cs_c > 0, _cs_sum / _cs_c, np.nan)

    d["avg3_time_diff"] = d[["prev1_time_diff", "prev2_time_diff", "prev3_time_diff"]].mean(axis=1)
    d["min3_time_diff"] = d[["prev1_time_diff", "prev2_time_diff", "prev3_time_diff"]].min(axis=1)
    d["avg3_adj_td"] = d[["prev1_adj_td", "prev2_adj_td", "prev3_adj_td"]].mean(axis=1)
    d["min3_adj_td"] = d[["prev1_adj_td", "prev2_adj_td", "prev3_adj_td"]].min(axis=1)
    d["avg3_content_td"] = d[["prev1_content_td", "prev2_content_td", "prev3_content_td"]].mean(axis=1)
    d["min3_content_td"] = d[["prev1_content_td", "prev2_content_td", "prev3_content_td"]].min(axis=1)
    d["avg3_period_lvl"] = d[["prev1_period_lvl", "prev2_period_lvl", "prev3_period_lvl"]].mean(axis=1)
    d["max3_period_lvl"] = d[["prev1_period_lvl", "prev2_period_lvl", "prev3_period_lvl"]].max(axis=1)
    d["avg3_true_lvl"] = d[["prev1_true_lvl", "prev2_true_lvl", "prev3_true_lvl"]].mean(axis=1)
    d["avg3_beaten_fuku"] = d[["prev1_beaten_fuku", "prev2_beaten_fuku", "prev3_beaten_fuku"]].mean(axis=1).fillna(0.22)

    d["avg3_last3f_rank"] = d[["prev1_last_3f_rank", "prev2_last_3f_rank", "prev3_last_3f_rank"]].mean(axis=1)
    d["avg3_pos_ratio"] = d[["prev1_pos_ratio", "prev2_pos_ratio", "prev3_pos_ratio"]].mean(axis=1)
    d["avg3_pace_disadv"] = d[["prev1_pace_disadv", "prev2_pace_disadv", "prev3_pace_disadv"]].mean(axis=1)
    d["avg3_unlucky"] = d[["prev1_unlucky", "prev2_unlucky", "prev3_unlucky"]].mean(axis=1)

    d["recent3_big_loss_cnt"] = d[["prev1_big_loss", "prev2_big_loss", "prev3_big_loss"]].sum(axis=1)
    d["career_races"] = g.cumcount()

    def _fast_exp_mean(ser, keys):
        _s = ser.groupby(keys).shift(1)
        _c = _s.notna().groupby(keys).cumsum()
        _sm = _s.fillna(0.0).groupby(keys).cumsum()
        return np.where(_c > 0, _sm / _c, np.nan)

    d["horse_surf_speed"] = _fast_exp_mean(d["speed_index"], [d["horse_id"], d["is_turf"]])
    d["horse_surf_top3"] = _fast_exp_mean(d["is_top3"], [d["horse_id"], d["is_turf"]])
    d["horse_kire_score"] = pd.Series(_fast_exp_mean(d["kire_perf"], d["horse_id"]), index=d.index).fillna(50.0)

    race_level_map = d.groupby("race_id")["avg3_speed"].mean()
    d["curr_race_level"] = d["race_id"].map(race_level_map)
    d["prev1_race_level"] = g["curr_race_level"].shift(1)

    d["horse_turn_speed"] = _fast_exp_mean(d["speed_index"], [d["horse_id"], d["is_turf"], d["is_left"]])
    d["horse_slope_speed"] = _fast_exp_mean(d["speed_index"], [d["horse_id"], d["is_turf"], d["slope_level"]])
    d["horse_dist_top3"] = _fast_exp_mean(d["is_top3"], [d["horse_id"], d["is_turf"], d["dist_cat"]])
    d["horse_place_top3"] = _fast_exp_mean(d["is_top3"], [d["horse_id"], d["is_turf"], d["place_code"]])

    d["is_horse_front"] = (d["avg3_pos_ratio"].fillna(0.5) <= 0.28).astype(int)
    d["is_dist_down"] = (d["dist_diff"] < 0).astype(int)
    rg = d.groupby("race_id")
    d["race_front_runners"] = rg["is_horse_front"].transform("sum")
    d["race_front_ratio"] = d["race_front_runners"] / d["head_count"].clip(lower=1)
    d["race_dist_down_ratio"] = rg["is_dist_down"].transform("mean")

    slow_prob = (0.35 - d["race_front_ratio"]).clip(lower=0.0, upper=0.35) / 0.35
    d["pace_fit_slow_kire"] = slow_prob * d["horse_kire_score"]
    d["pace_fit_slow_front"] = slow_prob * (1.0 - d["avg3_pos_ratio"].fillna(0.5)) * 100.0

    is_senchoku = (d["place_code"] == "04") & (d["is_turf"] == 1) & (d["distance"] == 1000)
    d["senchoku_outer_score"] = np.where(
        is_senchoku,
        d["bracket_num"] * 1.2 - np.where((d["kaisai_day"].between(3, 4)) & (d["bracket_num"] >= 7), 1.5, 0.0),
        0.0
    )

    if ref_stats is None:
        sire_cond_stats = d[d["is_top3"].notna()].groupby(["sire_id", "is_turf", "slope_level", "is_heavy"])["is_top3"].mean().to_dict()
        sire_dist_stats = d[d["is_top3"].notna()].groupby(["sire_id", "is_turf", "dist_cat"])["is_top3"].mean().to_dict()
    else:
        sire_cond_stats = ref_stats["sire_cond_stats"]
        sire_dist_stats = ref_stats["sire_dist_stats"]

    d["sire_cond_rate"] = d.set_index(["sire_id", "is_turf", "slope_level", "is_heavy"]).index.map(sire_cond_stats).fillna(0.22)
    d["sire_dist_rate"] = d.set_index(["sire_id", "is_turf", "dist_cat"]).index.map(sire_dist_stats).fillna(0.22)

    def _fast_exp_cnt_sum(ser, keys):
        _s = ser.groupby(keys).shift(1)
        _c = _s.notna().groupby(keys).cumsum()
        _sm = _s.fillna(0.0).groupby(keys).cumsum()
        return _c, _sm

    n_cond, sum_cond = _fast_exp_cnt_sum(d["is_top3"], [d["horse_id"], d["is_turf"], d["slope_level"], d["is_heavy"]])
    d["horse_hybrid_cond"] = (sum_cond + 2.0 * d["sire_cond_rate"]) / (n_cond + 2.0)

    n_dist, sum_dist = _fast_exp_cnt_sum(d["is_top3"], [d["horse_id"], d["is_turf"], d["dist_cat"]])
    d["horse_hybrid_dist"] = (sum_dist + 2.0 * d["sire_dist_rate"]) / (n_dist + 2.0)

    n_plc, sum_plc = _fast_exp_cnt_sum(d["is_top3"], [d["horse_id"], d["is_turf"], d["place_code"]])
    d["horse_hybrid_place"] = (sum_plc + 2.0 * d["sire_cond_rate"]) / (n_plc + 2.0)

    n_ot, sum_ot = _fast_exp_cnt_sum(d["is_top3"], [d["horse_id"], d["is_turf"], d["is_oneturn"]])
    d["horse_hybrid_oneturn"] = (sum_ot + 2.0 * d["sire_dist_rate"]) / (n_ot + 2.0)

    n_st, sum_st = _fast_exp_cnt_sum(d["is_top3"], [d["horse_id"], d["is_turf"], d["straight_type"]])
    d["horse_hybrid_straight_type"] = (sum_st + 2.0 * d["sire_cond_rate"]) / (n_st + 2.0)

    rg = d.groupby("race_id")
    d["rel_avg3_speed"] = d["avg3_speed"] - rg["avg3_speed"].transform("mean")
    d["rel_max3_speed"] = d["max3_speed"] - rg["max3_speed"].transform("mean")
    d["rel_peak5_speed"] = d["peak5_speed"] - rg["peak5_speed"].transform("mean")
    d["rel_surf_speed"] = d["horse_surf_speed"] - rg["horse_surf_speed"].transform("mean")
    d["rel_clean_spd"] = d["clean_avg_speed"] - rg["clean_avg_speed"].transform("mean")
    d["rel_adj_td"] = d["avg3_adj_td"] - rg["avg3_adj_td"].transform("mean")
    d["rel_best_adj_td"] = d["min3_adj_td"] - rg["min3_adj_td"].transform("mean")
    d["rel_content_td"] = d["avg3_content_td"] - rg["avg3_content_td"].transform("mean")
    d["rel_min3_content_td"] = d["min3_content_td"] - rg["min3_content_td"].transform("mean")
    d["rel_avg3_period_lvl"] = d["avg3_period_lvl"] - rg["avg3_period_lvl"].transform("mean")
    d["rel_max3_period_lvl"] = d["max3_period_lvl"] - rg["max3_period_lvl"].transform("mean")
    d["rel_true_lvl"] = d["avg3_true_lvl"] - rg["avg3_true_lvl"].transform("mean")
    d["rel_impost"] = d["impost"] - rg["impost"].transform("mean")
    d["rel_sire_cond"] = d["sire_cond_rate"] - rg["sire_cond_rate"].transform("mean")
    d["rel_hybrid_cond"] = d["horse_hybrid_cond"] - rg["horse_hybrid_cond"].transform("mean")
    d["rel_hybrid_dist"] = d["horse_hybrid_dist"] - rg["horse_hybrid_dist"].transform("mean")
    d["rel_hybrid_place"] = d["horse_hybrid_place"] - rg["horse_hybrid_place"].transform("mean")
    d["rel_hybrid_oneturn"] = d["horse_hybrid_oneturn"] - rg["horse_hybrid_oneturn"].transform("mean")
    d["rel_hybrid_straight_type"] = d["horse_hybrid_straight_type"] - rg["horse_hybrid_straight_type"].transform("mean")
    d["rel_jockey_wr"] = d["jockey_win_rate"] - rg["jockey_win_rate"].transform("mean")

    # 6大要素の個別スコア（アプリ・回顧タブ表示用も最新ロジックに連動）
    kire_rank_factor = (10.0 - d["avg3_last3f_rank"].fillna(6.0)).clip(lower=0)
    d["score_speed"] = d["horse_surf_speed"].fillna(d["avg3_speed"]).fillna(45) + (d["straight_length"] / 100.0) * kire_rank_factor * 0.4
    d["score_course"] = (
        d["horse_hybrid_cond"] * 40.0 + d["horse_hybrid_dist"] * 40.0 + d["horse_hybrid_place"] * 30.0
        + d["horse_hybrid_oneturn"] * 25.0 + d["horse_hybrid_straight_type"] * 25.0
        + d["senchoku_outer_score"] * 2.0 - d["dirt_inner_sand_risk"] * 4.0
    )
    d["score_pace"] = (
        d["pace_fit_slow_kire"] * 0.4
        + d["pace_fit_slow_front"] * 0.3
        + d["avg3_pace_disadv"].fillna(0) * 80.0
        + d["avg3_unlucky"].fillna(0) * 2.5
        + d["dist_cut_plus"] * 5.0 - d["dist_ext_minus"] * 5.0
    )
    d["score_level"] = (
        d["avg3_period_lvl"].fillna(45) * 0.6 + d["prev1_race_level"].fillna(45) * 0.4
        - d["prev1_content_td"].fillna(1.0) * 10.0 + (d["avg3_true_lvl"].fillna(0.22) - 0.22) * 40.0 - d["is_class_up"] * 3.0
    )
    d["score_blood"] = (d["sire_cond_rate"] + d["sire_dist_rate"]) * 50.0

    stats_out = {
        "cond_mean_time": cond_mean_map,
        "sire_cond_stats": sire_cond_stats,
        "sire_dist_stats": sire_dist_stats
    }
    return d, stats_out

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

    print("2. Ver.5.0（3階層優先度モデル＋同時期基準時計＋内容バイアス補正＋細分化舞台＋条件替・騎手）特徴量を生成中...")
    df_feat, ref_stats = build_features(df)
    df_feat = df_feat[df_feat["rank"].notna() & (df_feat["rank"] >= 1)].copy()

    cat_cols = ["place_effective", "course_kubun", "sex_code", "grade_code", "class_code", "weight_type", "sire_id", "bms_id"]
    for c in cat_cols:
        df_feat[c] = df_feat[c].fillna("unknown").astype("category")

    feature_cols_v50 = [
        "place_effective", "kaisai_day", "course_kubun", "distance", "is_turf", "ground_cond", "is_heavy",
        "is_left", "is_small_turn", "slope_level", "straight_length", "is_oneturn", "straight_type", "dist_cat",
        "grade_code", "class_code", "class_tier", "weight_type", "head_count",
        "bracket_num", "horse_num", "sex_code", "age_capped", "impost",
        "horse_weight", "weight_diff_num", "sire_id", "bms_id",
        "days_since_last", "run_since_layoff", "impost_diff", "dist_diff",
        "class_diff", "is_class_up", "class_proven_gap", "surface_change",
        "jockey_win_rate", "jockey_upgrade_diff", "is_jockey_change", "rel_jockey_wr",
        "dirt_inner_sand_risk", "dist_cut_plus", "dist_ext_minus", "heavy_impost_jump",
        "prev1_rank", "prev2_rank", "prev3_rank", "avg3_rank", "avg2_rank", "best3_rank",
        "prev1_speed", "prev2_speed", "avg3_speed", "max3_speed", "peak5_speed", "clean_avg_speed",
        "prev1_period_lvl", "avg3_period_lvl", "max3_period_lvl",
        "prev1_time_diff", "avg3_time_diff", "min3_time_diff",
        "prev1_adj_td", "avg3_adj_td", "min3_adj_td",
        "prev1_content_td", "avg3_content_td", "min3_content_td",
        "prev1_last_3f", "avg3_last3f_rank", "avg3_pos_ratio",
        "prev1_pace_disadv", "avg3_pace_disadv", "prev1_unlucky", "avg3_unlucky",
        "recent3_big_loss_cnt", "career_races",
        "horse_surf_speed", "horse_surf_top3", "horse_kire_score",
        "prev1_race_level", "avg3_true_lvl", "avg3_beaten_fuku",
        "horse_turn_speed", "horse_slope_speed", "horse_dist_top3", "horse_place_top3",
        "horse_hybrid_cond", "horse_hybrid_dist", "horse_hybrid_place",
        "horse_hybrid_oneturn", "horse_hybrid_straight_type",
        "race_front_ratio", "race_dist_down_ratio", "pace_fit_slow_kire", "pace_fit_slow_front",
        "senchoku_outer_score",
        "sire_cond_rate", "sire_dist_rate",
        "rel_avg3_speed", "rel_max3_speed", "rel_peak5_speed", "rel_surf_speed", "rel_clean_spd",
        "rel_avg3_period_lvl", "rel_max3_period_lvl",
        "rel_adj_td", "rel_best_adj_td", "rel_content_td", "rel_min3_content_td",
        "rel_true_lvl", "rel_impost", "rel_sire_cond",
        "rel_hybrid_cond", "rel_hybrid_dist", "rel_hybrid_place",
        "rel_hybrid_oneturn", "rel_hybrid_straight_type"
    ]
    feature_cols_v50 = [c for c in feature_cols_v50 if "pace" not in c.lower()]  # pace_filtered_v5
    _drop_blood = {"sire_id", "bms_id", "sire_cond_rate", "sire_dist_rate", "rel_sire_cond"}
    feature_cols_v50 = [c for c in feature_cols_v50 if c not in _drop_blood]  # blood_dropped_v1

    # 3階層優先度（feature_weights）:
    # 【第1階層】同時期基準時計レベル & スピード指数 (weight = 2.0)
    # 【第2階層】レース内容補正(展開・バイアス逆行) & 細分化舞台適性・条件替・騎手 (weight = 1.3)
    # 【第3階層】血統（微差判定） (weight = 0.4)
    tier1_set = {
        "class_tier", "prev1_period_lvl", "avg3_period_lvl", "max3_period_lvl", "rel_avg3_period_lvl", "rel_max3_period_lvl",
        "prev1_race_level", "avg3_true_lvl", "rel_true_lvl",
        "prev1_speed", "prev2_speed", "avg3_speed", "max3_speed", "peak5_speed", "clean_avg_speed",
        "rel_avg3_speed", "rel_max3_speed", "rel_peak5_speed", "rel_surf_speed", "rel_clean_spd", "horse_surf_speed"
    }
    tier2_set = {
        "prev1_content_td", "avg3_content_td", "min3_content_td", "rel_content_td", "rel_min3_content_td",
        "prev1_adj_td", "avg3_adj_td", "min3_adj_td", "rel_adj_td", "rel_best_adj_td",
        "prev1_pace_disadv", "avg3_pace_disadv", "prev1_unlucky", "avg3_unlucky",
        "is_oneturn", "straight_type", "slope_level", "is_small_turn",
        "horse_hybrid_oneturn", "horse_hybrid_straight_type", "rel_hybrid_oneturn", "rel_hybrid_straight_type",
        "horse_hybrid_cond", "horse_hybrid_dist", "horse_hybrid_place",
        "rel_hybrid_cond", "rel_hybrid_dist", "rel_hybrid_place",
        "race_front_ratio", "pace_fit_slow_kire", "pace_fit_slow_front", "senchoku_outer_score",
        "jockey_win_rate", "jockey_upgrade_diff", "rel_jockey_wr",
        "dirt_inner_sand_risk", "dist_cut_plus", "dist_ext_minus", "heavy_impost_jump"
    }
    tier3_blood = {"sire_id", "bms_id", "sire_cond_rate", "sire_dist_rate", "rel_sire_cond"}

    feat_weights = []
    for c in feature_cols_v50:
        if c in tier1_set:
            feat_weights.append(2.0)
        elif c in tier2_set:
            feat_weights.append(1.3)
        elif c in tier3_blood:
            feat_weights.append(0.4)
        else:
            feat_weights.append(1.0)

    df_feat["target_win"] = (df_feat["rank"] == 1).astype(int)
    df_feat["target_place"] = (df_feat["rank"] <= 3).astype(int)

    market_prob = (0.78 / df_feat["odds"].clip(lower=1.1)).clip(upper=0.85)
    raw_ev_w = 1.0 + 0.8 / (1.0 + np.exp((market_prob - 0.25) * 15.0))
    norm_ev_w = raw_ev_w / raw_ev_w.groupby(df_feat["race_id"]).transform("mean")
    is_new_kyoto = (df_feat["place_effective"] == "08_new")
    time_w = np.where(is_new_kyoto, 1.4, np.where(df_feat["year"] >= 2025, 1.25, 1.0))
    df_feat["sample_weight"] = time_w * norm_ev_w

    # --- アプローチB: 父適性0.3倍 / 騎手勝率0.7倍 ペナルティ上書き ---
    _sire_pen_cols = {"sire_cond_rate", "rel_sire_cond"}
    _jockey_pen_cols = {"rel_jockey_wr", "jockey_win_rate"}
    if "feature_weights" in locals() and isinstance(feature_weights, list):
        _cols_ref = feature_cols if "feature_cols" in locals() else feat_cols
        feature_weights = [
            0.3 if c in _sire_pen_cols else (0.7 if c in _jockey_pen_cols else w)
            for c, w in zip(_cols_ref, feature_weights)
        ]
    elif "feat_weights" in locals() and isinstance(feat_weights, list):
        _cols_ref = feature_cols if "feature_cols" in locals() else (feat_cols if "feat_cols" in locals() else [])
        if _cols_ref and len(_cols_ref) == len(feat_weights):
            feat_weights = [
                w * 0.3 if c in _sire_pen_cols else (w * 0.7 if c in _jockey_pen_cols else w)
                for c, w in zip(_cols_ref, feat_weights)
            ]
    # -------------------------------------------------------------

    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.025,
        "num_leaves": 23,
        "min_child_samples": 60,
        "cat_smooth": 100.0,
        "min_data_per_group": 220,
        "reg_alpha": 2.0,
        "reg_lambda": 4.0,
        "feature_fraction": 0.70,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_weights": feat_weights,
        "random_state": 42,
        "verbose": -1
    }

    val_split = pd.Timestamp("2026-08-01")
    sub_tr = df_feat[df_feat["race_date"] < val_split]
    sub_va = df_feat[df_feat["race_date"] >= val_split]

    print("3. キャリブレーション器と最適イテレーション数を算出中...")
    probe_win = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
    probe_win.fit(
        sub_tr[feature_cols_v50], sub_tr["target_win"],
        sample_weight=sub_tr["sample_weight"],
        eval_set=[(sub_va[feature_cols_v50], sub_va["target_win"])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    iter_w = max(150, int(probe_win.best_iteration_ * 1.1))

    _va_raw_w = probe_win.predict_proba(sub_va[feature_cols_v50])[:, 1]
    iso_cal = IsotonicRegression(y_min=0.001, y_max=0.95, out_of_bounds="clip")
    iso_cal.fit(_va_raw_w, sub_va["target_win"])

    platt_win = LogisticRegression()
    platt_win.fit(_va_raw_w.reshape(-1, 1), sub_va["target_win"])

    probe_plc = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
    probe_plc.fit(
        sub_tr[feature_cols_v50], sub_tr["target_place"],
        sample_weight=sub_tr["sample_weight"],
        eval_set=[(sub_va[feature_cols_v50], sub_va["target_place"])],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    iter_p = max(150, int(probe_plc.best_iteration_ * 1.1))

    max_date = df_feat["race_date"].max()
    print(f"4. 本番用モデル Ver.5.0 を全期間データ（〜{max_date.strftime('%Y-%m-%d')} / {len(df_feat):,}行）でフル学習中...")
    m_win_prod = lgb.LGBMClassifier(**lgb_params, n_estimators=iter_w)
    m_win_prod.fit(df_feat[feature_cols_v50], df_feat["target_win"], sample_weight=df_feat["sample_weight"])

    m_plc_prod = lgb.LGBMClassifier(**lgb_params, n_estimators=iter_p)
    m_plc_prod.fit(df_feat[feature_cols_v50], df_feat["target_place"], sample_weight=df_feat["sample_weight"])

    print("4.5 LambdaRank（着順順位学習）モデルをフル学習中...")
    _rank_params = {k: v for k, v in lgb_params.items() if k not in ["objective", "metric"]}
    _rank_params["objective"] = "lambdarank"
    _df_rk = df_feat.sort_values("race_id")
    _y_rel = np.where(_df_rk["rank"] == 1, 3, np.where(_df_rk["rank"] == 2, 2, np.where(_df_rk["rank"] == 3, 1, 0)))
    _rk_groups = _df_rk.groupby("race_id", sort=False).size().values

    m_ranker_prod = lgb.LGBMRanker(**_rank_params, n_estimators=iter_w)
    m_ranker_prod.fit(_df_rk[feature_cols_v50], _y_rel, group=_rk_groups)

    artifacts = {
        "model_win": m_win_prod,
        "model_place": m_plc_prod,
        "iso_cal": iso_cal,
        "platt_win": platt_win,
        "ranker_win": m_ranker_prod,
        "feature_cols": feature_cols_v50,
        "ref_stats": ref_stats,
        "cat_dtypes": {c: df_feat[c].dtype for c in cat_cols}
    }
    joblib.dump(artifacts, "keiba_models.pkl")
    print("5. 完了！本番モデル 'keiba_models.pkl' を Ver.5.0 に更新しました。")