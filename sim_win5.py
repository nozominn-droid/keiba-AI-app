import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from train import build_features

def run_win5_simulation(start_year=2025):
    print("1. 過去データ (raw_data.csv) と本番モデル (keiba_models.pkl) を読み込み中...")
    df = pd.read_csv(
        "raw_data.csv",
        dtype={"place_code": str, "track_code": str, "grade_code": str, "class_code": str, "course_kubun": str}
    )
    artifacts = joblib.load("keiba_models.pkl")
    model_win = artifacts["model_win"]
    feature_cols = artifacts["feature_cols"]
    cat_dtypes = artifacts["cat_dtypes"]
    ref_stats = artifacts["ref_stats"]

    print("2. 特徴量を生成中...")
    df_feat, _ = build_features(df, ref_stats=ref_stats)
    df_feat = df_feat[df_feat["rank"].notna() & (df_feat["rank"] >= 1)].copy()
    df_feat = df_feat[df_feat["year"] >= start_year].copy()

    # 日曜日のみ抽出（JRA WIN5は原則日曜開催）
    df_feat["dow"] = df_feat["race_date"].dt.dayofweek
    sun_df = df_feat[df_feat["dow"] == 6].copy()

    # 各開催日ごとに「メイン級（10R〜12R）」からWIN5相当の5レースを特定
    # （各場の11Rを優先し、開催場数に応じて10Rの遅い発走レースを加えて計5R抽出）
    win5_race_ids = []
    for rdate, day_grp in sun_df.groupby("race_date"):
        races = day_grp[["race_id", "place_code", "race_num", "grade_code"]].drop_duplicates()
        # 10Rと11Rを候補にし、11R優先＋同レース番号なら西場優先で5レース抽出
        cand = races[races["race_num"].isin([10, 11])].copy()
        if len(cand) < 5:
            continue
        cand = cand.sort_values(["race_num", "place_code"], ascending=[False, False]).head(5)
        win5_race_ids.extend(cand["race_id"].tolist())

    w5_df = sun_df[sun_df["race_id"].isin(win5_race_ids)].copy()

    X = w5_df[feature_cols].copy()
    for col in X.columns:
        if col in cat_dtypes:
            X[col] = X[col].fillna("unknown").astype(cat_dtypes[col])
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

    w5_df["raw_win"] = model_win.predict_proba(X)[:, 1]
    w5_df["ai_win_rate"] = w5_df["raw_win"] / w5_df.groupby("race_id")["raw_win"].transform("sum") * 100.0
    w5_df["ai_rank"] = w5_df.groupby("race_id")["ai_win_rate"].rank(ascending=False, method="first")

    # 勝ち馬のAI順位とAI勝率をレース単位で集計
    winners = w5_df[w5_df["rank"] == 1][["race_date", "race_id", "place_code", "race_num", "horse_name", "odds", "ai_rank", "ai_win_rate"]].copy()
    top1_info = w5_df[w5_df["ai_rank"] == 1][["race_id", "ai_win_rate"]].rename(columns={"ai_win_rate": "top1_prob"})
    winners = pd.merge(winners, top1_info, on="race_id", how="left")

    # ちょうど5レース揃っている開催日のみ対象
    day_counts = winners.groupby("race_date")["race_id"].count()
    valid_days = day_counts[day_counts == 5].index
    winners = winners[winners["race_date"].isin(valid_days)].copy()

    total_days = len(valid_days)
    print(f"\n3. 検証対象: {start_year}年〜 日曜WIN5相当 全 {total_days} 開催日（{total_days * 5} レース）")

    # レース単体の突破率（1位〜5位以内）
    print("\n--- 【1レースあたりのAI順位別 1着突破率】 ---")
    for k in [1, 2, 3, 4, 5]:
        pass_rate = (winners["ai_rank"] <= k).mean() * 100.0
        print(f"  AI {k}位以内: {pass_rate:.1f}%  (5R連続理論値: {(pass_rate/100)**5 * 100:.2f}%)")

    # 絞り込みフォーメーション別シミュレーション
    patterns = [
        ("① 超厳選 (計8〜16点)", lambda p: 1 if p >= 24.0 else (2 if p >= 16.0 else 3)),
        ("② バランス強弱 (計24〜36点)", lambda p: 1 if p >= 28.0 else (2 if p >= 18.0 else 3)),
        ("③ 均等2頭固定 (計32点)", lambda p: 2),
        ("④ 均等3頭固定 (計243点)", lambda p: 3),
    ]

    results = []
    hit_dates_detail = []

    for name, alloc_fn in patterns:
        hits = 0
        tickets_list = []
        for rdate, grp in winners.groupby("race_date"):
            day_tickets = 1
            day_hit = True
            for _, row in grp.iterrows():
                pick_n = alloc_fn(row["top1_prob"])
                day_tickets *= pick_n
                if row["ai_rank"] > pick_n:
                    day_hit = False
            tickets_list.append(day_tickets)
            if day_hit:
                hits += 1
                if "② バランス" in name or "① 超厳選" in name:
                    hit_dates_detail.append((rdate.strftime("%Y-%m-%d"), name, day_tickets))

        avg_tickets = np.mean(tickets_list)
        hit_rate = (hits / total_days) * 100.0
        results.append({
            "買い目パターン": name,
            "平均点数": f"{avg_tickets:.1f}点",
            "的中回数": f"{hits} / {total_days}回",
            "WIN5的中率": f"{hit_rate:.2f}%",
            "期待頻度": f"約{total_days / max(hits, 1):.1f}週に1回" if hits > 0 else "-"
        })

    print("\n=========== 【WIN5 点数絞り込み別 的中率シミュレーション】 ===========")
    print(pd.DataFrame(results).to_string(index=False))
    print("====================================================================")

    if hit_dates_detail:
        print("\n🎯 絞り込みパターン（①・②）で的中した開催日:")
        for dt_s, p_name, t_cnt in hit_dates_detail:
            print(f"  ・{dt_s} ｜ {p_name}（{t_cnt}点買い）")

if __name__ == "__main__":
    run_win5_simulation(start_year=2025)
