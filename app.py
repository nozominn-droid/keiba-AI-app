import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from PIL import Image
from google import genai

st.set_page_config(page_title="競馬AI予想", page_icon="🏇", layout="centered")

st.markdown("""
<style>
    /* 上部のStreamlitヘッダー帯にボタンやメニューが被らないよう十分な上部余白を確保 */
    .block-container {
        padding-top: 3.8rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 0.7rem !important;
        padding-right: 0.7rem !important;
    }
    /* ダークモード端末でも白背景に白文字にならないよう文字色を明示固定 */
    .race-card {
        border: 1px solid #d0d7de;
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 6px;
        background-color: #ffffff !important;
        color: #111111 !important;
    }
    .race-card b, .race-card span, .race-card div {
        color: inherit;
    }
    .race-title {
        font-weight: bold;
        font-size: 1.02rem;
        color: #111111 !important;
        margin-bottom: 3px;
        line-height: 1.35;
    }
    .race-sub {
        font-size: 0.8rem;
        color: #4b5563 !important;
        margin-bottom: 6px;
    }
    .race-pick {
        font-size: 0.84rem;
        color: #111111 !important;
        line-height: 1.45;
    }
    .pick-line {
        display: flex;
        align-items: center;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 3px;
    }
    .pick-line:last-child {
        margin-bottom: 0;
    }
    .pick-label {
        flex-shrink: 0;
        margin-right: 4px;
    }
    .pick-horse {
        font-weight: bold;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        margin-right: 4px;
    }
    .pick-pct {
        flex-shrink: 0;
        color: #374151 !important;
    }
    .badge-g {
        background-color: #d9534f !important;
        color: #ffffff !important;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: bold;
    }
    .badge-c {
        background-color: #2563eb !important;
        color: #ffffff !important;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: bold;
    }
    .badge-pre {
        background-color: #f59e0b !important;
        color: #111111 !important;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: bold;
    }
    .tag-mvp {
        background-color: #e0f2fe !important;
        color: #075985 !important;
        border: 1px solid #bae6fd;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.76rem;
        display: inline-block;
        margin-top: 4px;
    }
    .tag-miss {
        background-color: #fef3c7 !important;
        color: #92400e !important;
        border: 1px solid #fde68a;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.76rem;
        display: inline-block;
        margin-top: 4px;
    }
    /* JRA公式枠番バッジ（1枠:白背景黒字 / 2〜8枠:枠色背景白字） */
    .waku-badge {
        display: inline-block;
        min-width: 24px;
        padding: 1px 5px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.80rem;
        text-align: center;
        margin-right: 4px;
        line-height: 1.3;
        vertical-align: middle;
    }
    .waku-1 { background-color: #ffffff !important; color: #111111 !important; border: 1px solid #6b7280; }
    .waku-2 { background-color: #1f2937 !important; color: #ffffff !important; border: 1px solid #1f2937; }
    .waku-3 { background-color: #dc2626 !important; color: #ffffff !important; border: 1px solid #dc2626; }
    .waku-4 { background-color: #2563eb !important; color: #ffffff !important; border: 1px solid #2563eb; }
    .waku-5 { background-color: #eab308 !important; color: #ffffff !important; border: 1px solid #ca8a04; text-shadow: 0 0 2px rgba(0,0,0,0.45); }
    .waku-6 { background-color: #16a34a !important; color: #ffffff !important; border: 1px solid #16a34a; }
    .waku-7 { background-color: #ea580c !important; color: #ffffff !important; border: 1px solid #ea580c; }
    .waku-8 { background-color: #ec4899 !important; color: #ffffff !important; border: 1px solid #ec4899; }

    /* 詳細画面の出馬表リスト行 */
    .horse-row-box {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 6px 8px;
        background-color: #ffffff !important;
        color: #111111 !important;
        margin-bottom: 2px;
    }
    .horse-row-name {
        font-weight: bold;
        font-size: 0.92rem;
        color: #111111 !important;
    }
    .horse-row-stats {
        font-size: 0.78rem;
        color: #374151 !important;
        margin-top: 2px;
    }
</style>
""", unsafe_allow_html=True)

def render_waku_badge(bracket_num, horse_num, is_pre=False):
    if is_pre:
        return '<span class="waku-badge waku-1">⏳</span>'
    try:
        b = int(float(bracket_num))
        if b < 1 or b > 8:
            b = 1
    except Exception:
        b = 1
    try:
        h = f"{int(float(horse_num)):02d}"
    except Exception:
        h = "--"
    return f'<span class="waku-badge waku-{b}">{h}</span>'

@st.cache_resource
def load_models():
    return joblib.load("keiba_models.pkl")

@st.cache_data
def load_features():
    return pd.read_csv(
        "weekend_features.csv",
        dtype={"place_code": str, "track_code": str, "grade_code": str, "class_code": str, "course_kubun": str}
    )

try:
    artifacts = load_models()
    df_raw = load_features()
except Exception as e:
    st.error(f"データ読み込みエラー: {e}")
    st.stop()

if "is_pre_draw" not in df_raw.columns:
    df_raw["is_pre_draw"] = 0

model_win = artifacts["model_win"]
model_place = artifacts["model_place"]
feature_cols = artifacts["feature_cols"]
cat_dtypes = artifacts["cat_dtypes"]

if "page_mode" not in st.session_state:
    st.session_state["page_mode"] = "🏇 週末予想"
if "selected_race_id" not in st.session_state:
    st.session_state["selected_race_id"] = None
if "place_conds" not in st.session_state:
    st.session_state["place_conds"] = {}
if "odds_dict" not in st.session_state:
    st.session_state["odds_dict"] = {}

def safe_cond_code(val):
    try:
        c = int(float(val))
        return c if 1 <= c <= 4 else 1
    except Exception:
        return 1

def run_ai_prediction(df):
    d = df.copy()
    def get_cond(row):
        key = (row["place_name"], "turf" if row["is_turf"] == 1 else "dirt")
        if key in st.session_state["place_conds"]:
            return safe_cond_code(st.session_state["place_conds"][key])
        return safe_cond_code(row.get("ground_cond", 1))

    d["ground_cond"] = d.apply(get_cond, axis=1)
    d["is_heavy"] = (d["ground_cond"] >= 3).astype(int)

    X = d[feature_cols].copy()
    if (d["is_pre_draw"] == 1).any():
        pre_mask = d["is_pre_draw"] == 1
        X.loc[pre_mask, "bracket_num"] = 4
        X.loc[pre_mask, "horse_num"] = (d.loc[pre_mask, "head_count"] / 2.0).round().astype(int)

    cat_set = set(cat_dtypes.keys())
    for col in X.columns:
        if col in cat_set:
            X[col] = X[col].fillna("unknown").astype(cat_dtypes[col])
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

    d["raw_win"] = model_win.predict_proba(X)[:, 1]
    d["raw_place"] = model_place.predict_proba(X)[:, 1]

    d["AI勝率"] = d["raw_win"] / d.groupby("race_id")["raw_win"].transform("sum") * 100
    d["AI複勝率"] = d["raw_place"] / d.groupby("race_id")["raw_place"].transform("sum") * 300
    d["オッズ"] = [
        st.session_state["odds_dict"].get(f"{r['race_id']}_{r['horse_id']}", 10.0)
        for _, r in d.iterrows()
    ]
    d["期待値"] = (d["AI勝率"] / 100.0) * d["オッズ"]
    return d

def parse_odds_from_images(uploaded_files, target_races_df, api_key):
    client = genai.Client(api_key=api_key)
    prompt_ocr = """
この競馬出馬表・オッズ（または想定オッズ）のスクリーンショット画像から、各馬の「馬名(カタカナ)」と「単勝オッズ(小数)」をすべて読み取り、以下のJSON形式のみで出力してください。余計な説明文やマークダウン記号は不要です。
例: {"ソーヴァリアント": 3.4, "エヒト": 12.5}
"""
    merged_odds = {}
    for up_file in uploaded_files:
        img = Image.open(up_file)
        res = client.models.generate_content(model="gemini-2.5-flash", contents=[img, prompt_ocr])
        txt = res.text.strip().replace("```json", "").replace("```", "").strip()
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                merged_odds.update(parsed)
        except Exception:
            continue

    matched_horses = 0
    matched_races = set()
    for _, r_horse in target_races_df.iterrows():
        h_name = str(r_horse["horse_name"]).strip()
        for k_name, v_odds in merged_odds.items():
            kn = str(k_name).strip()
            if kn and (kn in h_name or h_name in kn):
                try:
                    val = float(v_odds)
                    if val >= 1.0:
                        st.session_state["odds_dict"][f"{r_horse['race_id']}_{r_horse['horse_id']}"] = val
                        matched_horses += 1
                        matched_races.add(r_horse["race_id"])
                        break
                except Exception:
                    pass
    return matched_horses, len(matched_races)

df_pred = run_ai_prediction(df_raw)

# 上部ナビゲーション（Streamlit帯の下に確実に配置）
if st.session_state["selected_race_id"] is None:
    nav = st.radio(
        "メニュー",
        ["🏇 週末予想", "📊 回顧・要素分析"],
        index=0 if st.session_state["page_mode"] == "🏇 週末予想" else 1,
        horizontal=True,
        label_visibility="collapsed"
    )
    if nav != st.session_state["page_mode"]:
        st.session_state["page_mode"] = nav
        st.rerun()

# ==============================================================================
# 【ページB】📊 回顧・要素分析タブ
# ==============================================================================
if st.session_state["selected_race_id"] is None and st.session_state["page_mode"] == "📊 回顧・要素分析":
    st.markdown("### 📊 回顧・要素分析")
    if not os.path.exists("review_results.csv"):
        st.info("まだ確定済みの照合データがありません。週末のレース終了後に `predict_prep.py` を実行して `review_results.csv` を更新すると自動集計されます。")
    else:
        rev_df = pd.read_csv("review_results.csv", dtype={"race_id": str})
        if len(rev_df) == 0:
            st.info("確定済みレースデータがまだ0件です。")
        else:
            rev_df["ymd"] = rev_df["year"].astype(str) + rev_df["month_day"].astype(str).str.zfill(4)
            ymds = sorted(rev_df["ymd"].unique())
            period = st.radio("集計範囲", ["全期間", "直近2開催日"], horizontal=True, label_visibility="collapsed")
            if period == "直近2開催日" and len(ymds) >= 2:
                rev_df = rev_df[rev_df["ymd"].isin(ymds[-2:])]

            total_races = rev_df["race_id"].nunique()
            st.caption(f"集計対象: **{total_races} レース**（確定着順・単勝払戻ベース）")

            elements = [
                ("🤖 総合値 (AI1位)", "rk_total"),
                ("⚡ スピード指数", "rk_speed"),
                ("🏔️ コース(馬場)適性", "rk_course"),
                ("🔄 レース展開", "rk_pace"),
                ("🔥 レースレベル", "rk_level"),
                ("🧬 血統", "rk_blood"),
            ]

            summary_rows = []
            for label, col in elements:
                top1 = rev_df[rev_df[col] == 1].drop_duplicates("race_id")
                if len(top1) == 0:
                    continue
                win_rate = (top1["actual_rank"] == 1).mean() * 100
                plc_rate = (top1["actual_rank"] <= 3).mean() * 100
                roi = (top1[top1["actual_rank"] == 1]["actual_odds"].sum() / len(top1)) * 100
                summary_rows.append({
                    "要素名": label,
                    "勝率": f"{win_rate:.1f}%",
                    "3着内": f"{plc_rate:.1f}%",
                    "単回収": f"{roi:.0f}%" + ("🔥" if roi >= 100 else "")
                })

            st.markdown("#### 1. 要素別予想(総合)")
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

            st.markdown("#### 2. 要素別予想(クラス)")
            st.caption("※タップすると重賞・WIN5・その他ごとの単勝率・複勝率・回収率を表示します")

            for label, col in elements:
                top1_all = rev_df[rev_df[col] == 1].drop_duplicates("race_id").sort_values("ymd", ascending=False)
                if len(top1_all) == 0:
                    continue
                overall_win = (top1_all["actual_rank"] == 1).mean() * 100
                overall_roi = (top1_all[top1_all["actual_rank"] == 1]["actual_odds"].sum() / len(top1_all)) * 100

                with st.expander(f"{label} ｜ 単勝率 {overall_win:.1f}% / 回収率 {overall_roi:.0f}%"):
                    cat_rows = []
                    for cat_name, mask in [
                        ("🏆 重賞", top1_all["class_label"].isin(["G1", "G2", "G3", "重賞"])),
                        ("🎯 WIN5", top1_all["is_win5"] == 1),
                        ("📋 その他", ~top1_all["class_label"].isin(["G1", "G2", "G3", "重賞"]) & (top1_all["is_win5"] != 1)),
                    ]:
                        sub = top1_all[mask]
                        if len(sub) > 0:
                            c_win = (sub["actual_rank"] == 1).mean() * 100
                            c_plc = (sub["actual_rank"] <= 3).mean() * 100
                            c_roi = (sub[sub["actual_rank"] == 1]["actual_odds"].sum() / len(sub)) * 100
                            cat_rows.append({
                                "レース区分": f"{cat_name} ({len(sub)}R)",
                                "単勝率": f"{c_win:.1f}%",
                                "複勝率": f"{c_plc:.1f}%",
                                "回収率": f"{c_roi:.0f}%"
                            })
                    if cat_rows:
                        st.dataframe(pd.DataFrame(cat_rows), hide_index=True, use_container_width=True)

            st.markdown("#### 3. 直近重賞・WIN5回顧")
            all_rev_full = pd.read_csv("review_results.csv", dtype={"race_id": str})
            all_rev_full["ymd"] = all_rev_full["year"].astype(str) + all_rev_full["month_day"].astype(str).str.zfill(4)
            recent_ymds = sorted(all_rev_full["ymd"].unique())[-2:]
            last_weekend_df = all_rev_full[all_rev_full["ymd"].isin(recent_ymds)]
            major_df = last_weekend_df[
                last_weekend_df["class_label"].isin(["G1", "G2", "G3"]) | (last_weekend_df["is_win5"] == 1)
            ].copy()

            if len(major_df) == 0:
                st.info("前回のG1・G2・G3・WIN5対象レースの確定データがまだありません。")
            else:
                st.caption(f"前回開催のG1・G2・G3・WIN5対象 全{major_df['race_id'].nunique()}レース")
                elem_short = [
                    ("⚡スピード指数", "rk_speed"),
                    ("🏔️コース(馬場)適性", "rk_course"),
                    ("🔄レース展開", "rk_pace"),
                    ("🔥レースレベル", "rk_level"),
                    ("🧬血統", "rk_blood"),
                ]
                for rid, grp in major_df.sort_values(["ymd", "race_num", "race_id"], ascending=[False, False, True]).groupby("race_id", sort=False):
                    r0 = grp.iloc[0]
                    winner_rows = grp[grp["actual_rank"] == 1]
                    ai_top = grp[grp["rk_total"] == 1].iloc[0]
                    hit_mark = "✅" if ai_top["actual_rank"] == 1 else ("🔺" if ai_top["actual_rank"] <= 3 else "❌")

                    tags = []
                    if r0["class_label"] in ["G1", "G2", "G3"]:
                        tags.append(f"<span class='badge-g'>{r0['class_label']}</span>")
                    if r0["is_win5"] == 1:
                        tags.append("<span class='badge-c'>WIN5</span>")
                    tag_html = " ".join(tags)

                    if len(winner_rows) > 0:
                        w = winner_rows.iloc[0]
                        w_str = f"{int(w['horse_num'])}番 {w['horse_name']} ({w['actual_odds']:.1f}倍)"
                        win_factors = [
                            f"{ename}({int(w[ecol])}位)"
                            for ename, ecol in elem_short
                            if pd.notna(w[ecol]) and int(w[ecol]) <= 2
                        ]
                        factor_str = " / ".join(win_factors) if win_factors else "伏兵台頭（全要素3位以下）"
                    else:
                        w_str = "-"
                        factor_str = "-"

                    if ai_top["actual_rank"] != 1:
                        weak_factors = [
                            f"{ename}({int(ai_top[ecol])}位)"
                            for ename, ecol in elem_short
                            if pd.notna(ai_top[ecol]) and int(ai_top[ecol]) >= 5
                        ]
                        weak_str = "・".join(weak_factors) if weak_factors else "僅差の展開・位置取り差"
                        diag_html = f'<div class="tag-mvp">💡 1着馬の勝因要素: {factor_str}</div><br><div class="tag-miss">⚠️ AI本命の弱点要素: {weak_str}</div>'
                    else:
                        diag_html = f'<div class="tag-mvp">🎯 的中根拠（上位要素）: {factor_str}</div>'

                    st.markdown(f"""
                    <div class="race-card">
                        <div class="race-title">{hit_mark} {tag_html} {r0['place_name']}{r0['race_num']}R {str(r0['race_name']).strip()}</div>
                        <div class="race-pick" style="margin-top:4px;">
                            AI1位: <b>{int(ai_top['horse_num'])}番 {ai_top['horse_name']}</b> → <b>{int(ai_top['actual_rank'])}着</b><br>
                            1着馬: <b>{w_str}</b>
                        </div>
                        {diag_html}
                    </div>
                    """, unsafe_allow_html=True)

# ==============================================================================
# 【ページA-2】レース詳細ビュー（枠色バッジ ＋ 直接オッズ入力 ＋ 詳細画面内でも馬場変更可）
# ==============================================================================
elif st.session_state["selected_race_id"] is not None:
    rid = st.session_state["selected_race_id"]
    race_df = df_pred[df_pred["race_id"] == rid].copy().reset_index(drop=True)

    if len(race_df) == 0:
        st.session_state["selected_race_id"] = None
        st.rerun()

    if st.button("← ホーム（レース一覧）へ戻る", use_container_width=True):
        st.session_state["selected_race_id"] = None
        st.rerun()

    r0 = race_df.iloc[0]
    is_pre = int(r0["is_pre_draw"]) == 1
    md_str = f"{str(r0['month_day']).zfill(4)[:2]}/{str(r0['month_day']).zfill(4)[2:]}"
    surf_str = "芝" if r0["is_turf"] == 1 else "ダ"
    surf_key = "turf" if r0["is_turf"] == 1 else "dirt"
    cond_names = {1: "良", 2: "稍重", 3: "重", 4: "不良"}
    cond_map = {"良": 1, "稍重": 2, "重": 3, "不良": 4}
    cur_cond_num = safe_cond_code(r0["ground_cond"])
    cur_cond = cond_names.get(cur_cond_num, "良")

    pre_tag = " `⏳枠順未定・仮予想`" if is_pre else ""
    st.markdown(f"### {r0['place_name']}{r0['race_num']}R {str(r0['race_name']).strip()}{pre_tag}")

    d_c1, d_c2 = st.columns([2, 1])
    with d_c1:
        st.caption(f"{md_str} ｜ {r0['class_label']} ｜ {surf_str}{r0['distance']}m ｜ {len(race_df)}頭")
    with d_c2:
        sel_detail_cond = st.selectbox(
            f"{surf_str}馬場",
            list(cond_map.keys()),
            index=max(0, min(3, cur_cond_num - 1)),
            key=f"detail_cond_{rid}",
            label_visibility="collapsed"
        )
        if cond_map[sel_detail_cond] != cur_cond_num:
            st.session_state["place_conds"][(r0["place_name"], surf_key)] = cond_map[sel_detail_cond]
            st.rerun()

    sort_options = ["AI勝率順", "複勝軸順", "期待値順", "近3走指数順"]
    sort_mode = st.radio(
        "並び順",
        sort_options,
        index=0,
        horizontal=True,
        label_visibility="collapsed"
    )
    if sort_mode == "AI勝率順":
        race_df = race_df.sort_values("AI勝率", ascending=False).reset_index(drop=True)
    elif sort_mode == "複勝軸順":
        race_df = race_df.sort_values("AI複勝率", ascending=False).reset_index(drop=True)
    elif sort_mode == "期待値順":
        race_df = race_df.sort_values("期待値", ascending=False).reset_index(drop=True)
    else:
        race_df = race_df.sort_values("avg3_speed", ascending=False).reset_index(drop=True)

    def get_badge(row):
        w, p = row["AI勝率"], row["AI複勝率"]
        if w >= 25.0 and p >= 65.0: return "🥇"
        if p >= 55.0: return "🛡️"
        if w >= 15.0 and p < 40.0: return "⚡"
        if p >= 30.0: return "💎"
        return ""

    st.caption("凡例: 🥇鉄板 🛡️軸 ⚡一発 💎穴 ／ 右欄で単勝オッズ直接変更可")

    # 枠色背景バッジ（1枠:白背景黒字 / 2〜8枠:枠色背景白字）＋ 直接オッズ入力の2カラム構成
    for idx, row in race_df.iterrows():
        h_id = str(row["horse_id"])
        odds_key = f"{rid}_{h_id}"
        cur_odds = float(st.session_state["odds_dict"].get(odds_key, 10.0))
        ev_val = (row["AI勝率"] / 100.0) * cur_odds
        ev_mark = "🔥" if ev_val >= 1.0 else ""
        badge_str = get_badge(row)
        w_badge = render_waku_badge(row["bracket_num"], row["horse_num"], is_pre=is_pre)
        spd_val = row["avg3_speed"] if pd.notna(row["avg3_speed"]) else 0.0

        col_info, col_odds = st.columns([2.4, 1.0])
        with col_info:
            st.markdown(f"""
            <div class="horse-row-box">
                <div class="horse-row-name">{w_badge} {row['horse_name']} {badge_str}</div>
                <div class="horse-row-stats">
                    勝率 <b>{row['AI勝率']:.1f}%</b> ｜ 複勝 <b>{row['AI複勝率']:.0f}%</b> ｜ 期待値 <b>{ev_val:.2f}{ev_mark}</b> ｜ 指数 {spd_val:.1f}
                </div>
            </div>
            """, unsafe_allow_html=True)
        with col_odds:
            new_odds = st.number_input(
                "単勝オッズ",
                min_value=1.0,
                max_value=999.9,
                value=cur_odds,
                step=0.1,
                format="%.1f",
                key=f"num_odds_{rid}_{h_id}_{sort_mode}",
                label_visibility="collapsed"
            )
            if abs(new_odds - cur_odds) > 0.01:
                st.session_state["odds_dict"][odds_key] = float(new_odds)
                st.rerun()

    api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")

    with st.expander("📸 このレースのオッズスクショから自動入力", expanded=False):
        if not api_key:
            st.warning("SecretsにGEMINI_API_KEYを設定すると利用できます。")
        else:
            uploaded_imgs = st.file_uploader(
                "netkeibaのオッズ・想定オッズ画面のスクショを選択（複数枚可）",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key=f"up_{rid}"
            )
            if uploaded_imgs and st.button("画像を読み取ってオッズ反映", use_container_width=True):
                with st.spinner("Geminiが画像から馬名・単勝オッズを読み取り中..."):
                    cnt_h, _ = parse_odds_from_images(uploaded_imgs, race_df, api_key)
                    if cnt_h > 0:
                        st.success(f"{cnt_h}頭分のオッズを自動入力しました！")
                        st.rerun()
                    else:
                        st.error("画像の読み取りに失敗しました。もう少し拡大したスクショでお試しください。")

    with st.expander("🤖 Gemini AI に買い目・展開を質問する", expanded=False):
        if not api_key:
            st.warning("SecretsにGEMINI_API_KEYを設定すると利用できます。")
        else:
            q = st.text_input("質問を入力", placeholder="例：3連複の軸1頭と相手4頭を絞って")
            if st.button("AI分析を実行", use_container_width=True) and q:
                with st.spinner("分析中..."):
                    client = genai.Client(api_key=api_key)
                    race_df["印"] = race_df.apply(get_badge, axis=1)
                    tbl = race_df[["horse_num", "horse_name", "印", "AI勝率", "AI複勝率", "オッズ", "期待値", "avg3_speed"]].to_markdown(index=False)
                    status_note = "※枠順確定前の仮予想データ" if is_pre else "※枠順確定済みデータ"
                    prompt = f"競馬データアナリストとして、以下のAI予測（{r0['place_name']}{r0['race_num']}R {r0['race_name']} / {surf_str}{r0['distance']}m 馬場:{cur_cond} / {status_note}）に基づき簡潔に回答してください。\n\n{tbl}\n\n質問: {q}"
                    res = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
                    st.markdown(res.text)

    if st.button("← 一覧へ戻る", key="bottom_back", use_container_width=True):
        st.session_state["selected_race_id"] = None
        st.rerun()

# ==============================================================================
# 【ページA-1】ホーム画面（開催場選択 ＆ 馬場設定 ＆ 重賞・WIN5一括画像入力 ＆ 一覧）
# ==============================================================================
else:
    df_pred["ymd_label"] = df_pred["month_day"].apply(lambda x: f"{str(x).zfill(4)[:2]}/{str(x).zfill(4)[2:]}")
    ymd_list = df_pred["ymd_label"].unique().tolist()
    selected_ymd = st.radio("📅 開催日", ymd_list, horizontal=True, label_visibility="collapsed") if len(ymd_list) > 1 else ymd_list[0]
    day_df = df_pred[df_pred["ymd_label"] == selected_ymd].copy()

    places = day_df["place_name"].unique().tolist()
    if "active_place" not in st.session_state or st.session_state["active_place"] not in places:
        st.session_state["active_place"] = places[0]

    target_cond_place = st.session_state["active_place"]
    c1, c2 = st.columns(2)
    cond_map = {"良": 1, "稍": 2, "重": 3, "不": 4}
    with c1:
        cur_t = safe_cond_code(st.session_state["place_conds"].get((target_cond_place, "turf"), 1))
        sel_t = st.selectbox(f"{target_cond_place} 芝馬場", list(cond_map.keys()), index=max(0, min(3, cur_t - 1)), key=f"t_{target_cond_place}")
        if cond_map[sel_t] != cur_t:
            st.session_state["place_conds"][(target_cond_place, "turf")] = cond_map[sel_t]
            st.rerun()
    with c2:
        cur_d = safe_cond_code(st.session_state["place_conds"].get((target_cond_place, "dirt"), 1))
        sel_d = st.selectbox(f"{target_cond_place} ダート馬場", list(cond_map.keys()), index=max(0, min(3, cur_d - 1)), key=f"d_{target_cond_place}")
        if cond_map[sel_d] != cur_d:
            st.session_state["place_conds"][(target_cond_place, "dirt")] = cond_map[sel_d]
            st.rerun()

    # 重賞・WIN5対象レースのオッズ画像をまとめて一括アップロード＆自動反映
    api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    major_target_df = day_df[
        day_df["class_label"].isin(["G1", "G2", "G3", "重賞"]) | (day_df["is_win5"] == 1)
    ].copy()
    major_races_meta = major_target_df[["race_id", "place_name", "race_num", "race_name", "class_label", "is_win5"]].drop_duplicates()

    with st.expander(f"📸 重賞・WIN5 オッズスクショ一括自動入力（対象 {len(major_races_meta)}R）", expanded=False):
        if len(major_races_meta) > 0:
            race_labels = [
                f"{r['place_name']}{r['race_num']}R {str(r['race_name']).strip()} ({r['class_label']}{'/WIN5' if r['is_win5']==1 else ''})"
                for _, r in major_races_meta.iterrows()
            ]
            st.caption("対象レース: " + " ／ ".join(race_labels))
        if not api_key:
            st.warning("SecretsにGEMINI_API_KEYを設定すると利用できます。")
        else:
            batch_imgs = st.file_uploader(
                "重賞・WIN5のオッズ画面スクショを複数枚まとめて選択",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key=f"batch_odds_{selected_ymd}"
            )
            if batch_imgs and st.button(f"選択した {len(batch_imgs)} 枚の画像を一括読み取り・反映", use_container_width=True):
                with st.spinner(f"Geminiが {len(batch_imgs)} 枚の画像から全レースのオッズを一括解析中..."):
                    cnt_h, cnt_r = parse_odds_from_images(batch_imgs, major_target_df, api_key)
                    if cnt_h > 0:
                        st.success(f"全 {cnt_r} レース・合計 {cnt_h} 頭分のオッズを一括反映しました！")
                        st.rerun()
                    else:
                        st.error("オッズを読み取れませんでした。馬名と単勝オッズが写っているスクショを選択してください。")

    mode_tab1, mode_tab2 = st.tabs(["📋 2勝クラス以上（開催場別）", "🎯 WIN5 対象レース"])
    rev_cond = {1: "良", 2: "稍", 3: "重", 4: "不"}

    with mode_tab1:
        selected_place = st.radio(
            "🏟️ 競馬場",
            places,
            index=places.index(st.session_state["active_place"]),
            horizontal=True
        )
        if selected_place != st.session_state["active_place"]:
            st.session_state["active_place"] = selected_place
            st.rerun()

        place_races = day_df[day_df["place_name"] == selected_place]
        for rid, grp in place_races.groupby("race_id", sort=False):
            r0 = grp.iloc[0]
            is_pre = int(r0["is_pre_draw"]) == 1
            surf = "芝" if r0["is_turf"] == 1 else "ダ"
            top_win = grp.sort_values("AI勝率", ascending=False).iloc[0]
            top_plc = grp.sort_values("AI複勝率", ascending=False).iloc[0]
            badge_cls = "badge-g" if "G" in r0["class_label"] else "badge-c"
            pre_badge = '<span class="badge-pre">⏳枠順未定</span> ' if is_pre else ""
            w_badge = render_waku_badge(top_win["bracket_num"], top_win["horse_num"], is_pre=is_pre)
            p_badge = render_waku_badge(top_plc["bracket_num"], top_plc["horse_num"], is_pre=is_pre)

            st.markdown(f"""
            <div class="race-card">
                <div class="race-title">
                    <span class="{badge_cls}">{r0['class_label']}</span> {pre_badge}{selected_place}{r0['race_num']}R {str(r0['race_name']).strip()}
                </div>
                <div class="race-sub">{surf}{r0['distance']}m（{len(grp)}頭）</div>
                <div class="race-pick">
                    <div class="pick-line"><span class="pick-label">🏆 勝率1位:</span>{w_badge}<span class="pick-horse">{top_win['horse_name']}</span><span class="pick-pct">({top_win['AI勝率']:.1f}%)</span></div>
                    <div class="pick-line"><span class="pick-label">🛡️ 複勝軸:</span>{p_badge}<span class="pick-horse">{top_plc['horse_name']}</span><span class="pick-pct">({top_plc['AI複勝率']:.0f}%)</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button(f"👉 {selected_place}{r0['race_num']}R 詳細・オッズ入力", key=f"btn_{rid}", use_container_width=True):
                st.session_state["selected_race_id"] = rid
                st.rerun()

    with mode_tab2:
        win5_df = day_df[day_df["is_win5"] == 1].sort_values(["post_time", "place_code", "race_num"])
        if len(win5_df) == 0:
            st.info("WIN5対象レースが見つかりません。")
        else:
            st.caption("※発走時刻順（全5レースの勝率上位候補）")
            for idx_w, (rid, grp) in enumerate(win5_df.groupby("race_id", sort=False), 1):
                r0 = grp.iloc[0]
                is_pre = int(r0["is_pre_draw"]) == 1
                surf = "芝" if r0["is_turf"] == 1 else "ダ"
                top2 = grp.sort_values("AI勝率", ascending=False).head(2)
                h1 = top2.iloc[0]
                pre_badge = '<span class="badge-pre">⏳枠順未定</span> ' if is_pre else ""
                h1_badge = render_waku_badge(h1["bracket_num"], h1["horse_num"], is_pre=is_pre)
                if len(top2) > 1:
                    h2 = top2.iloc[1]
                    h2_badge = render_waku_badge(h2["bracket_num"], h2["horse_num"], is_pre=is_pre)
                    h2_str = f'<div class="pick-line"><span class="pick-label">🥈 勝率2位:</span>{h2_badge}<span class="pick-horse">{h2["horse_name"]}</span><span class="pick-pct">({h2["AI勝率"]:.1f}%)</span></div>'
                else:
                    h2_str = ""

                st.markdown(f"""
                <div class="race-card">
                    <div class="race-title">
                        <span class="badge-g">WIN5 #{idx_w}</span> {pre_badge}{r0['place_name']}{r0['race_num']}R {str(r0['race_name']).strip()}
                    </div>
                    <div class="race-sub">{surf}{r0['distance']}m ｜ 馬場:{rev_cond.get(safe_cond_code(r0['ground_cond']), '良')}</div>
                    <div class="race-pick">
                        <div class="pick-line"><span class="pick-label">🥇 勝率1位:</span>{h1_badge}<span class="pick-horse">{h1['horse_name']}</span><span class="pick-pct">({h1['AI勝率']:.1f}%)</span></div>
                        {h2_str}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if st.button(f"👉 WIN5 #{idx_w}（{r0['place_name']}{r0['race_num']}R）詳細", key=f"wbtn_{rid}", use_container_width=True):
                    st.session_state["selected_race_id"] = rid
                    st.rerun()
