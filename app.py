import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import re
import time
from datetime import datetime, timezone, timedelta
from PIL import Image
from google import genai


JP_FACTOR_LABELS = {'rel_hybrid_oneturn': 'ターン数適性(周回/ワンターン)', 'rel_hybrid_straight_type': '直線タイプ適性', 'rel_hybrid_cond': '馬場適性', 'rel_hybrid_dist': '距離適性', 'rel_hybrid_place': 'コース適性', 'rel_jockey_wr': '騎手勝率優位', 'rel_avg3_speed': '近3走平均指数', 'rel_max3_speed': '近3走最高指数', 'rel_peak5_speed': '近5走ピーク指数', 'rel_surf_speed': '芝ダ適性指数', 'rel_clean_spd': '安定スピード指数', 'rel_adj_td': '補正タイム差優位', 'rel_best_adj_td': 'ベスト補正タイム差', 'rel_content_td': '内容評価タイム差', 'rel_min3_content_td': '近3走最高内容差', 'min3_time_diff': '近3走最小着差', 'rel_avg3_period_lvl': '近3走レースレベル', 'rel_max3_period_lvl': '近3走最高レベル', 'rel_true_lvl': '実質レースレベル', 'rel_impost': '斤量有利', 'rel_sire_cond': '父馬場適性', 'horse_hybrid_oneturn': 'ターン数実績(周回/ワンターン)', 'horse_hybrid_straight_type': '直線適性実績', 'horse_hybrid_cond': '馬場実績', 'horse_hybrid_dist': '距離実績', 'horse_hybrid_place': 'コース実績', 'horse_kire_score': '切れ味指数', 'horse_turn_speed': 'コーナー適性', 'horse_slope_speed': '坂適性', 'pace_fit_slow_kire': 'スロー瞬発力適性', 'pace_fit_slow_front': 'スロー先行力', 'senchoku_outer_score': '千直外枠適性', 'jockey_upgrade_diff': '騎手強化', 'class_proven_gap': '現級実績余裕', 'unlucky_gap': '前走不利見直し', 'avg3_unlucky': '近走不利見直し', 'pace_disadv_score': '前走展開不利', 'prev1_pace_disadv': '前走展開不利', 'dist_cut_plus': '距離短縮プラス', 'dist_ext_minus': '距離延長リスク', 'heavy_impost_jump': '斤量増リスク', 'dirt_inner_sand_risk': 'ダート内枠砂被りリスク', 'recent3_big_loss_cnt': '近3走大敗歴', 'layoff_spell': '休み明け', 'surface_change': '芝ダ替わり'}
def clean_text_jp(s):
    if isinstance(s, str):
        for _fk, _fv in JP_FACTOR_LABELS.items():
            s = s.replace(_fk, _fv)
    # 全角スペース・連続空白・改行を単一半角スペースに正規化
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"[\s\u3000]+", " ", str(s)).strip()

st.set_page_config(page_title="競馬AI予想", page_icon="🏇", layout="centered")

st.markdown("""
<style>
    .block-container {
        padding-top: 3.1rem !important;
        padding-bottom: 2.0rem !important;
        padding-left: 0.55rem !important;
        padding-right: 0.55rem !important;
    }
    div[data-testid="stVerticalBlock"] {
        gap: 0.38rem !important;
    }
    .badge-danger {
        display: inline-block;
        flex-shrink: 0;
        background-color: #dc2626 !important;
        color: #ffffff !important;
        padding: 1px 5px;
        border-radius: 4px;
        font-size: 0.65rem;
        font-weight: bold;
        line-height: 1.25;
        white-space: nowrap;
    }
    .factor-plus {
        font-size: 0.72rem;
        color: #065f46 !important;
        background-color: #ecfdf5 !important;
        border-left: 3px solid #10b981;
        padding: 3px 6px;
        border-radius: 3px;
        margin-top: 4px;
        line-height: 1.35;
        word-break: break-word;
    }
    .factor-danger {
        font-size: 0.72rem;
        color: #991b1b !important;
        background-color: #fef2f2 !important;
        border-left: 3px solid #ef4444;
        padding: 3px 6px;
        border-radius: 3px;
        margin-top: 4px;
        line-height: 1.35;
        word-break: break-word;
    }
    .go-banner-fire {
        background: linear-gradient(90deg, #dc2626, #ea580c) !important;
        color: #ffffff !important;
        padding: 8px 10px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 0.84rem;
        margin-bottom: 4px;
        line-height: 1.35;
    }
    .go-banner-std {
        background-color: #1d4ed8 !important;
        color: #ffffff !important;
        padding: 8px 10px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 0.84rem;
        margin-bottom: 4px;
        line-height: 1.35;
    }
    .go-banner-warn {
        background-color: #4b5563 !important;
        color: #ffffff !important;
        padding: 8px 10px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 0.84rem;
        margin-bottom: 4px;
        line-height: 1.35;
    }
    .race-card {
        border: 1px solid #d0d7de;
        border-radius: 10px;
        padding: 9px 10px;
        margin-bottom: 4px;
        background-color: #ffffff !important;
        color: #111111 !important;
    }
    .race-card b, .race-card span, .race-card div {
        color: inherit;
    }
    .race-title {
        font-weight: bold;
        font-size: 0.95rem;
        color: #111111 !important;
        margin-bottom: 2px;
        line-height: 1.35;
    }
    .race-sub {
        font-size: 0.76rem;
        color: #4b5563 !important;
        margin-bottom: 5px;
    }
    .race-pick {
        font-size: 0.82rem;
        color: #111111 !important;
        line-height: 1.45;
    }
    .pick-line {
        display: flex;
        align-items: center;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 2px;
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
        padding: 2px 5px;
        border-radius: 4px;
        font-size: 0.69rem;
        font-weight: bold;
    }
    .badge-c {
        background-color: #2563eb !important;
        color: #ffffff !important;
        padding: 2px 5px;
        border-radius: 4px;
        font-size: 0.69rem;
        font-weight: bold;
    }
    .badge-pre {
        background-color: #f59e0b !important;
        color: #111111 !important;
        padding: 2px 5px;
        border-radius: 4px;
        font-size: 0.69rem;
        font-weight: bold;
    }
    .badge-ocr-draw {
        background-color: #0d9488 !important;
        color: #ffffff !important;
        padding: 2px 5px;
        border-radius: 4px;
        font-size: 0.67rem;
        font-weight: bold;
    }
    .badge-odds-ok {
        background-color: #16a34a !important;
        color: #ffffff !important;
        padding: 2px 5px;
        border-radius: 4px;
        font-size: 0.67rem;
        font-weight: bold;
    }
    .badge-buy {
        display: inline-block;
        flex-shrink: 0;
        background-color: #15803d !important;
        color: #ffffff !important;
        padding: 1px 4px;
        border-radius: 4px;
        font-size: 0.65rem;
        font-weight: bold;
        line-height: 1.25;
        white-space: nowrap;
    }
    .badge-bias {
        background-color: #7c3aed !important;
        color: #ffffff !important;
        padding: 2px 5px;
        border-radius: 4px;
        font-size: 0.69rem;
        font-weight: bold;
    }
    .tag-mvp {
        background-color: #e0f2fe !important;
        color: #075985 !important;
        border: 1px solid #bae6fd;
        padding: 3px 6px;
        border-radius: 4px;
        font-size: 0.73rem;
        display: block;
        margin-top: 4px;
        line-height: 1.35;
        word-break: break-word;
    }
    .waku-badge {
        display: inline-block;
        flex-shrink: 0;
        min-width: 22px;
        padding: 1px 4px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75rem;
        text-align: center;
        margin-right: 4px;
        line-height: 1.25;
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

    /* 詳細画面の出走馬行（左右高さ統一・重なり防止） */
    .horse-row-box {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 6px 10px;
        background-color: #ffffff !important;
        color: #111111 !important;
        margin: 0 !important;
        box-sizing: border-box;
    }
    .horse-row-buy {
        border: 2px solid #16a34a !important;
        background-color: #f0fdf4 !important;
    }
    .horse-row-name {
        display: flex;
        align-items: center;
        gap: 3px;
        font-weight: bold;
        font-size: 0.84rem;
        color: #111111 !important;
        white-space: nowrap;
        overflow: hidden;
    }
    .horse-name-text {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        min-width: 0;
    }
    .horse-row-icon {
        flex-shrink: 0;
        font-size: 0.78rem;
    }
    .horse-row-stats {
        font-size: 0.73rem;
        color: #374151 !important;
        margin-top: 1px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .horse-row-fac {
        font-size: 0.66rem;
        margin-top: 1px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .bet-box {
        border: 1px solid #93c5fd;
        border-radius: 10px;
        padding: 9px 11px;
        background-color: #eff6ff !important;
        color: #111111 !important;
        margin-bottom: 6px;
        font-size: 0.86rem;
        line-height: 1.45;
    }
    .bet-box-title {
        font-weight: bold;
        font-size: 0.90rem;
        color: #1e3a8a !important;
        margin-bottom: 5px;
        border-bottom: 1px solid #bfdbfe;
        padding-bottom: 3px;
    }
    .bet-group {
        margin-bottom: 5px;
        color: #111111 !important;
    }
    .bet-group:last-child {
        margin-bottom: 0;
    }
    .bet-tag {
        display: inline-block;
        background-color: #1d4ed8 !important;
        color: #ffffff !important;
        font-weight: bold;
        font-size: 0.72rem;
        padding: 1px 6px;
        border-radius: 4px;
        margin-bottom: 2px;
    }
    .bet-line {
        padding-left: 4px;
        font-weight: bold;
        color: #111111 !important;
        font-size: 0.80rem;
    }
    .win5-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 4px 2px;
        border-bottom: 1px dashed #bfdbfe;
        font-size: 0.85rem;
    }
    .win5-row:last-child {
        border-bottom: none;
    }
    .win5-nums {
        font-weight: bold;
        font-size: 0.92rem;
        color: #1e3a8a !important;
    }
    .cmp-tbl {
        width: 100%;
        border-collapse: collapse;
        background: #ffffff !important;
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 6px;
    }
    .cmp-tbl th {
        background: #f3f4f6 !important;
        color: #374151 !important;
        font-size: 0.73rem;
        padding: 5px 4px;
        text-align: left;
        border-bottom: 1px solid #d1d5db;
        white-space: nowrap;
    }
    .cmp-tbl td {
        color: #111111 !important;
        font-size: 0.76rem;
        padding: 5px 4px;
        border-bottom: 1px solid #e5e7eb;
        white-space: nowrap;
    }
</style>
""", unsafe_allow_html=True)

def format_short_race_name(raw_name):
    name = clean_text_jp(raw_name)
    if not name or name == "nan":
        return ""
    name = re.sub(r"^第\d+回\s*", "", name)
    m = re.match(r"^.+?(?:賞|杯|記念)[\s ]*(.+)$", name)
    if m:
        core = m.group(1).strip()
        if len(core) >= 3 and not re.match(r"^[\(（]", core):
            name = core
    name = name.replace("フューチュリティステークス", "FS")
    name = name.replace("ステークス", "S")
    name = name.replace("ハンデキャップ", "H")
    name = name.replace("トロフィー", "T")
    return name

def calc_jra_bracket(horse_num, head_count):
    try:
        h = int(float(horse_num))
        n = int(float(head_count))
    except Exception:
        return 1
    if h <= 0 or n <= 0:
        return 1
    if n <= 8:
        return max(1, min(8, h))
    if n <= 16:
        single_brackets = 16 - n
        if h <= single_brackets:
            return h
        return single_brackets + (h - single_brackets + 1) // 2
    elif n == 17:
        return (h + 1) // 2 if h <= 14 else 8
    else:
        if h <= 12:
            return (h + 1) // 2
        elif h <= 15:
            return 7
        return 8

def render_waku_badge(bracket_num, horse_num, is_pre=False, head_count=None):
    if is_pre:
        return '<span class="waku-badge waku-1">⏳</span>'
    try:
        h_int = int(float(horse_num))
        h_str = f"{h_int:02d}"
    except Exception:
        h_int = 1
        h_str = "--"
    if head_count is not None:
        b = calc_jra_bracket(h_int, head_count)
    else:
        try:
            b = int(float(bracket_num))
            if b < 1 or b > 8:
                b = 1
        except Exception:
            b = 1
    return f'<span class="waku-badge waku-{b}">{h_str}</span>'

def pick_default_ymd(ymd_list):
    if not ymd_list:
        return ""
    if len(ymd_list) == 1:
        return ymd_list[0]
    jst_now = datetime.now(timezone(timedelta(hours=9)))
    today_mmdd = jst_now.strftime("%m/%d")
    if today_mmdd in ymd_list[1:]:
        return today_mmdd
    return ymd_list[0]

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
iso_cal = artifacts.get("iso_cal")
platt_win = artifacts.get("platt_win")
ranker_win = artifacts.get("ranker_win")
feature_cols = artifacts["feature_cols"]
cat_dtypes = artifacts["cat_dtypes"]

SHARED_STATE_FILE = "shared_app_state.json"

def _to_nk_race_id(jra_rid: str) -> str:
    s = str(jra_rid).strip()
    return (s[0:4] + s[8:16]) if len(s) == 16 else s

def get_target_weekend_ymds_jst() -> list[str]:
    import datetime
    jst = datetime.timezone(datetime.timedelta(hours=9))
    now = datetime.datetime.now(jst)
    wd = now.weekday()  # 0:月, 1:火, 2:水, 3:木, 4:金, 5:土, 6:日
    # 月(0)〜土(5)は今週の土曜日、日(6)は前日の土曜日を基準にする
    days_to_sat = (5 - wd) if wd <= 5 else -1
    sat = now + datetime.timedelta(days=days_to_sat)
    sun = sat + datetime.timedelta(days=1)
    return [sat.strftime("%Y%m%d"), sun.strftime("%Y%m%d")]

def fetch_day_live_odds_safe(day_df: pd.DataFrame, shared_store: dict, full_df: pd.DataFrame | None = None) -> tuple[int, int]:
    import urllib.request
    import random
    import re

    target_ymds = get_target_weekend_ymds_jst()
    base_df = full_df if full_df is not None else day_df

    # もし対象週末（例: 来週月曜以降に押した際の来週土日）がまだデータに無ければ、cloud_prepを実行して自動生成
    existing_ymds = set(base_df["year"].astype(str) + base_df["month_day"].astype(str).str.zfill(4))
    if not any(y in existing_ymds for y in target_ymds):
        try:
            import cloud_prep
            cloud_prep.main()
            st.cache_data.clear()
            base_df = pd.read_csv("weekend_features.csv", dtype={"race_id": str, "horse_id": str, "year": str, "month_day": str})
        except Exception:
            pass

    wk_ymds = base_df["year"].astype(str) + base_df["month_day"].astype(str).str.zfill(4)
    target_df = base_df[wk_ymds.isin(target_ymds)].copy()
    if len(target_df) == 0:
        target_df = day_df.copy()

    rids = target_df["race_id"].astype(str).unique().tolist()
    num_to_hid = {}
    name_to_hid = {}
    for _, r in target_df.iterrows():
        rid_s = str(r["race_id"])
        hid_s = str(r["horse_id"])
        # 枠順確定済み(is_pre_draw == 0)のときだけ馬番を登録する（仮連番を混ぜない）
        if pd.notna(r.get("horse_num")) and int(r["horse_num"]) > 0:
            num_to_hid[(rid_s, int(r["horse_num"]))] = hid_s
        hname_s = re.sub(r"\s+", "", str(r.get("horse_name", "")))
        if hname_s:
            name_to_hid[(rid_s, hname_s)] = hid_s

    ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    updated_races = 0
    updated_horses = 0

    debug_sample = []
    for idx, rid in enumerate(rids):
        if idx > 0:
            time.sleep(random.uniform(0.8, 1.5))
        nk_id = _to_nk_race_id(rid)
        r_updated = False

        shutuba_url = f"https://race.netkeiba.com/race/shutuba.html?race_id={nk_id}"
        idx_to_hid = {}
        hid_to_name = {}
        try:
            s_req = urllib.request.Request(shutuba_url, headers={"User-Agent": ua})
            s_raw = urllib.request.urlopen(s_req, timeout=10).read()
            s_html = s_raw.decode("euc-jp", errors="ignore")
            if "HorseList" not in s_html:
                s_html = s_raw.decode("utf-8", errors="ignore")

            for tr_m in re.finditer(r'<tr([^>]*)>(.*?)</tr>', s_html, flags=re.S):
                tr_tag, tr_body = tr_m.group(1), tr_m.group(2)
                if "HorseList" not in tr_tag:
                    continue
                m_h = re.search(r'class="HorseName"[^>]*>.*?<a[^>]*>(.*?)</a>', tr_body, flags=re.S)
                if not m_h:
                    continue
                bamei = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", m_h.group(1)))
                hid = name_to_hid.get((rid, bamei))
                if not hid:
                    continue
                hid_to_name[hid] = bamei

                m_trid = re.search(r'id="tr_(\d+)"', tr_tag)
                if m_trid:
                    idx_to_hid[int(m_trid.group(1))] = hid

                tds = [re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", x)) for x in re.findall(r"<td[^>]*>(.*?)</td>", tr_body, flags=re.S)]
                if len(tds) > 1 and tds[1].isdigit():
                    umaban_i = int(tds[1])
                    if 1 <= umaban_i <= 18:
                        shared_store["draw_dict"][f"{rid}_{hid}"] = {"umaban": umaban_i}
                        num_to_hid[(rid, umaban_i)] = hid
                        r_updated = True

                m_pop = re.search(r'<td[^>]*class="[^"]*(?:Popular|Odds)[^"]*"[^>]*>(.*?)</td>', tr_body, flags=re.S)
                if m_pop:
                    pop_txt = re.sub(r"<[^>]+>", "", m_pop.group(1)).strip()
                    m_num = re.search(r"(\d+\.\d+)", pop_txt)
                    if m_num and 1.0 <= float(m_num.group(1)) <= 999.9:
                        val = float(m_num.group(1))
                        shared_store["odds_dict"][f"{rid}_{hid}"] = val
                        updated_horses += 1
                        r_updated = True
                        if len(debug_sample) < 3:
                            debug_sample.append(f"HTML:{bamei}={val}")
        except Exception as e:
            if len(debug_sample) < 2:
                debug_sample.append(f"HTML_ERR:{type(e).__name__}")

        for act in ["update", "init"]:
            api_url = f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={nk_id}&type=1&action={act}&output=json"
            req = urllib.request.Request(api_url, headers={"User-Agent": ua, "Referer": shutuba_url})
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                raw_odds = data.get("data", {}).get("odds", {}).get("1", {})
                if isinstance(raw_odds, dict) and raw_odds:
                    for key_str, vals in raw_odds.items():
                        if key_str.isdigit() and isinstance(vals, list) and len(vals) > 0:
                            val = float(vals[0])
                            k_int = int(key_str)
                            hid = num_to_hid.get((rid, k_int)) or idx_to_hid.get(k_int)
                            if val >= 1.0 and hid:
                                shared_store["odds_dict"][f"{rid}_{hid}"] = val
                                updated_horses += 1
                                r_updated = True
                                if len(debug_sample) < 3:
                                    debug_sample.append(f"API({act}):{hid_to_name.get(hid, hid)}={val}")
                    if r_updated:
                        break
            except Exception:
                pass

        if r_updated:
            updated_races += 1

    if debug_sample:
        st.toast("取得詳細: " + " / ".join(debug_sample), icon="🔍")
    return updated_races, updated_horses

@st.cache_resource
def _get_shared_store_cached(mtime: float):
    return _build_shared_store()

def get_shared_store():
    mtime = os.path.getmtime(SHARED_STATE_FILE) if os.path.exists(SHARED_STATE_FILE) else 0.0
    return _get_shared_store_cached(mtime)



def _build_shared_store():
    store = {
        "odds_dict": {},
        "draw_dict": {},
        "place_conds": {},
        "place_bias": {},
        "custom_win5": {},
        "sync_version": 0
    }
    if os.path.exists(SHARED_STATE_FILE):
        try:
            with open(SHARED_STATE_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                store["odds_dict"].update(saved.get("odds_dict", {}))
                store["draw_dict"].update(saved.get("draw_dict", {}))
                store["place_bias"].update(saved.get("place_bias", {}))
                for k_w5, v_w5 in saved.get("custom_win5", {}).items():
                    if v_w5:
                        store["custom_win5"][k_w5] = v_w5
                store["sync_version"] = int(saved.get("sync_version", 0))
                for k, v in saved.get("place_conds", {}).items():
                    parts = k.split("||", 1)
                    if len(parts) == 2:
                        store["place_conds"][(parts[0], parts[1])] = v
        except Exception:
            pass
    return store

def save_shared_store():
    store = get_shared_store()
    store["sync_version"] = int(store.get("sync_version", 0)) + 1
    try:
        serializable = {
            "odds_dict": store["odds_dict"],
            "draw_dict": store["draw_dict"],
            "place_bias": store["place_bias"],
            "custom_win5": store["custom_win5"],
            "sync_version": store["sync_version"],
            "place_conds": {f"{k[0]}||{k[1]}": v for k, v in store["place_conds"].items()}
        }
        with open(SHARED_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False)
        _get_shared_store_cached.clear()
    except Exception:
        pass

shared_store = get_shared_store()

if "page_mode" not in st.session_state:
    st.session_state["page_mode"] = "🏇 週末予想"
if "home_subtab" not in st.session_state:
    st.session_state["home_subtab"] = "📋 2勝クラス以上（開催場別）"
if "selected_race_id" not in st.session_state:
    st.session_state["selected_race_id"] = None
if "detail_from_win5" not in st.session_state:
    st.session_state["detail_from_win5"] = False
if "confirm_clear_odds" not in st.session_state:
    st.session_state["confirm_clear_odds"] = False

def get_api_key():
    try:
        val = st.secrets.get("GEMINI_API_KEY")
        if val:
            return val
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")

def safe_cond_code(val):
    try:
        c = int(float(val))
        return c if 1 <= c <= 4 else 1
    except Exception:
        return 1

BIAS_OPTIONS = [
    "フラット（補正なし）",
    "⚡ 前・内有利（先行・内枠加点）",
    "🌊 外差し有利（末脚・外枠加点）"
]

def apply_track_bias(d):
    mult = np.ones(len(d), dtype=float)
    pos_ratio = pd.to_numeric(d.get("avg3_pos_ratio", 0.5), errors="coerce").fillna(0.5).values
    l3_rank = pd.to_numeric(d.get("avg3_last3f_rank", 6.0), errors="coerce").fillna(6.0).values
    head_cnt = pd.to_numeric(d.get("actual_head_count", d.get("head_count", 14)), errors="coerce").fillna(14).clip(lower=1).values
    horse_num = pd.to_numeric(d.get("horse_num", 7), errors="coerce").fillna(7).values
    is_pre = pd.to_numeric(d.get("is_pre_draw", 0), errors="coerce").fillna(0).values
    waku_ratio = np.where(is_pre == 1, 0.5, horse_num / head_cnt)

    for idx, row in enumerate(d.itertuples()):
        b_mode = shared_store["place_bias"].get(row.place_name, "フラット（補正なし）")
        if b_mode == "⚡ 前・内有利（先行・内枠加点）":
            front_score = np.clip((0.50 - pos_ratio[idx]) / 0.35, -0.5, 0.8)
            inner_score = np.clip((0.50 - waku_ratio[idx]) / 0.50, -0.4, 0.5)
            mult[idx] = 1.0 + 0.11 * front_score + 0.06 * inner_score
        elif b_mode == "🌊 外差し有利（末脚・外枠加点）":
            kire_score = np.clip((6.0 - l3_rank[idx]) / 5.0, -0.4, 0.8)
            closer_score = np.clip((pos_ratio[idx] - 0.35) / 0.45, -0.4, 0.6)
            outer_score = np.clip((waku_ratio[idx] - 0.50) / 0.50, -0.3, 0.4)
            mult[idx] = 1.0 + 0.10 * kire_score + 0.07 * closer_score + 0.05 * outer_score

    mult = np.clip(mult, 0.85, 1.18)
    d["adj_win"] = d["raw_win"] * mult
    d["adj_place"] = d["raw_place"] * np.sqrt(mult)
    return d

def run_ai_prediction(df, place_weight=0.80):
    d = df.copy()
    for _col_s in ["horse_name", "race_name", "place_name"]:
        if _col_s in d.columns:
            d[_col_s] = d[_col_s].apply(clean_text_jp)

    d["is_ocr_draw"] = 0
    d["actual_head_count"] = d.groupby("race_id")["horse_id"].transform("count")
    d["short_race_name"] = d["race_name"].apply(format_short_race_name)

    if len(shared_store["draw_dict"]) > 0:
        new_hnums = d['horse_num'].to_numpy(copy=True)
        has_ocr_draw = d['is_ocr_draw'].to_numpy(copy=True)
        for i in range(len(d)):
            _draw_key = f"{d.iloc[i]['race_id']}_{d.iloc[i]['horse_id']}"
            info = shared_store['draw_dict'].get(_draw_key)
            if info is not None:
                u_val = info['umaban'] if isinstance(info, dict) else info
                if u_val is not None:
                    new_hnums[i] = int(u_val)
                    has_ocr_draw[i] = 1
        d['horse_num'] = new_hnums
        d['is_ocr_draw'] = has_ocr_draw
        d["has_ocr_draw"] = has_ocr_draw

        race_ocr_ratio = d.groupby("race_id")["has_ocr_draw"].transform("mean")
        d["is_ocr_draw"] = ((d["is_pre_draw"] == 1) & (race_ocr_ratio >= 0.5)).astype(int)
        d["is_pre_draw"] = np.where(race_ocr_ratio >= 0.5, 0, d["is_pre_draw"])

    d["bracket_num"] = [
        4 if int(r.is_pre_draw) == 1 else calc_jra_bracket(r.horse_num, r.actual_head_count)
        for r in d.itertuples()
    ]

    def get_cond(row):
        key = (row["place_name"], "turf" if row["is_turf"] == 1 else "dirt")
        if key in shared_store["place_conds"]:
            return safe_cond_code(shared_store["place_conds"][key])
        return safe_cond_code(row.get("ground_cond", 1))

    d["ground_cond"] = d.apply(get_cond, axis=1)
    d["is_heavy"] = (d["ground_cond"] >= 3).astype(int)

    X = d[feature_cols].copy()
    if (d["is_pre_draw"] == 1).any():
        pre_mask = d["is_pre_draw"] == 1
        X.loc[pre_mask, "bracket_num"] = 4
        X.loc[pre_mask, "horse_num"] = (d.loc[pre_mask, "actual_head_count"] / 2.0).round().astype(int)

    cat_set = set(cat_dtypes.keys())
    for col in X.columns:
        if col in cat_set:
            X[col] = X[col].fillna("unknown").astype(cat_dtypes[col])
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)

    raw_w_base = model_win.predict_proba(X)[:, 1]
    if iso_cal is not None:
        _p_iso = iso_cal.transform(raw_w_base)
    else:
        _p_iso = raw_w_base
    if platt_win is not None:
        _p_platt = platt_win.predict_proba(raw_w_base.reshape(-1, 1))[:, 1]
        _p_blend = 0.5 * _p_iso + 0.5 * _p_platt
    else:
        _p_blend = _p_iso
    # === 3連系特化：ランキング用ブレンド設定 ===
    # 0.80 -> 分類20 : 複勝80（実運用79Rトップ & 2,000R高安定）
    # 1.00 -> 分類0  : 複勝100（2,000R全指標1位）
    PLACE_WEIGHT = float(place_weight)
    WIN_WEIGHT = 1.0 - PLACE_WEIGHT

    _p_win_raw = pd.Series(raw_w_base, index=d.index)
    _n_win = _p_win_raw / _p_win_raw.groupby(d["race_id"]).transform("sum").replace(0, 1)

    _p_place_arr = model_place.predict_proba(X)[:, 1]
    _p_place_raw = pd.Series(_p_place_arr, index=d.index)
    _n_place = _p_place_raw / _p_place_raw.groupby(d["race_id"]).transform("sum").replace(0, 1)

    raw_w = (WIN_WEIGHT * _n_win + PLACE_WEIGHT * _n_place).values
    d["raw_win"] = raw_w
    d["raw_place"] = _p_place_arr

    d = apply_track_bias(d)

    d["AI勝率"] = d["adj_win"] / d.groupby("race_id")["adj_win"].transform("sum") * 100
    d["AI複勝率"] = d["adj_place"] / d.groupby("race_id")["adj_place"].transform("sum") * 300
    def _resolve_odds(r):
        k = f"{r['race_id']}_{r['horse_id']}"
        if k in shared_store["odds_dict"]:
            return 1, float(shared_store["odds_dict"][k])
        return 0, 10.0

    _resolved = [_resolve_odds(r) for _, r in d.iterrows()]
    d["has_custom_odds"] = [x[0] for x in _resolved]
    d["オッズ"] = [x[1] for x in _resolved]
    d["期待値"] = (d["AI勝率"] / 100.0) * d["オッズ"]
    _tie_bonus = d["raw_win"] * 1e-5 - pd.to_numeric(d.get("rk_speed", 99), errors="coerce").fillna(99) * 1e-7
    d["AI順位"] = (d["AI勝率"] + _tie_bonus).groupby(d["race_id"]).rank(ascending=False, method="first")
    d["オッズ人気"] = d.groupby("race_id")["オッズ"].rank(ascending=True, method="min")
    _gold_mask = (d["AI勝率"] >= 10.0) & (d["期待値"] >= 1.20) & (d["オッズ"] <= 60.0)
    _ev_rank_in_cand = d.where(_gold_mask).groupby("race_id")["期待値"].rank(ascending=False, method="first")
    d["黄金ゾーン"] = np.where(_gold_mask & (_ev_rank_in_cand <= 2), "🎯買い", "")
    _rk_s = d["rk_speed"] if "rk_speed" in d.columns else (d["指数順位"] if "指数順位" in d.columns else 99)
    _rk_l = d["rk_level"] if "rk_level" in d.columns else (d["水準順位"] if "水準順位" in d.columns else 99)
    d["is_golden_horse"] = ((d["AI順位"] == 1) & (_rk_s == 1) & (_rk_l == 1)).astype(int)
    d["危険人気"] = np.where(
        (d["has_custom_odds"] == 1) & (d["オッズ人気"] <= 3) & ((d["AI順位"] >= 10) | ((d["勝率(%)"] if "勝率(%)" in d.columns else (d["勝率"] if "勝率" in d.columns else d["init_win_rate"])) < 5.0)),
        "⚠️危険人気",
        ""
    )
    d["ymd_label"] = d["month_day"].apply(lambda x: f"{str(x).zfill(4)[:2]}/{str(x).zfill(4)[2:]}")
    if "grade_code" in d.columns and "class_label" in d.columns:
        _gc = d["grade_code"].astype(str).str.strip().str.upper()
        d.loc[_gc.isin(["A", "1"]), "class_label"] = "G1"
        d.loc[_gc.isin(["B", "2"]), "class_label"] = "G2"
        d.loc[_gc.isin(["C", "3"]), "class_label"] = "G3"
    if "short_race_name" in d.columns and "class_label" in d.columns:
        _rn = d["short_race_name"].astype(str)
        d.loc[_rn.str.contains("阪神JF|朝日杯|有馬記念|ホープフル|日本ダービー|ジャパンC|天皇賞|宝塚記念|有馬|菊花賞|皐月賞|桜花賞|オークス|安田記念|マイルCS|スプリンターズ|高松宮|大阪杯|フェブラリー|チャンピオンズ|ヴィクトリア|エリザベス|NHKマイル|秋華賞", regex=True, na=False), "class_label"] = "G1"
    return d

def detect_live_track_bias(place_name, ymd_str):
    place_rev = {'札幌':'01','函館':'02','福島':'03','新潟':'04','東京':'05','中山':'06','中京':'07','京都':'08','阪神':'09','小倉':'10'}
    p_code = place_rev.get(place_name)
    if not p_code:
        return None, "対象競馬場コード不明"
    md = ymd_str.replace("/", "").zfill(4)
    rows = []
    try:
        import psycopg2
        with open("predict_prep.py", "r", encoding="utf-8") as fp:
            s_pp = fp.read()
        m_cp = re.search(r"conn_params\s*=\s*\{.*?\}", s_pp, re.S)
        ns_cp = {}
        exec(m_cp.group(0), ns_cp)
        with psycopg2.connect(**ns_cp["conn_params"]) as conn:
            sql_b = f"""
            SELECT ra.track_code, se.kakutei_chakujun::int AS rank, se.corner_4::int AS c4, ra.shusso_tosu::int AS tosu
            FROM jvd_ra ra
            JOIN jvd_se se ON ra.kaisai_nen=se.kaisai_nen AND ra.kaisai_tsukihi=se.kaisai_tsukihi
              AND ra.keibajo_code=se.keibajo_code AND ra.kaisai_kai=se.kaisai_kai
              AND ra.kaisai_nichime=se.kaisai_nichime AND ra.race_bango=se.race_bango
            WHERE ra.kaisai_tsukihi = '{md}' AND ra.keibajo_code = '{p_code}'
              AND ra.track_code < '50'
              AND se.kakutei_chakujun ~ '^[0-9]+$' AND se.kakutei_chakujun::int BETWEEN 1 AND 3
              AND se.corner_4 ~ '^[0-9]+$' AND se.corner_4::int >= 1
            ORDER BY ra.kaisai_nen DESC
            """
            df_b = pd.read_sql(sql_b, conn)
            if len(df_b) > 0:
                rows = df_b.to_dict("records")
    except Exception:
        pass

    if len(rows) < 6:
        return None, f"{place_name}の当日確定レースデータが不足しています（最低2R以上の確定結果が必要）"

    df_res = pd.DataFrame(rows)
    df_res["pos_ratio"] = df_res["c4"] / df_res["tosu"].clip(lower=1)
    front_rate = (df_res["pos_ratio"] <= 0.30).mean()
    back_rate = (df_res["pos_ratio"] >= 0.60).mean()
    n_races = max(1, len(df_res) // 3)

    if front_rate >= 0.55:
        rec = "⚡ 前・内有利（先行・内枠加点）"
        msg = f"完了{n_races}R中、3着内の{front_rate*100:.0f}%が4角30%以内"
    elif back_rate >= 0.45:
        rec = "🌊 外差し有利（末脚・外枠加点）"
        msg = f"完了{n_races}R中、3着内の{back_rate*100:.0f}%が4角後方"
    else:
        rec = "フラット（補正なし）"
        msg = f"完了{n_races}R集計: 先行{front_rate*100:.0f}% / 差し{back_rate*100:.0f}%"
    return rec, msg

def prepare_ocr_image(up_file, max_width=1200):
    img = Image.open(up_file).convert("RGB")
    if img.width > max_width:
        ratio = max_width / float(img.width)
        new_h = int(img.height * ratio)
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    return img

def norm_horse_name(s):
    s = clean_text_jp(s)
    s = re.sub(r"[\s ・\[\]\(\)（）地外マル父0-9０-９\.\-]", "", s)
    return s

def generate_gemini_with_fallback(client, contents_payload):
    candidate_models = ["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-2.5-flash-lite"]
    last_err = None
    for m_name in candidate_models:
        try:
            return client.models.generate_content(
                model=m_name,
                contents=contents_payload
            )
        except Exception as e:
            last_err = e
            err_str = str(e)
            if any(code in err_str for code in ["503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND"]):
                time.sleep(1)
                continue
            else:
                raise e
    raise last_err if last_err else RuntimeError("Gemini API応答が得られませんでした。")

def parse_draw_and_odds_from_images(uploaded_files, target_races_df, api_key):
    client = genai.Client(api_key=api_key)
    prompt_ocr = """
添付されたすべての競馬出馬表・オッズスクリーンショット画像から、写っている全頭の「馬名(カタカナ)」「馬番(1〜18の整数、不明ならnull)」「単勝オッズ(小数、未発表ならnull)」を読み取り、以下のJSON辞書形式のみで出力してください。
※左側にある色付き四角内の数字が「馬番」、右端の赤い/黒い小数が「単勝オッズ」です（枠番が「--」の場合は馬番だけ読み取ってください）。
余計な説明文やマークダウン記号（```json など）は一切不要です。
例: {"メイショウバルク": {"umaban": 6, "odds": 3.5}, "ユウトザレン": {"umaban": 9, "odds": 4.2}}
"""
    contents_payload = [prepare_ocr_image(f) for f in uploaded_files]
    contents_payload.append(prompt_ocr)

    res = generate_gemini_with_fallback(client, contents_payload)

    txt = res.text.strip().replace("```json", "").replace("```", "").strip()
    start_idx = txt.find("{")
    end_idx = txt.rfind("}")
    if start_idx != -1 and end_idx != -1:
        txt = txt[start_idx:end_idx + 1]

    merged_data = json.loads(txt)
    if not isinstance(merged_data, dict):
        return 0, 0, 0

    matched_odds_cnt = 0
    matched_draw_cnt = 0
    matched_races = set()

    for _, r_horse in target_races_df.iterrows():
        h_name = norm_horse_name(r_horse["horse_name"])
        h_cnt = int(r_horse.get("actual_head_count", r_horse.get("head_count", 16)))
        for k_name, info in merged_data.items():
            kn = norm_horse_name(k_name)
            if not kn or not h_name:
                continue
            if kn != h_name and kn not in h_name and h_name not in kn:
                continue

            key = f"{r_horse['race_id']}_{r_horse['horse_id']}"
            if isinstance(info, (int, float)):
                val = float(info)
                if val >= 1.0:
                    shared_store["odds_dict"][key] = val
                    matched_odds_cnt += 1
                    matched_races.add(r_horse["race_id"])
            elif isinstance(info, dict):
                raw_odds = info.get("odds")
                if raw_odds is not None:
                    try:
                        val = float(raw_odds)
                        if val >= 1.0:
                            shared_store["odds_dict"][key] = val
                            matched_odds_cnt += 1
                            matched_races.add(r_horse["race_id"])
                    except Exception:
                        pass

                raw_u = info.get("umaban")
                if raw_u is not None:
                    try:
                        u_int = int(float(raw_u))
                        if 1 <= u_int <= 18:
                            w_int = calc_jra_bracket(u_int, h_cnt)
                            shared_store["draw_dict"][key] = {"waku": w_int, "umaban": u_int}
                            matched_draw_cnt += 1
                            matched_races.add(r_horse["race_id"])
                    except Exception:
                        pass
            break

    if matched_odds_cnt > 0 or matched_draw_cnt > 0:
        save_shared_store()
    return matched_draw_cnt, matched_odds_cnt, len(matched_races)

def load_bet_strategy_rules():
    if os.path.exists("bet_strategy_rules.json"):
        try:
            with open("bet_strategy_rules.json", "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def load_bet_strategy_rules():
    if os.path.exists("bet_strategy_rules.json"):
        try:
            with open("bet_strategy_rules.json", "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def generate_recommended_bets(race_df, min_win_pct, min_ev):
    df_w = race_df.sort_values("AI勝率", ascending=False).reset_index(drop=True)
    df_p = race_df.sort_values("AI複勝率", ascending=False).reset_index(drop=True)

    filtered = race_df[
        (race_df["AI勝率"] >= min_win_pct) & (race_df["期待値"] >= min_ev) & (race_df["オッズ"] <= 60.0)
    ].sort_values("期待値", ascending=False)

    def fmt_num(row):
        return f"{int(row['horse_num']):02d}"

    if len(filtered) > 0:
        win_picks = filtered.head(2)
        win_str = "/".join([fmt_num(r) for _, r in win_picks.iterrows()])
    else:
        win_str = "該当なし"

    axis = df_p.iloc[0]
    opp_candidates = []
    for _, r in df_w.head(3).iterrows():
        if r["horse_id"] != axis["horse_id"] and r["horse_id"] not in [x["horse_id"] for x in opp_candidates]:
            opp_candidates.append(r)
    for _, r in filtered.iterrows():
        if r["horse_id"] != axis["horse_id"] and r["horse_id"] not in [x["horse_id"] for x in opp_candidates]:
            opp_candidates.append(r)
    opps_umaren = opp_candidates[:3]
    opp_str = "/".join([fmt_num(r) for r in opps_umaren])
    umaren_str = f"軸 {fmt_num(axis)} 相手 {opp_str}"

    top1 = df_w.iloc[0]
    p1 = int(top1.get("オッズ人気", 99))
    w1 = float(top1.get("AI勝率", 0.0))

    if p1 == 1:
        pop_grp = "AI1位=1人気"
    elif p1 in (2, 3):
        pop_grp = "AI1位=2-3人気"
    else:
        pop_grp = "AI1位=4人気以下"

    if w1 < 30.0:
        wr_grp = "勝率30%未満"
    elif w1 < 45.0:
        wr_grp = "勝率30-45%"
    else:
        wr_grp = "勝率45%以上"

    cond_key = f"{pop_grp} | {wr_grp}"
    rules = load_bet_strategy_rules()
    rule = rules.get(cond_key)

    a_nums = [fmt_num(df_w.iloc[i]) for i in range(min(6, len(df_w)))]
    while len(a_nums) < 6:
        a_nums.append("--")
    a1, a2, a3, a4, a5, a6 = a_nums[:6]

    best_bet_name = "三連複 AI1軸→2-5(6点)"
    best_bet_detail = f"軸 {a1} － 相手 {a2}/{a3}/{a4}/{a5}"
    best_stat_note = ""

    if rule:
        bn = rule.get("best_bet", "")
        best_bet_name = bn
        roi_a = rule.get("roi_all", 0.0)
        roi_r = rule.get("roi_recent", 0.0)
        best_stat_note = f"全期間{roi_a:.1f}% / 直近6M {roi_r:.1f}%"

        if "三連単_1-2折返" in bn:
            best_bet_detail = f"1・2着:{a1}/{a2} ⇔ 3着:{a3}/{a4}/{a5} (6点)"
        elif "三連単_1着固定" in bn:
            best_bet_detail = f"1着:{a1} → 2着:{a2}/{a3} → 3着:{a2}/{a3}/{a4}/{a5} (6点)"
        elif "三連複_AI1-4BOX" in bn:
            best_bet_detail = f"BOX: {a1}/{a2}/{a3}/{a4} (4点)"
        elif "三連複_AI1軸→2-5" in bn:
            best_bet_detail = f"軸:{a1} － 相手:{a2}/{a3}/{a4}/{a5} (6点)"
        elif "三連複_F" in bn:
            best_bet_detail = f"1列:{a1} / 2列:{a2},{a3} / 3列:{a2},{a3},{a4},{a5},{a6} (7点)"
        elif "馬連_AI1→2-4" in bn:
            best_bet_detail = f"軸:{a1} － 相手:{a2}/{a3}/{a4} (3点)"
        elif "ワイド" in bn:
            best_bet_detail = f"軸:{a1} － 相手:{a2}/{a3} (2点)"

    bm_ids = set(filtered.head(2)["horse_id"].astype(str))
    if str(top1["horse_id"]) in bm_ids:
        bm_note = "🔥買い目印=AI1位（三連単1着固定/単勝が最有力）"
    elif len(bm_ids) > 0:
        bm_note = "🎯買い目印=AI2位以下（三連複1-4BOX/三連単折返が有力）"
    else:
        bm_note = "⚠️買い目印なし（見送り or 少額推奨）"

    strategy_info = {
        "cond_key": cond_key,
        "best_bet_name": best_bet_name,
        "best_bet_detail": best_bet_detail,
        "best_stat_note": best_stat_note,
        "bm_note": bm_note
    }

    col1 = [axis]
    col2 = []
    for _, r in pd.concat([df_w.head(3), df_p.head(3)]).drop_duplicates("horse_id").iterrows():
        if r["horse_id"] != axis["horse_id"]:
            col2.append(r)
        if len(col2) >= 2:
            break

    col3 = list(col2)
    for _, r in pd.concat([df_w.head(4), filtered.head(3)]).drop_duplicates("horse_id").iterrows():
        if r["horse_id"] != axis["horse_id"] and r["horse_id"] not in [x["horse_id"] for x in col3]:
            col3.append(r)
        if len(col3) >= 4:
            break

    c1_str = fmt_num(col1[0])
    c2_str = "/".join([fmt_num(r) for r in col2])
    c3_str = "/".join([fmt_num(r) for r in col3])

    return win_str, umaren_str, c1_str, c2_str, c3_str, bm_ids, strategy_info

def render_html_table(headers, rows_data):
    th_html = "".join([f"<th>{h}</th>" for h in headers])
    tr_html = "".join([
        "<tr>" + "".join([f"<td>{v}</td>" for v in r]) + "</tr>"
        for r in rows_data
    ])
    return f'<table class="cmp-tbl"><thead><tr>{th_html}</tr></thead><tbody>{tr_html}</tbody></table>'

with st.sidebar:
    st.markdown("### ⚙️ AIモデル比率設定")
    preset_mode = st.radio(
        "プリセット",
        ["標準（分類20 : 複勝80）", "3連複特化（複勝100%）", "カスタム"],
        index=0,
        help="実運用79Rトップの『20:80』と、過去2,000R全指標1位の『複勝100%』をワンタップで切り替えられます。"
    )
    if preset_mode == "標準（分類20 : 複勝80）":
        place_weight_val = 0.80
    elif preset_mode == "3連複特化（複勝100%）":
        place_weight_val = 1.00
    else:
        place_weight_val = st.slider("複勝モデルの比重", 0.0, 1.0, 0.80, 0.10)
    st.caption(f"現在: **分類 {int(round((1-place_weight_val)*100))}% : 複勝 {int(round(place_weight_val*100))}%**")

df_pred = run_ai_prediction(df_raw, place_weight=place_weight_val)
sync_ver = int(shared_store.get("sync_version", 0))

ymd_list = sorted(df_pred["ymd_label"].unique().tolist())
if "active_ymd" not in st.session_state or st.session_state["active_ymd"] not in ymd_list:
    st.session_state["active_ymd"] = pick_default_ymd(ymd_list)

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
        st.info("まだ確定済みの照合データがありません。週末のレース終了後に `update_weekend.bat` を実行すると自動集計されます。")
    else:
        rev_all = pd.read_csv("review_results.csv", dtype={"race_id": str})
        if len(rev_all) == 0:
            st.info("確定済みレースデータがまだ0件です。")
        else:
            for _sc in ["horse_name", "race_name", "place_name", "plus_factors", "minus_factors"]:
                if _sc in rev_all.columns:
                    rev_all[_sc] = rev_all[_sc].apply(clean_text_jp)

            rev_all["ymd"] = rev_all["year"].astype(str) + rev_all["month_day"].astype(str).str.zfill(4)
            rev_all["ymd_disp"] = rev_all["ymd"].apply(lambda x: f"{x[:4]}/{x[4:6]}/{x[6:]}")
            rev_all["init_ev"] = (rev_all["init_win_rate"] / 100.0) * rev_all["actual_odds"]
            _g_mask = (rev_all["init_win_rate"] >= 10.0) & (rev_all["init_ev"] >= 1.20) & (rev_all["actual_odds"] <= 60.0)
            _g_rk = rev_all.where(_g_mask).groupby("race_id")["init_ev"].rank(ascending=False, method="first")
            rev_all["is_buy_mark"] = (_g_mask & (_g_rk <= 2)).astype(int)
            rev_all["odds_pop_rev"] = rev_all.groupby("race_id")["actual_odds"].rank(ascending=True, method="min")
            rev_all["is_danger_pop"] = (
                (rev_all["odds_pop_rev"] <= 3) & ((rev_all["rk_total"] >= 10) | (rev_all["init_win_rate"] < 5.0))
            ).astype(int)

            def calc_buymark_stats(df_sub):
                t_races = w_bets = w_hits = p_hits = wd_bets = wd_hits = 0
                w_ret = p_ret = wd_ret = 0.0
                for rid_s, grp_s in df_sub.groupby("race_id"):
                    cands_s = grp_s[grp_s["is_buy_mark"] == 1]
                    if len(cands_s) == 0:
                        continue
                    t_races += 1
                    top1_rows = grp_s[grp_s["rk_total"] == 1]
                    axis_u = int(top1_rows.iloc[0]["horse_num"]) if len(top1_rows) > 0 else -1
                    wd_map_r = {}
                    w_raw = str(grp_s.iloc[0].get("wide_payouts") or "")
                    for seg in w_raw.split("|"):
                        if ":" in seg:
                            pk, pv = seg.split(":", 1)
                            try:
                                wd_map_r[pk] = float(pv)
                            except Exception:
                                pass
                    for _, cr in cands_s.iterrows():
                        u_n = int(cr["horse_num"])
                        w_bets += 1
                        if int(cr["actual_rank"]) == 1:
                            w_hits += 1
                            w_ret += float(cr["actual_odds"])
                        if int(cr["actual_rank"]) <= 3:
                            p_hits += 1
                            p_obs = float(cr.get("place_odds", 0.0) or 0.0)
                            p_ret += p_obs if p_obs > 0 else max(1.1, round(float(cr["actual_odds"]) * 0.28, 1))
                        if axis_u > 0 and u_n != axis_u:
                            wd_bets += 1
                            pair_k = f"{min(axis_u, u_n):02d}-{max(axis_u, u_n):02d}"
                            wp = wd_map_r.get(pair_k, 0.0)
                            if wp > 0:
                                wd_hits += 1
                                wd_ret += wp
                tot_b = w_bets * 2 + wd_bets
                tot_r = w_ret + p_ret + wd_ret
                return {
                    "t_races": t_races, "w_bets": w_bets,
                    "w_hit_r": w_hits / max(w_bets, 1) * 100,
                    "w_roi": w_ret / max(w_bets, 1) * 100,
                    "p_hit_r": p_hits / max(w_bets, 1) * 100,
                    "p_roi": p_ret / max(w_bets, 1) * 100,
                    "wd_bets": wd_bets,
                    "wd_hit_r": wd_hits / max(wd_bets, 1) * 100,
                    "wd_roi": wd_ret / max(wd_bets, 1) * 100,
                    "tot_roi": tot_r / max(tot_b, 1) * 100,
                }

            # weekend_features.csv 等から race_id -> 芝/ダート を補完
            _surf_map = {}
            if "surface" in rev_all.columns:
                for _r in rev_all[["race_id", "surface"]].drop_duplicates("race_id").itertuples():
                    _sv = str(_r.surface or "")
                    _surf_map[str(_r.race_id)] = "芝" if "芝" in _sv else ("ダート" if "ダ" in _sv else "その他")
            def _fill_surf_from_csv(path):
                if not os.path.exists(path):
                    return
                try:
                    _tmp = pd.read_csv(path, usecols=lambda c: c in ["race_id", "is_turf", "track_code"], dtype={"race_id": str})
                    for _r in _tmp.drop_duplicates("race_id").itertuples():
                        _rid_s = str(_r.race_id)
                        if _rid_s in _surf_map and _surf_map[_rid_s] in ("芝", "ダート"):
                            continue
                        if hasattr(_r, "is_turf") and pd.notna(_r.is_turf):
                            _surf_map[_rid_s] = "芝" if int(float(_r.is_turf)) == 1 else "ダート"
                        elif hasattr(_r, "track_code") and pd.notna(_r.track_code):
                            _tc = int(float(_r.track_code))
                            if 10 <= _tc <= 19:
                                _surf_map[_rid_s] = "芝"
                            elif 20 <= _tc <= 29:
                                _surf_map[_rid_s] = "ダート"
                except Exception:
                    pass
            _fill_surf_from_csv("weekend_features.csv")
            _fill_surf_from_csv("raw_data.csv")
            rev_all["surface_jp"] = rev_all["race_id"].astype(str).map(_surf_map).fillna("その他")

            ymds = sorted(rev_all["ymd"].unique())
            _rc1, _rc2 = st.columns([1, 1])
            with _rc1:
                period = st.radio("集計範囲", ["全期間", "直近2開催日"], horizontal=True, label_visibility="collapsed")
            with _rc2:
                surf_filter = st.radio("馬場区分", ["すべて", "芝", "ダート"], horizontal=True, label_visibility="collapsed", key="rev_surf_filter")

            rev_df = rev_all[rev_all["ymd"].isin(ymds[-2:])].copy() if (period == "直近2開催日" and len(ymds) >= 2) else rev_all.copy()
            if surf_filter in ("芝", "ダート"):
                rev_df = rev_df[rev_df["surface_jp"] == surf_filter].copy()

            total_races = rev_df["race_id"].nunique()
            st.caption(f"集計対象: **{total_races} レース**（馬場: **{surf_filter}** / 確定着順・払戻ベース）")

            elements = [
                ("🤖 総合値(AI1位)", "rk_total"),
                ("⚡ スピード指数", "rk_speed"),
                ("🏔️ コース適性", "rk_course"),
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
                summary_rows.append((roi, [label, f"{win_rate:.1f}%", f"{plc_rate:.1f}%", f"<b>{roi:.0f}%</b>"]))
            summary_rows.sort(key=lambda x: x[0], reverse=True)

            st.markdown("#### 1. 要素別予想(総合) ※単回収順")
            st.markdown(render_html_table(["要素名", "勝率", "3着内", "単回収"], [r[1] for r in summary_rows]), unsafe_allow_html=True)

            bm = calc_buymark_stats(rev_df)
            st.markdown("#### 🎯 買い目印（勝率10%↑ & EV1.20↑）成績")
            st.caption(f"対象: **{bm['t_races']}R / 計{bm['w_bets']}頭**（見送り除外・最大2頭＋AI1位軸ワイド）")
            _pw_bets = bm["w_bets"] + bm["wd_bets"]
            _pw_roi = ((bm["p_roi"] * bm["w_bets"] + bm["wd_roi"] * bm["wd_bets"]) / max(_pw_bets, 1))
            bm_rows = [
                ["複勝(買い目印)", f"{bm['w_bets']}点", f"{bm['p_hit_r']:.1f}%", f"<b>{bm['p_roi']:.0f}%</b>"],
                ["ワイド(AI1位軸)", f"{bm['wd_bets']}点", f"{bm['wd_hit_r']:.1f}%", f"<b>{bm['wd_roi']:.0f}%</b>"],
                ["2券種 合算計(単勝除外)", f"{_pw_bets}点", "-", f"<b>{_pw_roi:.0f}%</b>"],
            ]
            st.markdown(render_html_table(["券種", "点数", "的中率", "回収率"], bm_rows), unsafe_allow_html=True)

            st.markdown("#### 2. 要素別予想(クラス) ※単回収順")
            st.caption("※タップで重賞・WIN5・その他別の成績を表示（回収率降順）")

            elem_sorted_cls = []
            for label, col in elements:
                top1_all = rev_df[rev_df[col] == 1].drop_duplicates("race_id").sort_values("ymd", ascending=False)
                if len(top1_all) == 0:
                    continue
                overall_win = (top1_all["actual_rank"] == 1).mean() * 100
                overall_roi = (top1_all[top1_all["actual_rank"] == 1]["actual_odds"].sum() / len(top1_all)) * 100
                elem_sorted_cls.append((overall_roi, overall_win, label, top1_all))

            for overall_roi, overall_win, label, top1_all in sorted(elem_sorted_cls, key=lambda x: x[0], reverse=True):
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
                            cat_rows.append((c_roi, [f"{cat_name}({len(sub)}R)", f"{c_win:.1f}%", f"{c_plc:.1f}%", f"<b>{c_roi:.0f}%</b>"]))
                    cat_rows.sort(key=lambda x: x[0], reverse=True)
                    if cat_rows:
                        st.markdown(render_html_table(["区分", "単勝率", "複勝率", "回収率"], [r[1] for r in cat_rows]), unsafe_allow_html=True)

            st.markdown("#### 3. 全レース回顧（開催日別・要因＆危険人気）")
            ymd_options = sorted(rev_all["ymd_disp"].unique(), reverse=True)
            sel_rev_ymd = st.selectbox("📅 回顧する開催日を選択", ymd_options, index=0, key="rev_date_select")
            day_rev_df = rev_all[rev_all["ymd_disp"] == sel_rev_ymd].copy()

            d_races = day_rev_df["race_id"].nunique()
            d_top1 = day_rev_df[day_rev_df["rk_total"] == 1].drop_duplicates("race_id")
            d_t1_win = (d_top1["actual_rank"] == 1).sum()
            d_t1_plc = (d_top1["actual_rank"] <= 3).sum()
            d_t1_roi = (d_top1[d_top1["actual_rank"] == 1]["actual_odds"].sum() / max(len(d_top1), 1)) * 100
            d_bm = calc_buymark_stats(day_rev_df)
            d_danger = day_rev_df[day_rev_df["is_danger_pop"] == 1]
            d_danger_miss = (d_danger["actual_rank"] >= 4).sum()

            sum_html = (
                f'<div class="bet-box" style="margin-bottom:6px;">'
                f'<div class="bet-box-title">📅 {sel_rev_ymd} 開催サマリー（全{d_races}R）</div>'
                f'<div class="bet-line">・AI勝率1位: {d_t1_win}/{d_races}勝（単回収 {d_t1_roi:.0f}%）｜3着内 {d_t1_plc}/{d_races}頭（{d_t1_plc/max(d_races,1)*100:.0f}%）</div>'
                f'<div class="bet-line">・🎯買い目印: {d_bm["t_races"]}R/{d_bm["w_bets"]}頭 → 単{d_bm["w_roi"]:.0f}% / 複{d_bm["p_roi"]:.0f}% / ワイド{d_bm["wd_roi"]:.0f}%（計{d_bm["tot_roi"]:.0f}%）</div>'
                f'<div class="bet-line">・⚠️危険人気(1〜3人気): {len(d_danger)}頭中 {d_danger_miss}頭着外（着外率 {d_danger_miss/max(len(d_danger),1)*100:.0f}%）</div>'
                f'</div>'
            )
            st.markdown(sum_html, unsafe_allow_html=True)

            rev_place_opts = ["すべて"] + day_rev_df["place_name"].dropna().unique().tolist()
            sel_rev_place = st.radio("競馬場絞込", rev_place_opts, horizontal=True, label_visibility="collapsed", key="rev_place_radio")
            if sel_rev_place != "すべて":
                day_rev_df = day_rev_df[day_rev_df["place_name"] == sel_rev_place]

            for rid, grp in day_rev_df.sort_values(["place_name", "race_num", "race_id"]).groupby("race_id", sort=False):
                r0 = grp.iloc[0]
                short_rname = format_short_race_name(r0["race_name"])
                winner_rows = grp[grp["actual_rank"] == 1]
                ai_top = grp[grp["rk_total"] == 1].iloc[0]
                hit_mark = "✅" if ai_top["actual_rank"] == 1 else ("🔺" if ai_top["actual_rank"] <= 3 else "❌")

                tags = []
                if r0["class_label"] in ["G1", "G2", "G3"]:
                    tags.append(f"<span class='badge-g'>{r0['class_label']}</span>")
                elif pd.notna(r0.get("class_label")):
                    tags.append(f"<span class='badge-c'>{r0['class_label']}</span>")
                if r0["is_win5"] == 1:
                    tags.append("<span class='badge-g'>WIN5</span>")
                tag_html = " ".join(tags)

                t1_name = clean_text_jp(ai_top["horse_name"])
                if len(winner_rows) > 0:
                    w = winner_rows.iloc[0]
                    w_name = clean_text_jp(w["horse_name"])
                    w_str = f"{int(w['horse_num'])}番 {w_name} ({w['actual_odds']:.1f}倍)"
                else:
                    w_str = "-"

                t1_plus = clean_text_jp(ai_top.get("plus_factors") or "")
                t1_plus_html = f'<div class="factor-plus">💡 AI1位根拠: {t1_plus}</div>' if t1_plus and t1_plus != "nan" else ""

                bm_rows = grp[grp["is_buy_mark"] == 1]
                bm_html = ""
                if len(bm_rows) > 0:
                    bm_parts = [
                        f"{int(br['horse_num'])}番{clean_text_jp(br['horse_name'])}({br['actual_odds']:.1f}倍→<b>{int(br['actual_rank'])}着</b>)"
                        for _, br in bm_rows.iterrows()
                    ]
                    bm_html = f'<div class="tag-mvp">🎯 買い目印: {" / ".join(bm_parts)}</div>'

                dg_rows = grp[grp["is_danger_pop"] == 1].sort_values("odds_pop_rev")
                dg_html = ""
                if len(dg_rows) > 0:
                    dg_lines = []
                    for _, dr in dg_rows.iterrows():
                        res_lbl = "着外回避" if int(dr["actual_rank"]) >= 4 else f"好走({int(dr['actual_rank'])}着)"
                        m_fac = clean_text_jp(dr.get("minus_factors") or "特筆マイナスなし")
                        d_name = clean_text_jp(dr["horse_name"])
                        dg_lines.append(
                            f"⚠️{int(dr['odds_pop_rev'])}人気 {int(dr['horse_num'])}番{d_name}({dr['actual_odds']:.1f}倍)→<b>{int(dr['actual_rank'])}着</b>[{res_lbl}]｜{m_fac}"
                        )
                    dg_html = f'<div class="factor-danger">{"<br>".join(dg_lines)}</div>'

                card_html = (
                    f'<div class="race-card">'
                    f'<div class="race-title">{hit_mark} {tag_html} {clean_text_jp(r0["place_name"])}{r0["race_num"]}R {short_rname}</div>'
                    f'<div class="race-pick" style="margin-top:3px;">'
                    f'AI1位: <b>{int(ai_top["horse_num"])}番 {t1_name}</b> ({ai_top["init_win_rate"]:.1f}% / {ai_top["actual_odds"]:.1f}倍) → <b>{int(ai_top["actual_rank"])}着</b><br>'
                    f'1着馬: <b>{w_str}</b>'
                    f'</div>'
                    f'{t1_plus_html}{bm_html}{dg_html}'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

# ==============================================================================
# 【ページA-2】レース詳細ビュー
# ==============================================================================
elif st.session_state["selected_race_id"] is not None:
    rid = st.session_state["selected_race_id"]
    race_df = df_pred[df_pred["race_id"] == rid].copy().reset_index(drop=True)

    if len(race_df) == 0:
        st.session_state["selected_race_id"] = None
        st.rerun()

    r0 = race_df.iloc[0]
    race_ymd = r0["ymd_label"]
    short_rname = r0["short_race_name"]

    day_sub = df_pred[df_pred["ymd_label"] == race_ymd].copy()
    day_meta = day_sub[["race_id", "place_code", "place_name", "race_num", "post_time", "is_win5"]].drop_duplicates().copy()
    day_meta["post_time_num"] = pd.to_numeric(day_meta["post_time"], errors="coerce").fillna(0)
    day_meta = day_meta.sort_values(["post_time_num", "place_code", "race_num"]).reset_index(drop=True)

    custom_w5 = shared_store["custom_win5"].get(race_ymd)
    if custom_w5 is not None:
        w5_meta = day_meta[day_meta["race_id"].isin(set(custom_w5))].reset_index(drop=True)
    else:
        w5_meta = day_meta[day_meta["is_win5"] == 1].reset_index(drop=True)

    w5_ids_ordered = w5_meta["race_id"].tolist()
    is_in_win5 = rid in w5_ids_ordered
    w5_idx = w5_ids_ordered.index(rid) if is_in_win5 else -1

    from_win5_mode = bool(st.session_state.get("detail_from_win5")) and is_in_win5
    if from_win5_mode:
        nav_meta = w5_meta.reset_index(drop=True)
    else:
        nav_meta = day_meta.sort_values(["place_code", "race_num"]).reset_index(drop=True)

    nav_ids = nav_meta["race_id"].tolist()
    nav_idx = nav_ids.index(rid) if rid in nav_ids else -1

    nav_d1, nav_d2 = st.columns([2.2, 1.0])
    with nav_d1:
        back_label = "← WIN5一覧へ戻る" if from_win5_mode else "← ホーム（レース一覧）へ戻る"
        if st.button(back_label, use_container_width=True):
            if from_win5_mode:
                st.session_state["home_subtab"] = "🎯 WIN5 対象レース"
            st.session_state["selected_race_id"] = None
            st.rerun()
    with nav_d2:
        if st.button("🔄 最新同期", use_container_width=True):
            st.rerun()

    if nav_idx != -1 and len(nav_ids) > 1:
        w5_nav1, w5_nav3 = st.columns(2)
        with w5_nav1:
            if nav_idx > 0:
                prev_r = nav_meta.iloc[nav_idx - 1]
                prev_lbl = f"◀ #{nav_idx} {prev_r['place_name']}{prev_r['race_num']}R" if from_win5_mode else f"◀ {prev_r['place_name']}{prev_r['race_num']}R"
                if st.button(prev_lbl, key="race_top_prev", use_container_width=True):
                    st.session_state["selected_race_id"] = prev_r["race_id"]
                    st.rerun()
            else:
                st.button("◀ 最初のレース", key="race_top_prev_dis", disabled=True, use_container_width=True)
        with w5_nav3:
            if nav_idx < len(nav_ids) - 1:
                next_r = nav_meta.iloc[nav_idx + 1]
                next_lbl = f"#{nav_idx + 2} {next_r['place_name']}{next_r['race_num']}R ▶" if from_win5_mode else f"{next_r['place_name']}{next_r['race_num']}R ▶"
                if st.button(next_lbl, key="race_top_next", use_container_width=True):
                    st.session_state["selected_race_id"] = next_r["race_id"]
                    st.rerun()
            else:
                st.button("最後のレース ▶", key="race_top_next_dis", disabled=True, use_container_width=True)

    race_head_cnt = len(race_df)
    is_pre = int(r0["is_pre_draw"]) == 1
    is_ocr_draw = int(r0.get("is_ocr_draw", 0)) == 1
    md_str = race_ymd
    surf_str = "芝" if r0["is_turf"] == 1 else "ダ"
    surf_key = "turf" if r0["is_turf"] == 1 else "dirt"
    cond_names = {1: "良", 2: "稍重", 3: "重", 4: "不良"}
    cond_map = {"良": 1, "稍重": 2, "重": 3, "不良": 4}
    cur_cond_num = safe_cond_code(r0["ground_cond"])
    cur_cond = cond_names.get(cur_cond_num, "良")

    status_tag = " `⏳枠順未定`" if is_pre else (" `📸枠順反映済`" if is_ocr_draw else "")
    w5_title_prefix = f"🎯WIN5 #{w5_idx + 1}｜" if is_in_win5 else ""
    st.markdown(f"### {w5_title_prefix}{r0['place_name']}{r0['race_num']}R {short_rname}{status_tag}")

    d_c1, d_c2 = st.columns([2, 1])
    with d_c1:
        st.caption(f"{md_str} ｜ {r0['class_label']} ｜ {surf_str}{r0['distance']}m ｜ {race_head_cnt}頭")
    with d_c2:
        sel_detail_cond = st.selectbox(
            f"{surf_str}馬場",
            list(cond_map.keys()),
            index=max(0, min(3, cur_cond_num - 1)),
            key=f"detail_cond_{rid}_{sync_ver}",
            label_visibility="collapsed"
        )
        if cond_map[sel_detail_cond] != cur_cond_num:
            shared_store["place_conds"][(r0["place_name"], surf_key)] = cond_map[sel_detail_cond]
            save_shared_store()
            st.rerun()

    cur_bias = shared_store["place_bias"].get(r0["place_name"], "フラット（補正なし）")
    sel_detail_bias = st.selectbox(
        f"{r0['place_name']} トラックバイアス補正",
        BIAS_OPTIONS,
        index=BIAS_OPTIONS.index(cur_bias) if cur_bias in BIAS_OPTIONS else 0,
        key=f"detail_bias_{rid}_{sync_ver}"
    )
    if sel_detail_bias != cur_bias:
        shared_store["place_bias"][r0["place_name"]] = sel_detail_bias
        save_shared_store()
        st.rerun()

    api_key = get_api_key()

    with st.expander("📸 出馬表・オッズ画像から枠順＆オッズ自動入力", expanded=False):
        if not api_key:
            st.warning("SecretsにGEMINI_API_KEYを設定すると利用できます。")
        else:
            st.caption("※枠順確定後の出馬表スクショを入れると、枠番・馬番・オッズを同時反映してAI予想を再計算します。")
            uploaded_imgs = st.file_uploader(
                "netkeibaの出馬表・オッズ画面スクショを選択（複数枚可）",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key=f"up_{rid}_v{sync_ver}"
            )
            if uploaded_imgs and st.button("画像を読み取って枠順・オッズ反映", use_container_width=True):
                with st.spinner("Geminiが画像から枠番・馬番・単勝オッズを一括読み取り中..."):
                    try:
                        full_race_df = df_pred[df_pred["race_id"] == rid]
                        cnt_d, cnt_o, _ = parse_draw_and_odds_from_images(uploaded_imgs, full_race_df, api_key)
                        if cnt_d > 0 or cnt_o > 0:
                            st.toast(f"枠順 {cnt_d}頭・オッズ {cnt_o}頭分を反映しました！", icon="✅")
                            st.rerun()
                        else:
                            st.warning("画像内の馬名とこのレースの出走馬が一致しませんでした。")
                    except Exception as e:
                        st.error(f"API読み取りエラー（少し待ってから再実行してください）: {e}")

    min_win_pct = 10.0
    min_ev = 1.20
    win_bet_str, umaren_bet_str, c1_str, c2_str, c3_str, buy_horse_ids, strat = generate_recommended_bets(
        race_df, min_win_pct, min_ev
    )

    if is_pre:
        st.caption("⏳ 枠順確定後に「💡 AI推奨買い目」が表示されます。")
    else:
        with st.expander(f"💡 AI推奨買い目（{strat['best_bet_name']} ｜ 単/複: {win_bet_str}）", expanded=False):
            bias_badge_html = f' <span class="badge-bias">{cur_bias.split("（")[0]}</span>' if cur_bias != "フラット（補正なし）" else ""
            stat_html = f'<div style="font-size:0.72rem;color:#374151;margin-top:2px;">実績: {strat["best_stat_note"]}</div>' if strat["best_stat_note"] else ""
            bet_box_html = (
                f'<div class="bet-box" style="margin-bottom:2px;">'
                f'<div class="bet-box-title">💡 AI推奨買い目（{strat["cond_key"]}）{bias_badge_html}</div>'
                f'<div class="bet-group" style="background:#dbeafe;padding:5px 7px;border-radius:6px;margin-bottom:6px;">'
                f'<span class="bet-tag" style="background:#dc2626 !important;">📊 データ最適買い目</span>'
                f'<div class="bet-line" style="font-size:0.86rem;margin-top:2px;"><b>{strat["best_bet_name"]}</b></div>'
                f'<div class="bet-line">{strat["best_bet_detail"]}</div>'
                f'{stat_html}'
                f'<div style="font-size:0.73rem;color:#1e3a8a;margin-top:3px;font-weight:bold;">{strat["bm_note"]}</div>'
                f'</div>'
                f'<div class="bet-group"><span class="bet-tag">単/複(最大2頭)</span><div class="bet-line">{win_bet_str}</div></div>'
                f'<div class="bet-group"><span class="bet-tag">推奨ワイド</span><div class="bet-line">{umaren_bet_str}</div></div>'
                f'<div class="bet-group"><span class="bet-tag">3連複フォーメーション</span>'
                f'<div class="bet-line">1列目:{c1_str}</div><div class="bet-line">2列目:{c2_str}</div><div class="bet-line">3列目:{c3_str}</div></div>'
                f'</div>'
            )
            st.markdown(bet_box_html, unsafe_allow_html=True)

    sort_options = ["AI勝率順", "連系用(20:80)", "複勝軸順", "期待値順"]
    sort_mode = st.radio(
        "並び順",
        sort_options,
        index=0,
        horizontal=True,
        label_visibility="collapsed"
    )
    if sort_mode == "AI勝率順":
        race_df = race_df.sort_values("AI勝率", ascending=False).reset_index(drop=True)
    elif sort_mode == "連系用(20:80)":
        race_df = race_df.copy()
        race_df["_combo_2080"] = 0.2 * race_df["AI勝率"].fillna(0) + 0.8 * race_df["AI複勝率"].fillna(0)
        race_df = race_df.sort_values(["_combo_2080", "AI複勝率", "AI勝率"], ascending=[False, False, False]).reset_index(drop=True)
    elif sort_mode == "複勝軸順":
        race_df = race_df.sort_values("AI複勝率", ascending=False).reset_index(drop=True)
    else:
        race_df = race_df.sort_values("期待値", ascending=False).reset_index(drop=True)

    def get_badge(row):
        w, p = row["AI勝率"], row["AI複勝率"]
        if w >= 25.0 and p >= 65.0: return "🥇"
        if p >= 55.0: return "🛡️"
        if w >= 15.0 and p < 40.0: return "⚡"
        if p >= 30.0: return "💎"
        return ""

    st.caption("凡例: 👑SSS(三冠1位) 🎯買い(勝率10%↑ & EV1.20↑) ⚠️危険人気(1〜3人気・AI10位↓ or 勝率5%未満)")

    for idx, row in race_df.iterrows():
        h_id = str(row["horse_id"])
        odds_key = f"{rid}_{h_id}"
        cur_odds = float(row["オッズ"])
        ev_val = (row["AI勝率"] / 100.0) * cur_odds
        is_buy = h_id in buy_horse_ids
        is_danger_h = str(row.get("危険人気", "")) == "⚠️危険人気"
        ev_mark = "🔥" if ev_val >= min_ev else ""
        buy_tag = '<span class="badge-buy">🎯買い</span>' if is_buy else ""
        danger_tag = '<span class="badge-danger">⚠️危険人気</span>' if is_danger_h else ""
        is_gold_h = int(row.get("is_golden_horse", 0)) == 1 or str(row.get("黄金ゾーン", "")) == "👑SSS"
        gold_tag = '<span style="background:#f59e0b;color:#111;font-weight:bold;padding:1px 6px;border-radius:4px;font-size:0.78em;margin-left:4px;">👑SSS</span>' if is_gold_h else ""
        box_cls = "horse-row-box horse-row-buy" if is_buy else "horse-row-box"
        badge_str = get_badge(row)
        icon_html = f'<span class="horse-row-icon">{badge_str}</span>' if badge_str else ""
        w_badge = render_waku_badge(row["bracket_num"], row["horse_num"], is_pre=is_pre, head_count=race_head_cnt)
        h_clean_name = clean_text_jp(row["horse_name"])

        factor_line = ""
        if is_danger_h:
            m_fac = clean_text_jp(row.get("minus_factors") or "")
            if m_fac and m_fac != "nan":
                factor_line = f'<span class="horse-row-fac" style="display:inline-block; margin-left:10px; font-size:0.80em; color:#991b1b;">－{m_fac}</span>'
        elif int(row.get("AI順位", 99)) == 1 or is_buy:
            p_fac = clean_text_jp(row.get("plus_factors") or "")
            if p_fac and p_fac != "nan":
                factor_line = f'<span class="horse-row-fac" style="display:inline-block; margin-left:10px; font-size:0.80em; color:#065f46;">＋{p_fac}</span>'

        with st.container():
            col_info, col_odds = st.columns([2.6, 1.0], gap="medium", vertical_alignment="center")
            with col_info:
                row_html = (
                    f'<div class="{box_cls}">'
                    f'<div class="horse-row-name">{w_badge}<span class="horse-name-text">{h_clean_name}</span>{icon_html}{gold_tag}{buy_tag}{danger_tag}</div>'
                    f'<div class="horse-row-stats">勝<b>{row["AI勝率"]:.1f}%</b>｜複<b>{row["AI複勝率"]:.0f}%</b>｜EV<b>{ev_val:.2f}{ev_mark}</b>{factor_line}</div>'
                    f'</div>'
                )
                st.markdown(row_html, unsafe_allow_html=True)
            with col_odds:
                new_odds = st.number_input(
                    "単勝オッズ",
                    min_value=1.0,
                    max_value=999.9,
                    value=cur_odds,
                    step=0.1,
                    format="%.1f",
                    key=f"num_odds_{rid}_{h_id}_{sort_mode}_v{sync_ver}_{cur_odds}",
                    label_visibility="collapsed"
                )
                if abs(new_odds - cur_odds) > 0.01:
                    shared_store["odds_dict"][odds_key] = float(new_odds)
                    save_shared_store()
                    st.rerun()

    with st.expander("🤖 Gemini AI に買い目・展開を質問する", expanded=False):
        if not api_key:
            st.warning("SecretsにGEMINI_API_KEYを設定すると利用できます。")
        else:
            q = st.text_input("質問を入力", placeholder="例：3連複の軸1頭と相手4頭を絞って")
            if st.button("AI分析を実行", use_container_width=True) and q:
                with st.spinner("分析中..."):
                    try:
                        client = genai.Client(api_key=api_key)
                        full_race_df = df_pred[df_pred["race_id"] == rid].copy()
                        full_race_df["印"] = full_race_df.apply(get_badge, axis=1)
                        for _opt_c in ["黄金ゾーン", "plus_factors"]:
                            if _opt_c not in full_race_df.columns:
                                full_race_df[_opt_c] = ""
                        tbl = full_race_df[["horse_num", "horse_name", "印", "黄金ゾーン", "AI勝率", "AI複勝率", "オッズ", "期待値", "plus_factors"]].to_string(index=False)
                        status_note = "※枠順確定前の仮予想データ" if is_pre else "※枠順確定済みデータ"
                        prompt = f"競馬データアナリストとして、以下のAI予測（{r0['place_name']}{r0['race_num']}R {short_rname} / {surf_str}{r0['distance']}m 馬場:{cur_cond} バイアス:{cur_bias} / {status_note}）に基づき簡潔に回答してください。\n\n{tbl}\n\n質問: {q}"
                        res = generate_gemini_with_fallback(client, [prompt])
                        st.markdown(res.text)
                    except Exception as e:
                        st.error(f"AI分析エラー: {e}")

    if nav_idx != -1 and len(nav_ids) > 1:
        b_nav1, b_nav2 = st.columns(2)
        with b_nav1:
            if nav_idx > 0:
                prev_r = nav_meta.iloc[nav_idx - 1]
                b_prev_lbl = f"◀ 前のWIN5 (#{nav_idx} {prev_r['place_name']}{prev_r['race_num']}R)" if from_win5_mode else f"◀ 前のレース ({prev_r['place_name']}{prev_r['race_num']}R)"
                if st.button(b_prev_lbl, key="race_btm_prev", use_container_width=True):
                    st.session_state["selected_race_id"] = prev_r["race_id"]
                    st.rerun()
        with b_nav2:
            if nav_idx < len(nav_ids) - 1:
                next_r = nav_meta.iloc[nav_idx + 1]
                b_next_lbl = f"次のWIN5 (#{nav_idx + 2} {next_r['place_name']}{next_r['race_num']}R) ▶" if from_win5_mode else f"次のレース ({next_r['place_name']}{next_r['race_num']}R) ▶"
                if st.button(b_next_lbl, key="race_btm_next", use_container_width=True):
                    st.session_state["selected_race_id"] = next_r["race_id"]
                    st.rerun()

    bottom_back_label = "← WIN5一覧へ戻る" if from_win5_mode else "← 一覧へ戻る"
    if st.button(bottom_back_label, key="bottom_back", use_container_width=True):
        if from_win5_mode:
            st.session_state["home_subtab"] = "🎯 WIN5 対象レース"
        st.session_state["selected_race_id"] = None
        st.rerun()

# ==============================================================================
# 【ページA-1】ホーム画面
# ==============================================================================
else:
    if len(ymd_list) > 1:
        sel_ymd_idx = ymd_list.index(st.session_state["active_ymd"]) if st.session_state["active_ymd"] in ymd_list else len(ymd_list) - 1
        selected_ymd = st.radio("📅 開催日", ymd_list, index=sel_ymd_idx, horizontal=True, label_visibility="collapsed")
        if selected_ymd != st.session_state["active_ymd"]:
            st.session_state["active_ymd"] = selected_ymd
            st.rerun()
    else:
        selected_ymd = ymd_list[0]
        st.session_state["active_ymd"] = selected_ymd

    day_df = df_pred[df_pred["ymd_label"] == selected_ymd].copy()

    places = day_df["place_name"].unique().tolist()
    if "active_place" not in st.session_state or st.session_state["active_place"] not in places:
        st.session_state["active_place"] = places[0]

    target_cond_place = st.session_state["active_place"]
    c1, c2 = st.columns(2)
    cond_map = {"良": 1, "稍": 2, "重": 3, "不": 4}
    with c1:
        cur_t = safe_cond_code(shared_store["place_conds"].get((target_cond_place, "turf"), 1))
        sel_t = st.selectbox(f"{target_cond_place} 芝馬場", list(cond_map.keys()), index=max(0, min(3, cur_t - 1)), key=f"t_{target_cond_place}_{sync_ver}")
        if cond_map[sel_t] != cur_t:
            shared_store["place_conds"][(target_cond_place, "turf")] = cond_map[sel_t]
            save_shared_store()
            st.rerun()
    with c2:
        cur_d = safe_cond_code(shared_store["place_conds"].get((target_cond_place, "dirt"), 1))
        sel_d = st.selectbox(f"{target_cond_place} ダート馬場", list(cond_map.keys()), index=max(0, min(3, cur_d - 1)), key=f"d_{target_cond_place}_{sync_ver}")
        if cond_map[sel_d] != cur_d:
            shared_store["place_conds"][(target_cond_place, "dirt")] = cond_map[sel_d]
            save_shared_store()
            st.rerun()

    cur_bias_home = shared_store["place_bias"].get(target_cond_place, "フラット（補正なし）")
    b_col1, b_col2 = st.columns([2.2, 1.0])
    with b_col1:
        sel_bias_home = st.selectbox(
            f"🧭 {target_cond_place} トラックバイアス",
            BIAS_OPTIONS,
            index=BIAS_OPTIONS.index(cur_bias_home) if cur_bias_home in BIAS_OPTIONS else 0,
            key=f"bias_{target_cond_place}_{sync_ver}",
            label_visibility="collapsed"
        )
        if sel_bias_home != cur_bias_home:
            shared_store["place_bias"][target_cond_place] = sel_bias_home
            save_shared_store()
            st.rerun()
    with b_col2:
        if st.button("📡 速報バイアス判定", key=f"auto_bias_{target_cond_place}_{selected_ymd}", use_container_width=True):
            rec_b, msg_b = detect_live_track_bias(target_cond_place, selected_ymd)
            if rec_b:
                shared_store["place_bias"][target_cond_place] = rec_b
                save_shared_store()
                st.toast(f"{target_cond_place}: {rec_b} を反映（{msg_b}）", icon="🧭")
                st.rerun()
            else:
                st.toast(msg_b, icon="⚠️")

    now_ts = time.time()
    last_fetch_ts = float(shared_store.get("last_nk_fetch_ts", 0.0))
    cooldown_rem = int(30 - (now_ts - last_fetch_ts))
    can_fetch_nk = cooldown_rem <= 0
    _wk_ymds = get_target_weekend_ymds_jst()
    _wk_disp = f"{_wk_ymds[0][4:6]}/{_wk_ymds[0][6:]}・{_wk_ymds[1][4:6]}/{_wk_ymds[1][6:]}"
    fetch_btn_label = f"🌐 週末最新枠順・オッズ一括取得 ({_wk_disp} 全レース)"
    if st.button(fetch_btn_label, disabled=not can_fetch_nk, use_container_width=True):
        with st.spinner(f"{_wk_disp} の土日全レース最新枠順・単勝オッズを取得中..."):
            r_cnt, h_cnt = fetch_day_live_odds_safe(day_df, shared_store, full_df=df_raw)
            shared_store["last_nk_fetch_ts"] = time.time()
            save_shared_store()
        if r_cnt > 0 or h_cnt > 0:
            st.toast(f"{_wk_disp} の {r_cnt}レース分の枠順・最新オッズを更新しました！", icon="✅")
            st.rerun()
        else:
            st.warning("⚠️ データを取得できませんでした（発売前または通信制限）。")
        st.rerun()
    entered_odds_cnt = len(shared_store["odds_dict"])
    entered_draw_cnt = len(shared_store["draw_dict"])
    total_entered = entered_odds_cnt + entered_draw_cnt
    r_c1, r_c2 = st.columns([2.2, 1.0])
    with r_c1:
        pass  # [削除済み] 他端末と同期ボタン
    with r_c2:
        pass  # [削除済み] データ消去ボタン
    api_key = get_api_key()
    total_day_races = day_df["race_id"].nunique()

    with st.expander(f"📸 全レース 枠順＆オッズ画像一括入力（2勝クラス〜重賞・WIN5 全{total_day_races}R対応）", expanded=False):
        st.caption("※2勝クラス・3勝クラス・重賞・WIN5のどのレースの出馬表・オッズスクショでも、複数枚まとめて選択すると該当レースへ自動振り分けして反映します。")
        if not api_key:
            st.warning("SecretsにGEMINI_API_KEYを設定すると利用できます。")
        else:
            batch_imgs = st.file_uploader(
                "出馬表・オッズスクショを複数枚まとめて選択（どのレースでもOK）",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key=f"batch_odds_{selected_ymd}_v{sync_ver}"
            )
            if batch_imgs and st.button(f"選択した {len(batch_imgs)} 枚の画像を一括読み取り・反映", use_container_width=True):
                with st.spinner(f"Geminiが {len(batch_imgs)} 枚の画像から全レースの枠順・オッズを一括解析中..."):
                    try:
                        cnt_d, cnt_o, cnt_r = parse_draw_and_odds_from_images(batch_imgs, day_df, api_key)
                        if cnt_d > 0 or cnt_o > 0:
                            st.toast(f"全 {cnt_r} レース（枠順 {cnt_d}頭 / オッズ {cnt_o}頭分）を反映しました！", icon="✅")
                            st.rerun()
                        else:
                            st.warning("枠順・オッズを読み取れませんでした。")
                    except Exception as e:
                        st.error(f"一括読み取りエラー: {e}")

    subtab_options = ["📋 2勝クラス以上（開催場別）", "🎯 WIN5 対象レース"]
    cur_subtab_idx = subtab_options.index(st.session_state["home_subtab"]) if st.session_state["home_subtab"] in subtab_options else 0
    selected_subtab = st.radio(
        "表示切替",
        subtab_options,
        index=cur_subtab_idx,
        horizontal=True,
        label_visibility="collapsed"
    )
    if selected_subtab != st.session_state["home_subtab"]:
        st.session_state["home_subtab"] = selected_subtab
        st.rerun()

    rev_cond = {1: "良", 2: "稍", 3: "重", 4: "不"}

    if selected_subtab == "📋 2勝クラス以上（開催場別）":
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
        active_b = shared_store["place_bias"].get(selected_place, "フラット（補正なし）")
        bias_tag_card = f' <span class="badge-bias">{active_b.split("（")[0]}</span>' if active_b != "フラット（補正なし）" else ""

        for rid, grp in place_races.groupby("race_id", sort=False):
            r0 = grp.iloc[0]
            grp_cnt = len(grp)
            is_pre = int(r0["is_pre_draw"]) == 1
            is_ocr_draw = int(r0.get("is_ocr_draw", 0)) == 1
            has_odds = int(grp["has_custom_odds"].sum()) > 0
            surf = "芝" if r0["is_turf"] == 1 else "ダ"
            top_win = grp.sort_values("AI勝率", ascending=False).iloc[0]
            top_plc = grp.sort_values("AI複勝率", ascending=False).iloc[0]
            badge_cls = "badge-g" if "G" in r0["class_label"] else "badge-c"
            pre_badge = '<span class="badge-pre">⏳枠順未定</span> ' if is_pre else ('<span class="badge-ocr-draw">📸枠順済</span> ' if is_ocr_draw else "")
            odds_badge = '<span class="badge-odds-ok">💰オッズ済</span> ' if has_odds else ""
            w_badge = render_waku_badge(top_win["bracket_num"], top_win["horse_num"], is_pre=is_pre, head_count=grp_cnt)
            p_badge = render_waku_badge(top_plc["bracket_num"], top_plc["horse_num"], is_pre=is_pre, head_count=grp_cnt)

            top1_p_fac = clean_text_jp(top_win.get("plus_factors") or "")
            p_fac_html = f'<div class="factor-plus">💡 {top1_p_fac}</div>' if top1_p_fac and top1_p_fac != "nan" else ""
            buy_cnt_r = int((grp["黄金ゾーン"] == "🎯買い").sum())
            buy_r_badge = f' <span class="badge-buy">🎯買い{buy_cnt_r}頭</span>' if buy_cnt_r > 0 else ""

            danger_grp = grp[grp["危険人気"] == "⚠️危険人気"].sort_values("オッズ人気")
            danger_html = ""
            if len(danger_grp) > 0:
                d_items = []
                for _, dg in danger_grp.iterrows():
                    dm_fac = clean_text_jp(dg.get("minus_factors") or "特筆マイナスなし")
                    d_items.append(f"⚠️危険人気 {int(dg['オッズ人気'])}人気 {int(dg['horse_num'])}番{clean_text_jp(dg['horse_name'])}({dg['オッズ']:.1f}倍)｜{dm_fac}")
                danger_html = f'<div class="factor-danger">{"<br>".join(d_items)}</div>'

            _top_win_sss = '<span style="background:#f59e0b;color:#111;font-weight:bold;padding:1px 6px;border-radius:4px;font-size:0.78em;margin-left:5px;">👑SSS</span>' if int(top_win.get("is_golden_horse", 0)) == 1 else ""
            home_card_html = (
                f'<div class="race-card">'
                f'<div class="race-title"><span class="{badge_cls}">{r0["class_label"]}</span> {pre_badge}{odds_badge}{selected_place}{r0["race_num"]}R {r0["short_race_name"]}{bias_tag_card}{buy_r_badge}</div>'
                f'<div class="race-sub">{surf}{r0["distance"]}m（{grp_cnt}頭）</div>'
                f'<div class="race-pick">'
                f'<div class="pick-line"><span class="pick-label">🏆 勝率1位:</span>{w_badge}<span class="pick-horse">{clean_text_jp(top_win["horse_name"])}</span><span class="pick-pct">({top_win["AI勝率"]:.1f}%)</span>{_top_win_sss}</div>'
                f'<div class="pick-line"><span class="pick-label">🛡️ 複勝軸:</span>{p_badge}<span class="pick-horse">{clean_text_jp(top_plc["horse_name"])}</span><span class="pick-pct">({top_plc["AI複勝率"]:.0f}%)</span></div>'
                f'</div>'
                f'{p_fac_html}{danger_html}'
                f'</div>'
            )
            st.markdown(home_card_html, unsafe_allow_html=True)

            if st.button(f"👉 {selected_place}{r0['race_num']}R 詳細・買い目/オッズ", key=f"btn_{rid}", use_container_width=True):
                st.session_state["detail_from_win5"] = False
                st.session_state["selected_race_id"] = rid
                st.rerun()

    else:
        day_races_meta = day_df[["race_id", "place_code", "place_name", "race_num", "short_race_name", "class_label", "post_time", "is_win5"]].drop_duplicates().copy()
        day_races_meta["post_time_num"] = pd.to_numeric(day_races_meta["post_time"], errors="coerce").fillna(0)
        day_races_meta = day_races_meta.sort_values(["post_time_num", "place_code", "race_num"])

        custom_ids = shared_store["custom_win5"].get(selected_ymd)
        if custom_ids is not None:
            active_w5_ids = set(custom_ids)
        else:
            active_w5_ids = set(day_races_meta[day_races_meta["is_win5"] == 1]["race_id"])

        with st.expander("⚙️ WIN5対象レースを手動で変更する（ズレた場合の微調整）", expanded=(len(active_w5_ids) != 5)):
            st.caption("※WIN5対象の5レースにチェックを入れて「反映」を押してください（全端末に同期されます）。")
            race_opt_map = {
                r["race_id"]: f"{r['place_name']}{r['race_num']}R {r['short_race_name']} ({r['class_label']})"
                for _, r in day_races_meta.iterrows()
            }
            default_sel = [rid for rid in day_races_meta["race_id"] if rid in active_w5_ids]
            picked_rids = st.multiselect(
                "WIN5対象5レースを選択",
                options=list(race_opt_map.keys()),
                default=default_sel,
                format_func=lambda x: race_opt_map.get(x, x),
                key=f"ms_win5_{selected_ymd}_v{sync_ver}"
            )
            w5_btn1, w5_btn2 = st.columns(2)
            with w5_btn1:
                if st.button("✅ 選択したレースをWIN5に反映", use_container_width=True):
                    shared_store["custom_win5"][selected_ymd] = list(picked_rids)
                    shared_store["sync_version"] = int(shared_store.get("sync_version", 0)) + 1
                    save_shared_store()
                    st.rerun()
            with w5_btn2:
                if custom_ids is not None and st.button("初期設定に戻す", use_container_width=True):
                    del shared_store["custom_win5"][selected_ymd]
                    save_shared_store()
                    st.rerun()

        win5_df = day_df[day_df["race_id"].isin(active_w5_ids)].copy()
        win5_df["post_time_num"] = pd.to_numeric(win5_df["post_time"], errors="coerce").fillna(0)
        win5_df = win5_df.sort_values(["post_time_num", "place_code", "race_num"])

        if len(win5_df) == 0:
            st.info("この開催日はWIN5対象レースがありません（土曜開催など）。手動で指定する場合は上の「⚙️ WIN5対象レースを手動で変更する」から選択できます。")
        else:
            w5_top1_rates = []
            w5_gold_cnt = 0
            w5_danger_cnt = 0
            for _, w_grp in win5_df.groupby("race_id", sort=False):
                w5_top1_rates.append(float(w_grp["AI勝率"].max()))
                w5_gold_cnt += int((w_grp["黄金ゾーン"] == "🎯買い").sum())
                w5_danger_cnt += int((w_grp["危険人気"] == "⚠️危険人気").sum())
            avg_t1 = float(np.mean(w5_top1_rates)) if w5_top1_rates else 0.0
            strong_axis_cnt = sum(1 for x in w5_top1_rates if x >= 22.0)

            if strong_axis_cnt >= 2 and (w5_gold_cnt >= 2 or w5_danger_cnt >= 2):
                st.markdown(f'<div class="go-banner-fire">🔥 WIN5 GOサイン！｜AI1位軸 {strong_axis_cnt}R ＋ 黄金EV {w5_gold_cnt}頭・危険人気 {w5_danger_cnt}頭（勝負度: 高）</div>', unsafe_allow_html=True)
            elif avg_t1 >= 16.0 or w5_gold_cnt >= 2:
                st.markdown(f'<div class="go-banner-std">⚖️ WIN5 標準開催｜AI1位平均勝率 {avg_t1:.1f}%・黄金EV {w5_gold_cnt}頭（絞り込み推奨）</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="go-banner-warn">⚠️ WIN5 見送り検討（混戦）｜AI1位平均勝率 {avg_t1:.1f}%と混戦傾向・点数膨張注意</div>', unsafe_allow_html=True)

            w5_mode = st.radio(
                "WIN5点数配分",
                ["🔥 黄金EV高配当狙い", "⚖️ バランス強弱 (目安24点)", "🎯 超厳選 (目安12点)"],
                horizontal=True,
                label_visibility="collapsed"
            )

            any_w5_pre = (win5_df["is_pre_draw"] == 1).any()
            w5_entries = []
            for idx_w, (rid, grp) in enumerate(win5_df.groupby("race_id", sort=False), 1):
                r0 = grp.iloc[0]
                r_pre = int(r0["is_pre_draw"]) == 1
                sorted_g = grp.sort_values("AI勝率", ascending=False).reset_index(drop=True)
                top1_p = float(sorted_g.iloc[0]["AI勝率"])
                if "黄金EV" in w5_mode:
                    if top1_p >= 26.0:
                        picks = sorted_g.head(1)
                    else:
                        gold_rows = grp[grp["黄金ゾーン"] == "🎯買い"].sort_values("期待値", ascending=False)
                        picks = pd.concat([sorted_g.head(2), gold_rows]).drop_duplicates("horse_id").head(3)
                elif "バランス" in w5_mode:
                    pick_n = min(1 if top1_p >= 24.0 else (2 if top1_p >= 15.0 else 3), len(sorted_g))
                    picks = sorted_g.head(pick_n)
                else:
                    pick_n = min(1 if top1_p >= 20.0 else 2, len(sorted_g))
                    picks = sorted_g.head(pick_n)
                w5_entries.append({"idx": idx_w, "r0": r0, "r_pre": r_pre, "top1_p": top1_p, "picks": picks})

            # モード別点数上限キャップ（超厳選=12点以内、バランス強弱=24点以内、黄金EV=24点以内）
            max_w5_tickets = 12 if "超厳選" in w5_mode else 24
            while len(w5_entries) == 5:
                cur_t = 1
                for ent in w5_entries:
                    cur_t *= max(1, len(ent["picks"]))
                if cur_t <= max_w5_tickets:
                    break
                cands_idx = [i for i, ent in enumerate(w5_entries) if len(ent["picks"]) > 1]
                if not cands_idx:
                    break
                # 1位勝率が高い（＝1頭軸にしやすい）レースから順に末尾1頭を削る
                best_drop = max(cands_idx, key=lambda i: (len(w5_entries[i]["picks"]), w5_entries[i]["top1_p"]))
                w5_entries[best_drop]["picks"] = w5_entries[best_drop]["picks"].iloc[:-1]

            total_tickets = 1
            form_rows_html = []
            for ent in w5_entries:
                idx_w, r0, r_pre, picks = ent["idx"], ent["r0"], ent["r_pre"], ent["picks"]
                pick_n = len(picks)
                total_tickets *= pick_n
                if r_pre:
                    nums_str = " / ".join([clean_text_jp(x["horse_name"]) for _, x in picks.iterrows()])
                else:
                    nums_str = " / ".join([f"{int(x['horse_num']):02d}" for _, x in picks.iterrows()])
                form_rows_html.append(
                    f'<div class="win5-row"><span><b>#{idx_w} {r0["place_name"]}{r0["race_num"]}R</b> ({pick_n}点)</span><span class="win5-nums">{nums_str}</span></div>'
                )

            if any_w5_pre:
                st.info(f"⏳ 枠順未定レースが含まれています（現在の仮配分: 計{total_tickets}点）。全レースの枠順確定後にWIN5推奨フォーメーションが表示されます。")
            else:
                st.markdown(
                    f'<div class="bet-box"><div class="bet-box-title">🎯 WIN5 推奨フォーメーション（計 {total_tickets}点 / {total_tickets * 100:,}円）</div>{"".join(form_rows_html)}</div>',
                    unsafe_allow_html=True
                )

            with st.expander("🤖 Gemini AI にWIN5の買い目・点数追加を相談する", expanded=False):
                if not api_key:
                    st.warning("SecretsにGEMINI_API_KEYを設定すると利用できます。")
                else:
                    w5_q = st.text_input(
                        "WIN5の質問を入力",
                        value="点数を少し増やすなら、どのレースのどの馬を足すべきですか？",
                        key=f"w5_q_{selected_ymd}"
                    )
                    if st.button("WIN5をAI分析する", key=f"w5_ai_btn_{selected_ymd}", use_container_width=True) and w5_q:
                        with st.spinner("WIN5全5レースをまとめて分析中..."):
                            try:
                                client = genai.Client(api_key=api_key)
                                summary_blocks = []
                                for ent in w5_entries:
                                    idx_w, r0 = ent["idx"], ent["r0"]
                                    rid_w = r0["race_id"]
                                    g_w = win5_df[win5_df["race_id"] == rid_w].sort_values("AI勝率", ascending=False).head(5)
                                    picked_ids = set(ent["picks"]["horse_id"].astype(str))
                                    lines_w = []
                                    for _, hw in g_w.iterrows():
                                        mark = "【現採用】" if str(hw["horse_id"]) in picked_ids else "【追加候補】"
                                        gold_s = "🎯買い " if str(hw.get("黄金ゾーン", "")) == "🎯買い" else ""
                                        dg_s = "⚠️危険人気 " if str(hw.get("危険人気", "")) == "⚠️危険人気" else ""
                                        lines_w.append(
                                            f"  {mark} {int(hw['horse_num']):02d}番 {clean_text_jp(hw['horse_name'])} "
                                            f"(勝率{hw['AI勝率']:.1f}% / 複勝{hw['AI複勝率']:.0f}% / オッズ{hw['オッズ']:.1f}倍 / EV{hw['期待値']:.2f}) {gold_s}{dg_s}"
                                        )
                                    summary_blocks.append(
                                        f"#{idx_w} {r0['place_name']}{r0['race_num']}R {r0['short_race_name']} (現在{len(picked_ids)}点)\n" + "\n".join(lines_w)
                                    )
                                w5_prompt = (
                                    f"あなたは競馬データアナリストです。以下のWIN5対象5レース（現在の推奨合計: {total_tickets}点）のデータを見て、質問に簡潔・具体的に答えてください。\n"
                                    f"※点数を増やす提案をする場合は「どのレースの何番（馬名）を足すと、合計何点になるか」と期待値(EV)・危険人気の観点からの理由を必ず明記してください。\n\n"
                                    + "\n\n".join(summary_blocks)
                                    + f"\n\n質問: {w5_q}"
                                )
                                res_w5 = generate_gemini_with_fallback(client, [w5_prompt])
                                st.markdown(res_w5.text)
                            except Exception as e:
                                st.error(f"WIN5 AI分析エラー: {e}")

            st.caption("※発走時刻順（各レースの勝率上位候補）")
            for idx_w, (rid, grp) in enumerate(win5_df.groupby("race_id", sort=False), 1):
                r0 = grp.iloc[0]
                grp_cnt = len(grp)
                is_pre = int(r0["is_pre_draw"]) == 1
                is_ocr_draw = int(r0.get("is_ocr_draw", 0)) == 1
                has_odds = int(grp["has_custom_odds"].sum()) > 0
                surf = "芝" if r0["is_turf"] == 1 else "ダ"
                top2 = grp.sort_values("AI勝率", ascending=False).head(2)
                h1 = top2.iloc[0]
                pre_badge = '<span class="badge-pre">⏳枠順未定</span> ' if is_pre else ('<span class="badge-ocr-draw">📸枠順済</span> ' if is_ocr_draw else "")
                odds_badge = '<span class="badge-odds-ok">💰オッズ済</span> ' if has_odds else ""
                w5_b = shared_store["place_bias"].get(r0["place_name"], "フラット（補正なし）")
                w5_b_tag = f' <span class="badge-bias">{w5_b.split("（")[0]}</span>' if w5_b != "フラット（補正なし）" else ""
                h1_badge = render_waku_badge(h1["bracket_num"], h1["horse_num"], is_pre=is_pre, head_count=grp_cnt)
                if len(top2) > 1:
                    h2 = top2.iloc[1]
                    h2_badge = render_waku_badge(h2["bracket_num"], h2["horse_num"], is_pre=is_pre, head_count=grp_cnt)
                    h2_str = f'<div class="pick-line"><span class="pick-label">🥈 勝率2位:</span>{h2_badge}<span class="pick-horse">{clean_text_jp(h2["horse_name"])}</span><span class="pick-pct">({h2["AI勝率"]:.1f}%)</span></div>'
                else:
                    h2_str = ""

                w5_card_html = (
                    f'<div class="race-card">'
                    f'<div class="race-title"><span class="badge-g">WIN5 #{idx_w}</span> {pre_badge}{odds_badge}{r0["place_name"]}{r0["race_num"]}R {r0["short_race_name"]}{w5_b_tag}</div>'
                    f'<div class="race-sub">{surf}{r0["distance"]}m ｜ 馬場:{rev_cond.get(safe_cond_code(r0["ground_cond"]), "良")}</div>'
                    f'<div class="race-pick">'
                    f'<div class="pick-line"><span class="pick-label">🥇 勝率1位:</span>{h1_badge}<span class="pick-horse">{clean_text_jp(h1["horse_name"])}</span><span class="pick-pct">({h1["AI勝率"]:.1f}%)</span></div>'
                    f'{h2_str}'
                    f'</div></div>'
                )
                st.markdown(w5_card_html, unsafe_allow_html=True)

                if st.button(f"👉 WIN5 #{idx_w}（{r0['place_name']}{r0['race_num']}R）詳細", key=f"wbtn_{rid}", use_container_width=True):
                    st.session_state["detail_from_win5"] = True
                    st.session_state["selected_race_id"] = rid
                    st.rerun()
