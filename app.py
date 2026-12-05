import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import re
import time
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
    .badge-ocr-draw {
        background-color: #0d9488 !important;
        color: #ffffff !important;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.70rem;
        font-weight: bold;
    }
    .badge-odds-ok {
        background-color: #16a34a !important;
        color: #ffffff !important;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.70rem;
        font-weight: bold;
    }
    .badge-buy {
        background-color: #15803d !important;
        color: #ffffff !important;
        padding: 1px 5px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: bold;
        margin-left: 4px;
        vertical-align: middle;
    }
    .badge-bias {
        background-color: #7c3aed !important;
        color: #ffffff !important;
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
    .waku-5 { background-color: #eab308 !important; color: