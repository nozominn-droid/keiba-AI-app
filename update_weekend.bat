@echo off
chcp 65001
cd /d C:\keiba_AI

echo 1. 週末の対象レースデータを抽出・特徴量計算中...
python predict_prep.py

echo 2. 最新の予測データをGitHubへアップロード中...
git add weekend_features.csv
git commit -m "Update weekend race features"
git push origin main

echo 完了しました！数分後にスマホアプリに最新レースが反映されます。
pause