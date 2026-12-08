import pandas as pd
import psycopg2

conn_params = {
    "host": "localhost",
    "port": 5432,
    "dbname": "pckeiba",  
    "user": "postgres",
    "password": "Nozomi1125"
}

with open("extract.sql", "r", encoding="utf-8") as f:
    sql_query = f.read()

print("データベースからデータを抽出中...")
try:
    with psycopg2.connect(**conn_params) as conn:
        df = pd.read_sql(sql_query, conn)
    print(f"抽出完了！ 総行数: {len(df):,} 行 / レース数: {df['race_id'].nunique():,} レース")
    df.to_csv("raw_data.csv", index=False, encoding="utf-8-sig")

except UnicodeDecodeError as e:
    # 日本語(cp932)のエラーメッセージを解読して表示
    print("【PostgreSQLからのエラー内容】:")
    print(e.object.decode("cp932", errors="replace"))
except Exception as e:
    print("【その他のエラー】:", e)