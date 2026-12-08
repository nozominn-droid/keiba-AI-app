import psycopg2
from test_extract import conn_params  # 接続成功済みの設定をそのまま読み込む

with psycopg2.connect(**conn_params) as conn:
    cur = conn.cursor()
    for tbl in ["jvd_ra", "jvd_se", "jvd_um"]:
        cur.execute(f"""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = '{tbl}'
        """)
        cols = [r[0] for r in cur.fetchall()]
        print(f"=== {tbl} の全列名 ===")
        print(cols)