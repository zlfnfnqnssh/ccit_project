
import psycopg2
from psycopg2.extras import DictCursor
import sys

sys.stdout.reconfigure(encoding='utf-8')

DB_CONFIG = {
    "host": "localhost",
    "dbname": "forensic_db",
    "user": "postgres",
    "password": "admin123",
}

try:
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor(cursor_factory=DictCursor)
    
    # 1. Check distinct types
    cur.execute("SELECT DISTINCT type FROM artifact_all")
    types = cur.fetchall()
    print("Available Artifact Types:", [t[0] for t in types])
    print("-" * 20)

    # 2. Query for the specific suspicious file in ALL artifacts
    suspicious_file = "Dtafalonso"
    query = f"""
        SELECT type, lastwritetimestamp, description, tag
        FROM artifact_all 
        WHERE description LIKE '%{suspicious_file}%'
    """
    cur.execute(query)
    rows = cur.fetchall()
    
    print(f"Found {len(rows)} artifacts matching '{suspicious_file}':")
    for row in rows:
        print(f"type: {row['type']}")
        print(f"lastwritetimestamp: {row['lastwritetimestamp']}")
        print(f"description: {row['description']}")
        print(f"tag: {row.get('tag', 'N/A')}")
        print("-" * 20)
        
except Exception as e:
    print(f"Error: {e}")
finally:
    if 'conn' in locals() and conn:
        conn.close()
