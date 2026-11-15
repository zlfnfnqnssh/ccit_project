# embed_worker.py
import argparse
import json
import threading
import traceback
import time
from collections import deque
from typing import Optional

import psycopg2
from psycopg2.extras import DictCursor

from sentence_transformers import SentenceTransformer
from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    utility,
)

import urllib.request


# =========================
# 0. 설정
# =========================

DB_CONFIG = {
    "host": "localhost",
    "dbname": "forensic_db",
    "user": "postgres",
    "password": "admin123",
}

RESULT_TABLE = "forensic_keyword_results"

MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
MILVUS_COLLECTION = "tag_test"

ST_MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
EMBED_DIM = 384

NUM_WORKERS = 5
BATCH_SIZE = 96
MAX_TEXT_LEN = 4000


# =========================
# 콜백/로그 버퍼 (추가)
# =========================
RUN_ID: str = ""
TOKEN: str = ""
CALLBACK_URL: str = ""

LOG_BUF = deque(maxlen=12000)  # 너무 커지지 않게 tail만 유지
LOG_LOCK = threading.Lock()


def log(level, who, msg):
    line = f"[{level}][{who}] {msg}"
    with LOG_LOCK:
        LOG_BUF.append(line)
    print(line, flush=True)


def get_log_tail(max_lines: int = 800) -> str:
    with LOG_LOCK:
        tail = list(LOG_BUF)[-max_lines:]
    return "\n".join(tail)


def post_callback(status: str, return_code: int, summary: str):
    """
    워커 종료 시 API로 완료 신호 + 로그 전달
    """
    if not CALLBACK_URL:
        # 콜백 없이 단독 실행하는 경우
        return

    payload = {
        "run_id": RUN_ID,
        "token": TOKEN,
        "status": status,
        "return_code": return_code,
        "summary": summary,
        "log_tail": get_log_tail(800),
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        CALLBACK_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except Exception as e:
        # 콜백 실패해도 워커 자체 결과는 끝난 상태여야 하니 여기서 죽이면 안 됨
        log("ERROR", "CALLBACK", f"callback 실패: {e}")


# =========================
# 1. SentenceTransformer 모델 로딩 (전역 공유)
# =========================
log("INFO", "MAIN", f"임베딩 모델 로딩 중: {ST_MODEL_NAME}")
model = SentenceTransformer(ST_MODEL_NAME)
model.max_seq_length = 512
log("INFO", "MAIN", "임베딩 모델 로딩 완료")


# =========================
# 2. Milvus 연결 & 컬렉션 준비
# =========================
def init_milvus():
    log("INFO", "MAIN", f"Milvus 연결 시도: {MILVUS_HOST}:{MILVUS_PORT}")
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
    log("INFO", "MAIN", "Milvus 연결 성공")

    if utility.has_collection(MILVUS_COLLECTION):
        log("INFO", "MAIN", f"기존 컬렉션 '{MILVUS_COLLECTION}' 발견 → drop_collection으로 삭제")
        utility.drop_collection(MILVUS_COLLECTION)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=MAX_TEXT_LEN),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ]

    schema = CollectionSchema(fields=fields, description="Embeddings for forensic_keyword_results (id, text, vector)")
    coll = Collection(name=MILVUS_COLLECTION, schema=schema, using="default")
    log("INFO", "MAIN", f"컬렉션 '{MILVUS_COLLECTION}' 새로 생성 완료 (필드: id, text, vector)")

    index_params = {
        "index_type": "IVF_FLAT",
        "metric_type": "COSINE",
        "params": {"nlist": 1024},
    }

    log("INFO", "MAIN", "벡터 인덱스 생성 중 ...")
    coll.create_index(field_name="vector", index_params=index_params)
    log("INFO", "MAIN", "벡터 인덱스 생성 완료")

    coll.load()
    log("INFO", "MAIN", "컬렉션 load 완료")


def get_collection():
    return Collection(MILVUS_COLLECTION)


# =========================
# 3. 텍스트 전처리
# =========================
def build_text(row):
    t = row.get("type") or ""
    ts = row.get("lastwritetimestamp") or ""
    tag = row.get("tag") or ""
    desc = row.get("description") or ""

    parts = []
    if t:
        parts.append(f"[type] {t}")
    if ts:
        parts.append(f"[time] {ts}")
    if tag:
        parts.append(f"[tag] {tag}")
    if desc:
        parts.append(desc)

    text = " | ".join(parts)
    if len(text) > MAX_TEXT_LEN:
        text = text[:MAX_TEXT_LEN]
    return text


# =========================
# 4. 워커 함수
# =========================
def worker(worker_idx, summary_list):
    name = f"Worker-{worker_idx}"
    log("INFO", name, "시작")

    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor(cursor_factory=DictCursor)
        log("INFO", name, "PostgreSQL 연결 성공")
    except Exception as e:
        log("ERROR", name, f"PostgreSQL 연결 실패: {e}")
        traceback.print_exc()
        summary_list.append(f"[{name}] PostgreSQL 연결 실패: {e}")
        return

    try:
        coll = get_collection()
    except Exception as e:
        log("ERROR", name, f"Milvus 컬렉션 핸들 획득 실패: {e}")
        traceback.print_exc()
        conn.close()
        summary_list.append(f"[{name}] Milvus 컬렉션 핸들 획득 실패: {e}")
        return

    last_id = 0
    total_processed = 0

    try:
        while True:
            cur.execute(
                f"""
                SELECT id, type, lastwritetimestamp, tag, description
                FROM {RESULT_TABLE}
                WHERE id > %s
                  AND (id %% %s) = %s
                ORDER BY id
                LIMIT %s;
                """,
                (last_id, NUM_WORKERS, worker_idx, BATCH_SIZE),
            )
            rows = cur.fetchall()

            if not rows:
                log("INFO", name, f"더 이상 처리할 행 없음. 종료. (총 처리 {total_processed} 행)")
                break

            last_id = rows[-1]["id"]
            batch_count = len(rows)
            total_processed += batch_count
            log("INFO", name, f"{batch_count}개 row 조회 (last_id={last_id}, 누적={total_processed})")

            texts = []
            ids = []
            for r in rows:
                texts.append(build_text(r))
                ids.append(int(r["id"]))

            t0 = time.time()
            embeddings = model.encode(
                texts,
                batch_size=len(texts),
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            t1 = time.time()
            log("INFO", name, f"임베딩 완료 ({batch_count}개, {t1 - t0:.2f}초 소요)")

            data = [ids, texts, embeddings.tolist()]

            try:
                coll.insert(data)
                log("INFO", name, f"Milvus insert 완료 ({batch_count}개)")
            except Exception as e:
                log("ERROR", name, f"Milvus insert 실패: {e}")
                traceback.print_exc()
                summary_list.append(f"[{name}] Milvus insert 실패: {e}")

    except Exception as e:
        log("ERROR", name, f"worker 내부 예외: {e}")
        traceback.print_exc()
        summary_list.append(f"[{name}] worker 내부 예외: {e}")
    finally:
        try:
            conn.close()
            log("INFO", name, "PostgreSQL 연결 종료")
        except Exception:
            pass

    log("INFO", name, f"종료 (총 처리 {total_processed} 행)")
    summary_list.append(f"[{name}] 총 처리 {total_processed} 행")


# =========================
# 5. 전체 파이프라인
# =========================
def run_milvus_embedding_pipeline():
    main_summary = []

    try:
        init_milvus()
    except Exception as e:
        msg = f"Milvus 초기화 실패: {e}"
        log("ERROR", "MAIN", msg)
        traceback.print_exc()
        return msg

    total_rows = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        with conn.cursor(cursor_factory=DictCursor) as cur:
            cur.execute(f"SELECT COUNT(*) AS cnt FROM {RESULT_TABLE};")
            total_rows = cur.fetchone()["cnt"]
            msg = f"{RESULT_TABLE} 총 행 수: {total_rows}"
            log("INFO", "MAIN", msg)
            main_summary.append(msg)
    except Exception as e:
        msg = f"{RESULT_TABLE} 총 개수 조회 실패: {e}"
        log("ERROR", "MAIN", msg)
        traceback.print_exc()
        main_summary.append(msg)
    finally:
        try:
            conn.close()
        except Exception:
            pass

    worker_summaries = []
    threads = []
    for idx in range(NUM_WORKERS):
        t = threading.Thread(target=worker, args=(idx, worker_summaries), name=f"Worker-{idx}")
        threads.append(t)
        t.start()
        log("INFO", "MAIN", f"Worker-{idx} 시작")

    for t in threads:
        t.join()
        log("INFO", "MAIN", f"{t.name} 종료 확인")

    log("INFO", "MAIN", "모든 워커 작업 완료")
    main_summary.append("모든 워커 작업 완료")

    try:
        coll = get_collection()
        try:
            coll.flush()
        except Exception:
            pass
        milvus_count = coll.num_entities
        msg = f"Milvus 컬렉션 '{MILVUS_COLLECTION}' 엔티티 수: {milvus_count}"
        log("INFO", "MAIN", msg)
        main_summary.append(msg)
    except Exception as e:
        msg = f"Milvus 엔티티 수 조회 실패: {e}"
        log("ERROR", "MAIN", msg)
        traceback.print_exc()
        main_summary.append(msg)

    lines = []
    lines.append("=== Milvus Embedding Pipeline Summary ===")
    if total_rows is not None:
        lines.append(f"- {RESULT_TABLE} 총 행 수: {total_rows}")
    lines.append("")
    lines.append("=== 메인 로그 ===")
    lines.extend(main_summary)
    lines.append("")
    lines.append("=== 워커별 요약 ===")
    lines.extend(worker_summaries or ["워커 요약 없음"])

    return "\n".join(lines)


def main():
    global RUN_ID, TOKEN, CALLBACK_URL

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=str, required=False, default="")
    parser.add_argument("--token", type=str, required=False, default="")
    parser.add_argument("--callback-url", type=str, required=False, default="")
    args = parser.parse_args()

    RUN_ID = args.run_id
    TOKEN = args.token
    CALLBACK_URL = args.callback_url

    try:
        summary = run_milvus_embedding_pipeline()
        rc = 0 if not summary.startswith("Milvus 초기화 실패") else 1
        status = "done" if rc == 0 else "failed"
        post_callback(status=status, return_code=rc, summary=summary)
    except Exception as e:
        summary = f"worker fatal error: {e}\n{traceback.format_exc()}"
        log("ERROR", "MAIN", summary)
        post_callback(status="failed", return_code=1, summary=summary)


if __name__ == "__main__":
    main()
