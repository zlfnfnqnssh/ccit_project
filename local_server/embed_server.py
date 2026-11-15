import os
import sys
import threading
import traceback
import time

import psycopg2
from psycopg2.extras import DictCursor

import torch
from sentence_transformers import SentenceTransformer
from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    utility,
)

from fastapi import FastAPI

# =========================
# 0. 설정
# =========================

# PostgreSQL
DB_CONFIG = {
    "host": "localhost",
    "dbname": "forensic_db",
    "user": "postgres",
    "password": "admin123",
}

RESULT_TABLE = "forensic_keyword_results"

# Milvus
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
MILVUS_COLLECTION = "tag_test"  # 컬렉션 이름

# sentence-transformers 모델
ST_MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"

# all-MiniLM-L12-v2 → 384차원
EMBED_DIM = 384

# 워커 수
NUM_WORKERS = 5

# 한 번에 처리할 PostgreSQL row 수
BATCH_SIZE = 96

# GPU VRAM 보호용 encode 내부 배치 (VRAM 부족하면 16/8로 낮추기)
EMBED_BATCH_SIZE = 32

# description + type/time/tag 합친 text 4000자 제한
MAX_TEXT_LEN = 4000

# =========================
# GPU/CPU 디바이스 선택
# =========================
# 강제 지정 가능: set EMBED_DEVICE=cpu 또는 EMBED_DEVICE=cuda
FORCE_DEVICE = os.getenv("EMBED_DEVICE", "").strip().lower()
if FORCE_DEVICE in ("cpu", "cuda"):
    DEVICE = FORCE_DEVICE
else:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# GPU에서 model.encode를 여러 스레드가 동시에 호출하면 충돌/병목/메모리 튐 가능
ENCODE_LOCK = threading.Lock()

# FastAPI에서 /run-embed를 동시에 여러 번 호출하는 것 방지
RUN_LOCK = threading.Lock()

# =========================
# 공통 로그 함수
# =========================
def log(level, who, msg):
    print(f"[{level}][{who}] {msg}", flush=True)


# =========================
# 1. SentenceTransformer 모델 로딩 (전역 공유)
# =========================
log("INFO", "MAIN", f"PYTHON: {sys.executable}")
log("INFO", "MAIN", f"torch: {torch.__version__}, cuda_build={torch.version.cuda}, cuda_available={torch.cuda.is_available()}")
log("INFO", "MAIN", f"임베딩 모델 로딩 중: {ST_MODEL_NAME} (device={DEVICE})")

try:
    model = SentenceTransformer(ST_MODEL_NAME, device=DEVICE)
    model.max_seq_length = 512
    model.eval()
    if DEVICE == "cuda" and torch.cuda.is_available():
        try:
            log("INFO", "MAIN", f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    log("INFO", "MAIN", "임베딩 모델 로딩 완료")
except Exception as e:
    log("ERROR", "MAIN", f"임베딩 모델 로딩 실패: {e}")
    traceback.print_exc()
    raise


# =========================
# 2. Milvus 연결 & 컬렉션 준비
# =========================
def init_milvus():
    log("INFO", "MAIN", f"Milvus 연결 시도: {MILVUS_HOST}:{MILVUS_PORT}")
    connections.connect(
        alias="default",
        host=MILVUS_HOST,
        port=MILVUS_PORT,
    )
    log("INFO", "MAIN", "Milvus 연결 성공")

    # 기존 컬렉션 있으면 드롭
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

    # PostgreSQL 연결
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor(cursor_factory=DictCursor)
        log("INFO", name, "PostgreSQL 연결 성공")
    except Exception as e:
        log("ERROR", name, f"PostgreSQL 연결 실패: {e}")
        traceback.print_exc()
        summary_list.append(f"[{name}] PostgreSQL 연결 실패: {e}")
        return

    # Milvus 컬렉션 핸들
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

            texts, ids = [], []
            for r in rows:
                texts.append(build_text(r))
                ids.append(int(r["id"]))

            t0 = time.time()

            # GPU일 때는 encode를 직렬화(락)해서 안정성 확보
            if DEVICE == "cuda":
                with ENCODE_LOCK:
                    with torch.inference_mode():
                        embeddings = model.encode(
                            texts,
                            batch_size=min(EMBED_BATCH_SIZE, len(texts)),
                            convert_to_numpy=True,
                            show_progress_bar=False,
                        )
            else:
                embeddings = model.encode(
                    texts,
                    batch_size=min(EMBED_BATCH_SIZE, len(texts)),
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )

            t1 = time.time()
            log("INFO", name, f"임베딩 완료 ({batch_count}개, {t1 - t0:.2f}초, device={DEVICE})")

            data = [ids, texts, embeddings.tolist()]

            try:
                insert_result = coll.insert(data)
                log(
                    "INFO",
                    name,
                    f"Milvus insert 완료 ({batch_count}개) - 예: {insert_result.primary_keys[:3]}{'...' if len(insert_result.primary_keys) > 3 else ''}",
                )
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
# 5. 전체 파이프라인 실행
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

    # 엔티티 수 정확도 위해 flush
    try:
        coll = get_collection()
        coll.flush()
    except Exception:
        pass

    try:
        coll = get_collection()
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
    lines.append(f"- device: {DEVICE}")
    lines.append(f"- torch: {torch.__version__} (cuda_build={torch.version.cuda}, cuda_available={torch.cuda.is_available()})")
    lines.append(f"- EMBED_BATCH_SIZE: {EMBED_BATCH_SIZE}")
    if total_rows is not None:
        lines.append(f"- {RESULT_TABLE} 총 행 수: {total_rows}")
    lines.append("")
    lines.append("=== 메인 로그 ===")
    lines.extend(main_summary)
    lines.append("")
    lines.append("=== 워커별 요약 ===")
    lines.extend(worker_summaries or ["워커 요약 없음"])
    return "\n".join(lines)


# =========================
# 6. FastAPI 서버
# =========================
app = FastAPI()

@app.get("/health")
def health():
    return {
        "status": "ok",
        "python": sys.executable,
        "device": DEVICE,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }

@app.post("/run-embed")
def run_embed():
    # 동시에 여러 요청 들어오면 한 번만 돌리기
    acquired = RUN_LOCK.acquire(blocking=False)
    if not acquired:
        return {"status": "busy", "message": "embedding pipeline is already running"}

    try:
        summary = run_milvus_embedding_pipeline()
        return {"status": "done", "summary": summary}
    finally:
        RUN_LOCK.release()


if __name__ == "__main__":
    import uvicorn
    # GPU/모델 로딩 때문에 workers=1 권장(멀티 워커면 프로세스마다 모델이 따로 로드됨)
    uvicorn.run(app, host="0.0.0.0", port=8001, reload=False, workers=1)
