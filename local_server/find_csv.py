import threading
import subprocess
import time

# ==============================
# 설정부
# ==============================
targets = ["25.5.63.194"]
thread_limit = 10         # 동시에 실행할 스레드 수
interval_sec = 1          # 각 ping 사이 간격 (초)
ping_count = 1000           # 한 타겟당 ping 횟수
timeout_ms = 1000         # 타임아웃 (ms)

# ==============================
# 함수 정의
# ==============================
def ping_target(t):
    """개별 타겟 ping"""
    cmd = ["ping"]
    if subprocess.os.name == "nt":  # Windows
        cmd += ["-n", str(ping_count), "-w", str(timeout_ms)]
    else:  # Linux/macOS
        cmd += ["-c", str(ping_count), "-i", str(interval_sec), t]
    cmd.append(t)

    print(f"[+] Start ping to {t}")
    subprocess.run(cmd)
    print(f"[-] End ping to {t}")

def run_limited_parallel_ping():
    """스레드 제한 + 속도 조절"""
    active_threads = []

    for target in targets:
        th = threading.Thread(target=ping_target, args=(target,))
        th.start()
        active_threads.append(th)

        # 스레드 수 제한
        if len(active_threads) >= thread_limit:
            for t in active_threads:
                t.join()
            active_threads = []

        # 타겟 간 간격 (너무 빠른 동시 실행 방지)
        time.sleep(interval_sec)

    # 남은 스레드 정리
    for t in active_threads:
        t.join()

if __name__ == "__main__":
    run_limited_parallel_ping()
