# ==============================================================================
# File: resilience_retries.py
# What this file does in plain English:
# Real-world networks hiccup and external APIs sometimes hang!
# This file gives PulseAI two safety nets:
#   1. Exponential Backoff with Jitter -> If a call fails, wait briefly (with a
#      tiny random delay so 100 servers don't retry at once) and try again.
#   2. Node Timeouts -> Stop sluggish tasks from freezing the hospital dashboard.
# ==============================================================================

import time, random
from typing import Callable, Any


# Function: execute_with_exponential_backoff
# What it does: Runs any risky function up to max_attempts times, doubling the
# pause window (+ small random jitter) after each failure before re-raising.
def execute_with_exponential_backoff(operation: Callable[[], Any], max_attempts: int=4, initial_interval: float=0.05, backoff_factor: float=2.0, max_interval: float=0.5) -> Any:
    """Retry a callable with exponential backoff and random jitter on errors."""
    attempt = 1
    current_interval = initial_interval
    while attempt <= max_attempts:
        try:
            return operation()
        except Exception as e:
            if attempt == max_attempts:
                raise e
            # Small random jitter prevents thundering-herd retries across callers
            jitter = random.uniform(0.005, 0.02)
            sleep_time = min(max_interval, current_interval) + jitter
            time.sleep(sleep_time)
            current_interval *= backoff_factor
            attempt += 1


# Function: execute_with_timeout
# What it does: Runs an operation and measures elapsed wall time — raises a clear
# TimeoutError if the execution exceeds the strict per-node SLA deadline.
def execute_with_timeout(operation: Callable[[], Any], timeout_seconds: float=0.2) -> Any:
    """Execute an operation and enforce a per-node wall-clock timeout deadline."""
    start_time = time.time()
    res = operation()
    elapsed = time.time() - start_time
    if elapsed > timeout_seconds:
        raise TimeoutError(f'Operation exceeded per-node timeout deadline of {timeout_seconds}s (took {elapsed:.3f}s)')
    return res


if __name__ == '__main__':
    calls = [0]

    # Function: flaky_api (local demo helper)
    # What it does: Pretends to be an unstable network service that fails twice
    # before succeeding on the third attempt so we can watch retries work live.
    def flaky_api():
        calls[0] += 1
        if calls[0] < 3:
            raise ConnectionResetError(f'Simulated network glitch (Call #{calls[0]})')
        return {'status': 'SUCCESS', 'calls': calls[0]}

    result = execute_with_exponential_backoff(flaky_api)
    print('Result:', result)
