"""Console-only wall and process CPU timings for the RGB script."""
import os
import time


def timing_start():
    return time.perf_counter(), time.process_time()


def timing_report(label, started):
    """Report this process's CPU time, excluding CPU used by child processes."""
    ended = timing_start()
    print(
        f"TIMING pid={os.getpid()} {label}: "
        f"wall={ended[0] - started[0]:.3f}s cpu={ended[1] - started[1]:.3f}s",
        flush=True,
    )
    return timing_start()
