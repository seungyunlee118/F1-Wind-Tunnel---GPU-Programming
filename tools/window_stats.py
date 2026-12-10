"""GPU kernel and NVTX range totals over the last part of an Nsight Systems capture.

A laptop GPU starts a load at reduced clocks and only reaches full clocks after ~20 s, so the whole
capture averages two different machines. This sums only the window [end - seconds, end].

    python tools/window_stats.py out/profile/timeline.sqlite 25
"""
import sqlite3
import sys
from collections import defaultdict


def main():
    db, seconds = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    end = con.execute("SELECT MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    t0 = end - int(seconds * 1e9)

    kernels = defaultdict(lambda: [0, 0])
    busy = 0
    for name, start, stop in con.execute(
            "SELECT shortName, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ?", (t0,)):
        k = kernels[names.get(name, str(name))]
        k[0] += stop - start
        k[1] += 1
        busy += stop - start
    window = end - t0
    print(f"last {seconds:.0f} s of the capture: GPU busy with kernels {100 * busy / window:.1f} % of the time")
    print(f"{'kernel':<28}{'share':>8}{'calls':>8}{'ms per call':>13}")
    for name, (t, n) in sorted(kernels.items(), key=lambda kv: -kv[1][0]):
        print(f"{name:<28}{100 * t / busy:7.1f}%{n:8d}{t / n * 1e-6:13.3f}")

    ranges = defaultdict(lambda: [0, 0])
    for text, tid, start, stop in con.execute(
            "SELECT COALESCE(n.text, s.value), n.globalTid, n.start, n.end FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds s ON n.textId = s.id WHERE n.end IS NOT NULL AND n.start >= ?", (t0,)):
        r = ranges[text]
        r[0] += stop - start
        r[1] += 1
    print(f"\n{'NVTX range':<42}{'s in window':>12}{'count':>8}{'ms each':>10}")
    for text, (t, n) in sorted(ranges.items(), key=lambda kv: -kv[1][0]):
        print(f"{text:<42}{t * 1e-9:12.2f}{n:8d}{t / n * 1e-6:10.2f}")


if __name__ == "__main__":
    main()
