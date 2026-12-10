"""Flame graph of the program's own timeline markers (NVTX ranges) from an Nsight Systems capture.

    nsys profile --trace=cuda,nvtx,opengl -o out/profile/timeline build/wind_tunnel.exe --flow-speed 100 --run-for 100
    nsys export --type=sqlite -o out/profile/timeline.sqlite out/profile/timeline.nsys-rep
    python tools/flamegraph.py out/profile/timeline.sqlite out/profile/flamegraph.svg

Each CPU thread is a tower; a box's width is the time spent inside that range (and the ranges
nested in it), summed over the whole run. Threads with the same name (the OpenMP workers) are one
tower: the mean of those threads, so its width compares with the main thread's. Built from instrumentation, not sampling: CPU sampling in
Nsight Systems needs administrator rights on Windows. No dependencies beyond the standard library.
"""
import colorsys
import hashlib
import sqlite3
import sys
from xml.sax.saxutils import escape


def load(path):
    db = sqlite3.connect(path)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    names = {tid: strings.get(nid, str(tid)) for nid, _, tid in db.execute("SELECT nameId, priority, globalTid FROM ThreadNames")}
    rows = db.execute(
        "SELECT start, end, text, textId, globalTid FROM NVTX_EVENTS "
        "WHERE eventType = 59 AND end IS NOT NULL ORDER BY globalTid, start").fetchall()
    return rows, strings, names


def build_tree(rows, strings, names):
    """Nest the ranges of each thread by time and add up the time of every path."""
    root = {"name": "all threads", "t": 0.0, "kids": {}}
    stacks = {}
    members = {}   # thread name -> the threads that have it
    for start, end, text, text_id, tid in rows:
        label = text if text is not None else strings.get(text_id, "?")
        stack = stacks.setdefault(tid, [])
        while stack and stack[-1][0] <= start:
            stack.pop()
        thread = names.get(tid, "thread %d" % (tid & 0xffffff))
        members.setdefault(thread, set()).add(tid)
        path = [thread] + [s[1] for s in stack] + [label]
        dur = (end - start) * 1e-6   # ms
        node = root
        for depth, name in enumerate(path):
            node = node["kids"].setdefault(name, {"name": name, "t": 0.0, "kids": {}})
            if depth == len(path) - 1:
                node["t"] += dur
        stack.append((end, label))
    # threads that share a name: the mean thread
    def scale(n, k):
        n["t"] /= k
        for c in n["kids"].values():
            scale(c, k)

    for name, tids in members.items():
        if len(tids) > 1:
            node = root["kids"].pop(name)
            scale(node, len(tids))
            node["name"] = "%s (mean of %d threads)" % (name, len(tids))
            root["kids"][node["name"]] = node
    # a thread's own width: the sum of its top-level ranges
    for thread in root["kids"].values():
        thread["t"] = sum(k["t"] for k in thread["kids"].values())
    root["t"] = sum(k["t"] for k in root["kids"].values())
    return root


def colour(name):
    h = int(hashlib.md5(name.encode()).hexdigest(), 16)
    r, g, b = colorsys.hsv_to_rgb(0.02 + (h % 1000) / 1000 * 0.12, 0.55 + (h // 1000 % 100) / 400, 0.95)
    return "rgb(%d,%d,%d)" % (r * 255, g * 255, b * 255)


def render(root, out, title):
    width, row, pad = 1400, 20, 10
    depth = 0

    def max_depth(n, d):
        nonlocal depth
        depth = max(depth, d)
        for k in n["kids"].values():
            max_depth(k, d + 1)

    max_depth(root, 0)
    height = (depth + 1) * row + 60
    scale = (width - 2 * pad) / max(root["t"], 1e-9)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="Verdana, sans-serif" '
             'font-size="12">' % (width, height),
             '<rect width="100%" height="100%" fill="#fdfaf5"/>',
             '<text x="%d" y="24" font-size="16">%s</text>' % (pad, escape(title)),
             '<text x="%d" y="44" fill="#666">box width = time inside the range (ms, summed over the run); '
             'hover for numbers</text>' % pad]

    def draw(n, x, d, total):
        w = n["t"] * scale
        if w < 0.5:
            return
        y = height - (d + 1) * row
        pct = 100.0 * n["t"] / max(total, 1e-9)
        parts.append('<g><title>%s: %.0f ms (%.1f %%)</title><rect x="%.1f" y="%d" width="%.1f" height="%d" '
                     'fill="%s" stroke="#fdfaf5" stroke-width="0.6"/>' % (
                         escape(n["name"]), n["t"], pct, x, y, w, row - 1,
                         "#ddd" if d == 0 else colour(n["name"])))
        label = n["name"]
        if w > 40:
            chars = int(w / 7.2)
            if len(label) > chars:
                label = label[:max(chars - 2, 1)] + ".."
            parts.append('<text x="%.1f" y="%d">%s</text>' % (x + 3, y + row - 6, escape(label)))
        parts.append("</g>")
        cx = x
        for k in sorted(n["kids"].values(), key=lambda k: -k["t"]):
            draw(k, cx, d + 1, total)
            cx += k["t"] * scale

    draw(root, pad, 0, root["t"])
    parts.append("</svg>")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    rows, strings, names = load(sys.argv[1])
    tree = build_tree(rows, strings, names)
    title = sys.argv[3] if len(sys.argv) > 3 else "F1 virtual wind tunnel: where the CPU threads spend their time"
    render(tree, sys.argv[2], title)
    for t in sorted(tree["kids"].values(), key=lambda k: -k["t"]):
        print("%-28s %9.0f ms" % (t["name"], t["t"]))
        for k in sorted(t["kids"].values(), key=lambda k: -k["t"]):
            print("    %-40s %9.0f ms" % (k["name"], k["t"]))
            for g in sorted(k["kids"].values(), key=lambda g: -g["t"]):
                print("        %-36s %9.0f ms" % (g["name"], g["t"]))
    print("wrote", sys.argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
