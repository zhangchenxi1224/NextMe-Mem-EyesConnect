"""Check the public aggregate tables and print all README result tables with --tables."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = {"deepseek": "DeepSeek V4.1 Flash 1214", "astra": "Astra 6.3 Medium", "qwen": "Qwen3.8 Flash"}
HISTORY = ["target", "recent_clear", "recent_blur", "related_clear", "related_blur"]
OLD = {"qwen35-9b": "Qwen3.5-9B", "qwen3-omni-30b": "Qwen3-Omni-30B"}
VIEWS = ["target", "recent", "related", "recent_full", "related_full"]


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def close(x, y, detail, tol=0.0000002):
    require(math.isclose(float(x), float(y), abs_tol=tol, rel_tol=0), (detail, x, y))


def rows(file):
    with (ROOT / "results" / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def metrics(file, models, views, conditions, n=1000):
    result = {}
    for r in rows(file):
        key = r["model"], r["view"], r["condition"]
        require(key not in result and int(r["n"]) == n, key)
        prev = 0
        for threshold in ("02", "05", "10"):
            hits = int(r["hits" + threshold])
            require(prev <= hits <= n, key)
            close(hits / n, r["pck" + threshold], key)
            prev = hits
        require(0 <= float(r["macro_pck05"]) <= 1 and float(r["distance_px"]) >= 0, key)
        result[key] = r
    require(set(result) == {(m, v, c) for m in models for v in views for c in conditions}, file)
    return result


def check_ab(file, data):
    result = {}
    for r in rows(file):
        m, c = r["model"], r["condition"]
        a, b = data[m, "A", c], data[m, "B", c]
        require((m, c) not in result, r)
        both, only_a, only_b, neither = (int(r[k]) for k in ("both_hit", "a_only", "b_only", "neither_hit"))
        require(min(both, only_a, only_b, neither) >= 0, r)
        require(both + only_a + only_b + neither == int(r["n"]) == 1000, r)
        require(both + only_a == int(a["hits05"]) and both + only_b == int(b["hits05"]), r)
        close((only_b - only_a) / 10, r["delta_pp"], r)
        close(float(b["distance_px"]) - float(a["distance_px"]), r["delta_px"], r, 0.000001)
        for unit in ("px", "pp"):
            require(float(r["ci95_low_" + unit]) <= float(r["ci95_high_" + unit]), r)
        result[m, c] = r
    require(len(result) * 2 == len(data), file)
    return result


def check_contrasts(data, subset, old):
    tests = rows("main/paired.csv")
    require(len(tests) == len({tuple(r.values())[:4] for r in tests}) == 168, "main tests")
    for r in tests:
        m, c, field = r["group"], r["contrast"], r["metric"]
        if r["comparison"] == "between":
            pairs = [(model, c) for model in m.split(" - ")]
        elif c == "blur_gain - clear_gain":
            pairs = [(m, mode) for mode in ("related_blur", "recent_blur", "related_clear", "recent_clear")]
        else:
            pairs = [(m, mode) for mode in c.split(" - ")]
        diff = sum(sign * float(data[name, "B", mode][field]) for sign, (name, mode) in zip([1,-1,-1,1], pairs))
        close(diff, r["delta"], r, 0.0000004)
        require(float(r["ci95_low"]) <= float(r["ci95_high"]), r)
    for file, count, table in [("appendix/matched_987_paired.csv", 24, subset)]:
        tests = rows(file)
        require(len(tests) == count, file)
        for r in tests:
            m, v = r["model"], r.get("view", "B")
            plus, minus = r["contrast"].split(" - ")
            left, right = table[m, v, plus], table[m, v, minus]
            close(100 * (int(left["hits05"]) - int(right["hits05"])) / int(left["n"]), r["delta_pp"], r, 0.000006)
            require(float(r["ci95_low_pp"]) <= float(r["ci95_high_pp"]), r)


def check_analysis(main, old, sub, diffs):
    def table(name, n):
        t = rows("analysis/" + name + ".csv")
        require(len(t) == n, name)
        return t

    def flow(r):
        k, a, b, plus, minus = [int(r[f]) for f in ("n", "before", "after", "gained", "lost")]
        require(0 <= a <= k and 0 <= b <= k and 0 <= plus <= k-a and 0 <= minus <= a, r)
        require(b-a == plus-minus, r)
        close(100*(b-a)/k, r["delta_pp"], r, 0.000006)

    refs = {r["method"]: int(r["hits05"]) for r in table("gaze_references", 3)}
    changes = {}
    for r in table("hit_changes", 66):
        flow(r)
        m, x, y = r["model"], r["base"], r["added"]
        before = refs[x] if x in refs else int(main[m, "B", x]["hits05"])
        require(int(r["before"]) == before and r["after"] == main[m, "B", y]["hits05"], r)
        changes[m, x, y] = r
    cells = {}
    for r in table("subgroups", 195):
        flow(r)
        cells[r["group"], r["level"], r["model"], r["base"], r["added"]] = r
    for g in ["position", "shift", "retrieval"]:
        for t in {key[2:] for key in cells if key[0] == g}:
            for field in ("n", "before", "after", "gained", "lost"):
                total = sum(int(r[field]) for k, r in cells.items() if k[0] == g and k[2:] == t)
                require(total == int(changes[t][field]), (g, t, field))
    for r in table("history_length", 16):
        flow(r)
        if r["population"] == "all":
            for j, k in [("before", "base"), ("after", "added")]:
                require(r[j] == old[r["model"], r["view"], r[k]]["hits05"], r)
    for r in table("view_average", 3):
        items = [v for (m, _), v in diffs.items() if r["model"] in (m, "equal_weight")]
        for k in ("delta_pp", "delta_px"):
            close(sum(float(z[k]) for z in items)/len(items), r[k], r, 0.000006)
    for r in table("spatial_diagnostics", 15):
        close(100*float(main[r["model"], "B", r["condition"]]["pck05"]), r["actual_pct"], r)
        close(float(r["actual_pct"])-float(r["same_task_other_pct"]), r["excess_same_task_pp"], r, 0.000011)
    for r in table("day_sensitivity", 18):
        t = main if r["population"] == "all" else sub
        diff = int(t[r["model"], "B", r["added"]]["hits05"]) - int(t[r["model"], "B", r["base"]]["hits05"])
        close(100*diff/int(r["n"]), r["delta_pp"], r, 0.000006)
        require(sum(int(r[k + "_days"]) for k in ("positive", "negative", "tied")) == 89, r)
    paired = {(r["group"], r["contrast"]): 100*float(r["delta"]) for r in rows("main/paired.csv")
              if r["comparison"] == "within" and r["metric"] == "pck05"}
    for file, count in [("within_effects", 27), ("gain_contrasts", 21), ("subgroup_gaps", 45)]:
        for r in table(file, count):
            if file == "within_effects":
                expected = paired[r["model"], r["contrast"]]
            elif file == "gain_contrasts":
                left = changes[r["model"], r["base"], r["added"]]
                right = changes[r["reference"], r["base"], r["added"]]
                expected = float(left["delta_pp"]) - float(right["delta_pp"])
            else:
                vals = [cells[r["group"], r[k], r["model"], r["base"], r["added"]] for k in ("left", "right")]
                expected = float(vals[0]["delta_pp"]) - float(vals[1]["delta_pp"])
            close(expected, r.get("gap_pp", r.get("delta_pp")), r, 0.000011)
            require(int(r["family_size"]) == count and float(r["sim95_low_pp"]) <= expected <= float(r["sim95_high_pp"]), r)


def main_details(main):
    labels = ["单帧", "近期清晰", "近期模糊", "跨天清晰", "跨天模糊"]
    metrics = [
        ("pck05", "PCK@5% ↑", max, ".1%"),
        ("pck10", "PCK@10% ↑", max, ".1%"),
        ("mse", "MSE ↓", min, ".7f"),
        ("distance_px", "平均误差 px ↓", min, ".1f"),
    ]
    for m, name in MAIN.items():
        data = [main[m, "B", c] for c in HISTORY]
        lines = ["#### " + name, "",
                 "| 条件 | " + " | ".join(title for _, title, _, _ in metrics) + " |",
                 "|---|" + "---:|" * len(metrics)]
        for label, row in zip(labels, data):
            n = int(row["n"])
            sse = float(row["sum_squared_error_px2"])
            close(sse / (2 * n * 2879**2), row["mse"], (m, label, "MSE"), 5.1e-8)
            require(0 <= float(row["mse"]) <= 1, (m, label))
            close(float(row["distance_px"]) / math.hypot(2880, 2880),
                  row["distance"], (m, label, "NME"), 5.1e-8)
            require(0 <= int(row["n_over20"]) <= n - int(row["hits10"]), (m, label))
            close(int(row["n_over20"]) / n, row["over20"], (m, label, "over20"))
            require(float(row["distance_px"])**2 <= sse / n + 0.001, (m, label))
            cells = [label]
            for field, _, best, fmt in metrics:
                value = float(row[field])
                cell = format(value, fmt)
                if value == best(float(r[field]) for r in data):
                    cell = "**" + cell + "**"
                cells.append(cell)
            lines.append("| " + " | ".join(cells) + " |")
        yield "\n".join(lines)


def check_significance(main):
    base = ("pck05", "pck10", "mse", "distance_px")
    endpoints = base + ("median_px", "p90_px")
    levels = {}
    for r in rows("analysis/condition_intervals.csv"):
        m, c, k = r["model"], r["condition"], r["metric"]
        require((m, c, k) not in levels and k in endpoints, r)
        levels[m, c, k] = float(r["estimate"])
        require(float(r["ci95_low"]) <= float(r["ci95_high"]), r)
        if k in base:
            scale = 100 if k in base[:2] else 1
            close(float(main[m, "B", c][k]), levels[m, c, k]/scale, r)
    require(set(levels) == {(m, c, k) for m in MAIN for c in HISTORY for k in endpoints}, "level coverage")

    def difference(m, c, k):
        if c == "blur_gain - clear_gain":
            return (difference(m, "related_blur - recent_blur", k)
                    - difference(m, "related_clear - recent_clear", k))
        a, b = c.split(" - ")
        return levels[m, a, k] - levels[m, b, k]

    conditions = {r["contrast"] for r in rows("analysis/within_effects.csv")}
    model_pairs = [(m, "") for m in MAIN] + [("astra", "deepseek"), ("astra", "qwen"), ("qwen", "deepseek")]
    for file, count in (("main/significance.csv", 216), ("analysis/error_distribution.csv", 72)):
        tests = rows(file)
        seen = set()
        for r in tests:
            m, ref, c, k = r["model"], r.get("reference", ""), r["contrast"], r["metric"]
            key = m, ref, c, k
            require(key not in seen and (m, ref) in model_pairs and c in conditions, r)
            seen.add(key)
            if count == 216:
                require(k in base, r)
            else:
                require(not ref and k in ("median_px", "p90_px", "net_win") and c != "blur_gain - clear_gain", r)
            if k == "net_win":
                wins, ties, losses = (int(r[f]) for f in ["wins", "ties", "losses"])
                require(min(wins, ties, losses) >= 0 and wins+ties+losses == 1000, r)
                expected = (wins-losses)/10
            else:
                expected = difference(m, c, k) - (difference(ref, c, k) if ref else 0)
            close(r["estimate"], expected, r, 1e-8)
            require(int(r["family_size"]) == count and float(r["se"]) > 0, r)
            require(0 < float(r["p_raw"]) <= float(r["p_adj"]) <= 1, r)
            require(float(r["ci95_low"]) <= float(r["ci95_high"]), r)
            lo, hi = float(r["sim95_low"]), float(r["sim95_high"])
            close((lo+hi)/2, expected, r, 1e-8)
            require((lo > 0 or hi < 0) == (float(r["p_adj"]) < .05), r)
        require(len(seen) == count, file)


def contrast_tables():
    selected = {
        "recent_blur - target": "近期模糊 − 单帧",
        "recent_blur - recent_clear": "近期模糊 − 近期清晰",
        "related_blur - recent_blur": "跨天模糊 − 近期模糊",
        "related_blur - related_clear": "跨天模糊 − 跨天清晰",
        "related_blur - target": "跨天模糊 − 单帧",
    }
    tests = {(r["model"], r["contrast"], r["metric"]): r for r in rows("main/significance.csv")
             if not r["reference"]}
    for m, name in MAIN.items():
        table = ["### " + name, "", "| 条件差 | Δ PCK@5% | Δ PCK@10% | Δ MSE | Δ 平均误差 px |",
                 "|---|---:|---:|---:|---:|"]
        for contrast, label in selected.items():
            cells = [label]
            for metric in ("pck05", "pck10", "mse", "distance_px"):
                r = tests[m, contrast, metric]
                digits = 6 if metric == "mse" else 2 if metric == "distance_px" else 1
                change = format(float(r["estimate"]), f"+.{digits}f")
                p = float(r["p_adj"])
                pv = "&lt;0.001" if p < .001 else f"{p:.3f}"
                cells.append(("**" + change + "**" if p < .05 else change) + " (" + pv + ")")
            table.append("| " + " | ".join(cells) + " |")
        yield "\n".join(table)


def render(main, old, diffs):
    one = ["| 模型 | 单帧 | 近期清晰 | 近期模糊 | 跨天清晰 | 跨天模糊 |", "|---|---:|---:|---:|---:|---:|"]
    for m, name in MAIN.items():
        hits = [int(main[m, "B", c]["hits05"]) for c in HISTORY]
        values = [f"**{h/10:.1f}%**" if h == max(hits) else f"{h/10:.1f}%" for h in hits]
        one.append("| " + " | ".join([name] + values) + " |")
    two = ["| 模型 | 历史条件 | A 鱼眼 | B 去鱼眼 | B − A（百分点） | 95% 区间 | 平均误差 A → B（px） |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for m, name in OLD.items():
        for c in VIEWS:
            a, b = old[m, "A", c], old[m, "B", c]
            d = diffs[m, c]
            two.append(f"| {name} | {chr(96)}{c}{chr(96)} | {int(a['hits05'])/10:.1f}% | {int(b['hits05'])/10:.1f}% | "
                       f"{float(d['delta_pp']):+.1f} | [{float(d['ci95_low_pp']):+.2f}, {float(d['ci95_high_pp']):+.2f}] | "
                       f"{float(a['distance_px']):.1f} → {float(b['distance_px']):.1f} |")
    return ("\n".join(one), *main_details(main), "\n".join(two))


def check_mechanisms():
    metrics = ("pck05", "pck10", "mse", "distance_px", "last_px", "recent_px", "memory_px")
    scores = {(r["model"], r["condition"], r["metric"]): r for r in rows("analysis/condition_intervals.csv")}
    originals = {(r["model"], r["reference"], r["contrast"], r["metric"]): r
                 for r in rows("main/significance.csv")}
    levels = {}
    for r in rows("analysis/mechanism_levels.csv"):
        key = r["model"], r["condition"], r["metric"]
        require(key not in levels and int(r["n"]) == 1000, key)
        levels[key] = r
        if key in scores:
            close(r["observed"], scores[key]["estimate"], key)
        close(float(r["observed"]) - float(r["mismatched"]), r["excess"], key)
    require(set(levels) == {(m,c,k) for m in MAIN for c in HISTORY for k in metrics}, "Probe levels")

    def delta(m, c, k, field):
        if c == "blur_gain - clear_gain":
            return delta(m, "related_blur - recent_blur", k, field) - delta(m, "related_clear - recent_clear", k, field)
        left, right = c.split(" - ")
        return float(levels[m,left,k][field]) - float(levels[m,right,k][field])

    for name, count in (("mechanism_tests", 378), ("radial_tests", 72)):
        seen = set()
        for r in rows("analysis/" + name + ".csv"):
            m, ref, c, k = r["model"], r.get("reference", ""), r["contrast"], r["metric"]
            key = m, ref, c, k
            require(key not in seen and int(r["family_size"]) == count and int(r["resamples"]) == 5000, key)
            seen.add(key)
            if name == "mechanism_tests":
                require((m,ref,c,"mse") in originals and k in metrics, key)
                for field in ("observed", "mismatched", "excess"):
                    est = delta(m,c,k,field) - (delta(ref,c,k,field) if ref else 0)
                    close(est, r[field], key)
                if key in originals:
                    close(r["observed"], originals[key]["estimate"], key)
                estimate = float(r["excess"])
            else:
                left, right = c.split(" - ")
                require(k in metrics[:4]+("central_pct", "radius_px") and m in MAIN, key)
                if k in metrics[:4]:
                    close(r["before"], scores[m,right,k]["estimate"], key)
                    close(r["after"], scores[m,left,k]["estimate"], key)
                estimate = float(r["estimate"])
                close(float(r["after"])-float(r["scaled"] or r["before"]), estimate, key)
            require(float(r["se"]) > 0 and 0 < float(r["p_raw"]) <= float(r["p_adj"]) <= 1, key)
            low, high = float(r["sim95_low"]), float(r["sim95_high"])
            close((low+high)/2, estimate, key)
            require((low>0 or high<0) == (float(r["p_adj"]) < .05), key)
        require(len(seen) == count, name)


def validate():
    main = metrics("main/metrics.csv", MAIN, "B", HISTORY)
    old = metrics("qwen_views/metrics.csv", OLD, "AB", VIEWS)
    r1 = metrics("appendix/round1_metrics.csv", ["deepseek", "astra"], "AB", ["recent", "related"])
    sub = metrics("appendix/matched_987.csv", MAIN, "B", HISTORY, n=987)
    require(sum(int(r["new"]) for r in main.values()) == 12514, "new")
    require(all(int(r["new"]) + int(r["reused"]) == 1000 for r in main.values()), "reuse")
    require(sum(int(r["changed_layout"]) for r in main.values()) == 13, "layout")
    diffs = check_ab("qwen_views/b_minus_a.csv", old)
    check_ab("appendix/round1_b_minus_a.csv", r1)
    check_contrasts(main, sub, old)
    check_analysis(main, old, sub, diffs)
    check_significance(main)
    check_mechanisms()
    return render(main, old, diffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", action="store_true", help="Print Markdown tables")
    args = parser.parse_args()
    tables = validate()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in tables:
        require(table in readme, "README table differs from CSV")
    report = (ROOT / "docs/significance.md").read_text(encoding="utf-8")
    for table in contrast_tables():
        require(table in report, "Comparison table differs from CSV")
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, filename = line.split("  ", 1)
        path = (ROOT / filename).resolve()
        require(ROOT in path.parents, filename)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, filename)
    if args.tables:
        print("\n\n".join((*tables, *contrast_tables())))
    print("OK: 15 main x 4 metrics, 216 main and 72 supplementary tests, 20 Qwen view, 8 first-round, 15 sensitivity rows. 409 previous analysis rows, 105 mechanism levels and 450 mechanism tests verified with tables and hashes.")

