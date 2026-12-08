"""Hand-written economy schedules over econ7-fine (experiment 39, step 2a): schedule-<name>.tsv, static level policies.

Each schedule gives a target level per round band; the level moves one step per turn towards it (from x1 at the
start), as every level policy does. Rows cover every (turn, level), so the path never leaves the table.
"""
import json, os

NAMES = ["x0.67", "x0.8", "x0.9", "x1", "x1.1", "x1.25", "x1.5"]
IDX = {n: i for i, n in enumerate(NAMES)}
# name: (target in rounds 0-9, 10-19, 20-29), note
SCHEDULES = {
    "ramp":        (("x1.25", "x1", "x0.8"), "more economy early, less late"),
    "ramp-strong": (("x1.5", "x1", "x0.67"), "the same, stronger"),
    "ramp-mild":   (("x1.1", "x1", "x0.9"), "the same, milder"),
    "early-high":  (("x1.25", "x1", "x1"), "more economy early only"),
    "late-low":    (("x1", "x1", "x0.8"), "less economy late only"),
    "reverse":     (("x0.8", "x1", "x1.25"), "control: less early, more late"),
}
here = os.path.dirname(os.path.abspath(__file__))
for name, (bands, note) in SCHEDULES.items():
    meta = {"model": "greedy-full-probe-perf-r15-lean", "boost": 1, "actions": "econ7-fine", "levelKey": {"incomeBucket": 0},
            "note": f"experiment 39 schedule {name} ({note}): target {bands[0]} in rounds 0-9, {bands[1]} in 10-19, {bands[2]} in 20-29; one step per turn from x1"}
    with open(os.path.join(here, f"schedule-{name}.tsv"), "w") as f:
        f.write("# " + json.dumps(meta) + "\n")
        for turn in range(40):
            target = IDX[bands[min(turn // 10, 2)]]
            for level in range(len(NAMES)):
                f.write(f"{turn}\t{level}\t0\t0\t0\t0\t{target}\n")
    print(name)
