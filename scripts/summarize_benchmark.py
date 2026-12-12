"""Summarize a scripts/benchmark_matrix.sh output directory as a Markdown table."""

import csv
import json
import re
import sys
from pathlib import Path


def mem_mib(text: str) -> float:
    value, unit = re.match(r"([\d.]+)\s*([KMG]i?B)", text.split("/")[0].strip()).groups()
    return float(value) * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "kB": 1 / 1000, "MB": 1, "GB": 1000}[unit]


def docker_stats(path: Path) -> dict:
    out: dict = {}
    with open(path) as f:
        for row in csv.DictReader(f, fieldnames=["ts", "container", "cpu", "mem"]):
            if row["ts"] == "ts":
                continue
            name = "showdown" if "showdown" in row["container"] else "agent"
            cpu = float(row["cpu"].rstrip("%"))
            d = out.setdefault(name, {"cpu": [], "mem": []})
            d["cpu"].append(cpu)
            d["mem"].append(mem_mib(row["mem"]))
    return {
        k: {
            "cpu_mean": sum(v["cpu"]) / len(v["cpu"]),
            "cpu_max": max(v["cpu"]),
            "mem_max_mib": max(v["mem"]),
        }
        for k, v in out.items()
        if v["cpu"]
    }


def main(directory: str) -> None:
    d = Path(directory)
    rows = []
    for f in sorted(d.glob("benchmark_c*.json"), key=lambda p: int(p.stem.split("_c")[1])):
        b = json.loads(f.read_text())["benchmarks"][0]
        level = int(f.stem.split("_c")[1])
        ds = docker_stats(d / f"docker_stats_c{level}.csv")
        rows.append((b, ds))
    print("| conc. | ok | failed | invalid | mean turns | mean battle ms | mean decision ms "
          "| battles/s | turns/s | host CPU% mean/max | showdown CPU% mean/max | agent CPU% mean/max "
          "| showdown mem max MiB | agent RSS max MiB |")
    print("|" + "---|" * 14)
    for b, ds in rows:
        nan = {"mean": float("nan"), "max": float("nan")}
        r = {k: b["resources"].get(k, nan) for k in ("system_cpu_percent", "agent_rss_mb")}
        sd, ag = ds.get("showdown", {}), ds.get("agent", {})
        print(
            f"| {b['concurrency']} | {b['battles_ok']} | {b['battles_failed']} | "
            f"{b['invalid_action_total']} | {b['mean_turns']:.2f} | {b['mean_duration_ms']:.1f} | "
            f"{b['mean_decision_time_ms']:.4f} | {b['battles_per_s']:.2f} | {b['turns_per_s']:.1f} | "
            f"{r['system_cpu_percent']['mean']:.1f}/{r['system_cpu_percent']['max']:.1f} | "
            f"{sd.get('cpu_mean', float('nan')):.1f}/{sd.get('cpu_max', float('nan')):.1f} | "
            f"{ag.get('cpu_mean', float('nan')):.1f}/{ag.get('cpu_max', float('nan')):.1f} | "
            f"{sd.get('mem_max_mib', float('nan')):.0f} | {r['agent_rss_mb']['max']:.0f} |"
        )


if __name__ == "__main__":
    main(sys.argv[1])
