#!/usr/bin/env python3
"""Inspect exported telemetry JSONs and ONNX files in site/public/data/."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    d = Path("site/public/data")
    meta_p = d / "meta.json"
    if meta_p.exists():
        print("=== meta.json ===")
        print(json.dumps(json.loads(meta_p.read_text()), indent=2))

    act1_p = d / "act1_benchmarks.json"
    if act1_p.exists():
        a1 = json.loads(act1_p.read_text())
        print(f"\n=== Act 1 Benchmarks ({a1['status']}, {a1['hardware']}, {a1['epochs']} ep) ===")
        print(f"{'Model':28s} {'Params':>10s} {'FLOPs':>9s} {'BestAcc':>9s} {'Time':>7s}")
        for m in a1["models"]:
            print(
                f"{m['id']:28s} {m['params']/1e6:9.2f}M {m['flops']/1e9:8.2f}G "
                f"{m['bestValAcc']*100:8.2f}% {m['trainSeconds']:6.0f}s"
            )

    abl_p = d / "act1_ablations.json"
    if abl_p.exists():
        ab = json.loads(abl_p.read_text())
        print(f"\n=== Act 1 Ablations ({ab['status']}, {ab['hardware']}, {ab['epochs']} ep) ===")
        print(f"{'Variant':28s} {'t=4':>7s} {'t=8':>7s} {'t=max':>7s} {'BestAcc':>9s}")
        for m in ab["ablations"]:
            accs = m["dynamics"]["stepAccuracies"]
            at = lambda k: accs[min(k - 1, len(accs) - 1)] * 100
            print(
                f"{m['id']:28s} {at(4):6.1f}% {at(8):6.1f}% {accs[-1]*100:6.1f}% {m['bestValAcc']*100:8.2f}%"
            )

    act2_p = d / "act2_mazes.json"
    if act2_p.exists():
        a2 = json.loads(act2_p.read_text())
        print(f"\n=== Act 2 Mazes ({a2['status']}, {a2['hardware']}, T_train={a2['trainSteps']}) ===")
        for m in a2["models"]:
            print(f"\n  [{m['id']}] params={m['params']:,} train={m['trainSeconds']:.0f}s")
            for sz_key, entry in m["ood"].items():
                summary = " | ".join(
                    f"T={r['steps']}:{r['exactAcc']*100:.1f}%(F1:{r['pathF1']*100:.1f}%)"
                    for r in entry["results"]
                )
                print(f"    {sz_key:6s} (len={entry['meanPathLen']:5.1f}): {summary}")

    onnx_dir = d / "onnx"
    if onnx_dir.exists():
        print("\n=== ONNX Files ===")
        for p in sorted(onnx_dir.glob("*.onnx")):
            print(f"  {p.name:30s} {p.stat().st_size/1024:8.1f} KB")


if __name__ == "__main__":
    main()
