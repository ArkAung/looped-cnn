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

    int_p = d / "act1_internals.json"
    if int_p.exists():
        ai = json.loads(int_p.read_text())
        print(
            f"\n=== Act 1 Internals ({ai['status']}, {ai['hardware']}, {ai['epochs']} ep, "
            f"{int_p.stat().st_size/1024:.1f} KB) ==="
        )
        print(f"  microscope images: {len(ai.get('microscopeMeta', []))}")
        print(f"  cnn filters: {len(ai.get('filters', {}).get('cnnLoopDw5x5', []))} loop 5x5, {len(ai.get('filters', {}).get('cnnStemRgb', []))} stem 3x3")
        print(f"  vit filters: {len(ai.get('filters', {}).get('vitPatchRgb', []))} patch 8x8")
        for mid, sw in ai.get("loopingMore", {}).items():
            tr18 = sw.get("transitions_1_to_8", {})
            tr824 = sw.get("transitions_8_to_24", {})
            extra = ""
            if sw.get("stateNorm"):
                extra = (
                    f" | ||h||:{sw['stateNorm'][0]}->{sw['stateNorm'][7]}->{sw['stateNorm'][-1]}"
                    f" | ||dh||:{sw['absDelta'][0]}->{sw['absDelta'][7]}->{sw['absDelta'][-1]}"
                )
            if sw.get("effectiveX0Share"):
                extra += f" | x0%:{sw['effectiveX0Share'][0]*100:.1f}->{sw['effectiveX0Share'][7]*100:.1f}->{sw['effectiveX0Share'][-1]*100:.1f}"
            print(
                f"  [{mid:20s}] t=1:{sw['accuracy'][0]*100:.1f}% -> t=8:{sw['accuracy'][7]*100:.1f}% -> "
                f"t={sw['steps'][-1]}:{sw['accuracy'][-1]*100:.1f}% | "
                f"1->8 (+{tr18.get('wrongToRight',0)}/-{tr18.get('rightToWrong',0)}) | "
                f"8->{sw['steps'][-1]} (+{tr824.get('wrongToRight',0)}/-{tr824.get('rightToWrong',0)}){extra}"
            )
        if ai.get("onnxParity"):
            print(f"  Act 1 ONNX parity: {ai['onnxParity']} | sizesKB={ai.get('onnxSizesKB')}")

    cmp_p = d / "act1_compare.json"
    if cmp_p.exists():
        cm = json.loads(cmp_p.read_text())
        print(f"\n=== Act 1 Compare ({cm['status']}, {cm['hardware']}, {cm['epochs']} ep) ===")
        dl = cm["deepLayers"]
        print(f"  [iso_cnn_deep] params={dl['params']:,} best={dl['bestValAcc']*100:.2f}% | layers={list(dl['filtersByLayer'].keys())}")
        print(f"    per-layer acc: {[round(v*100,1) for v in dl['layerAccuracies']]}")
        st = cm["stabilizedSweep"]
        print(
            f"  [iso_cnn_looped_stabilized] params={st['params']:,} best={st['bestValAcc']*100:.2f}% | "
            f"t=1:{st['accuracy'][0]*100:.1f}% -> t=8:{st['accuracy'][7]*100:.1f}% -> t={st['steps'][-1]}:{st['accuracy'][-1]*100:.1f}% | "
            f"x0%:{st['effectiveX0Share'][0]*100:.1f}->{st['effectiveX0Share'][7]*100:.1f}->{st['effectiveX0Share'][-1]*100:.1f}"
        )

    onnx_dir = d / "onnx"
    if onnx_dir.exists():
        print("\n=== ONNX Files ===")
        for p in sorted(onnx_dir.glob("*.onnx")):
            print(f"  {p.name:30s} {p.stat().st_size/1024:8.1f} KB")


if __name__ == "__main__":
    main()
