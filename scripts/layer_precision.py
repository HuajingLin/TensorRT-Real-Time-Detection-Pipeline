"""Summarize which precision every layer of a TensorRT engine runs in.

Usage: python scripts/layer_precision.py layers_fp16.json [layers_int8.json ...]
(JSON files come from: ./build/inspect_engine model.engine layers.json)

For each engine prints: number of layers, layers per output precision, the
reformat layers TensorRT inserted (precision/layout conversions), and the
first/last few layers so you can see where FP32 <-> FP16/INT8 conversion happens.
"""
import json
import sys
from collections import Counter


def precision_of(fmt: str) -> str:
    f = fmt.lower()
    if "int8" in f:
        return "INT8"
    if "fp16" in f or "half" in f:
        return "FP16"
    if "fp32" in f or "float" in f:
        return "FP32"
    if "int32" in f or "int64" in f or "bool" in f:
        return "INT"
    return "?"


def output_format(layer: dict) -> str:
    outs = layer.get("Outputs") or []
    if not outs:
        return ""
    o = outs[0]
    for k, v in o.items():  # key is "Format/Datatype" in TRT 10; match loosely
        if "format" in k.lower() or "datatype" in k.lower():
            return str(v)
    return ""


for path in sys.argv[1:]:
    info = json.load(open(path))
    layers = info.get("Layers", info if isinstance(info, list) else [])
    if layers and isinstance(layers[0], str):
        print(f"{path}: only layer names available (engine not built with detailed verbosity)")
        continue
    precs = [precision_of(output_format(l)) for l in layers]
    reformats = [l for l in layers if "reformat" in str(l.get("LayerType", "")).lower()
                 or "reformat" in str(l.get("Name", "")).lower()]
    print(f"\n=== {path}: {len(layers)} layers ===")
    print("output precision per layer:", dict(Counter(precs)))
    print(f"reformat (conversion) layers: {len(reformats)}")
    show = layers[:3] + [None] + layers[-3:] if len(layers) > 6 else layers
    for l in show:
        if l is None:
            print("  ...")
            continue
        name = str(l.get("Name", ""))[:70]
        print(f"  {precision_of(output_format(l)):<5} {str(l.get('LayerType', '')):<14} {name}")
