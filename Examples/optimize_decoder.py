# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools==9.0", "numpy==2.3.5"]
# ///
"""Build the six local 48 kHz graphs from AILogDev v0.1.0. See Docs/Models/Setup.md."""

import argparse
import ast
import hashlib
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import coremltools as ct
import numpy as np
from coremltools.converters.mil.mil import Builder as mb, types

# Compiled MIL is version-specific. Only read these known layouts and offsets.
# The two Stage 2 graphs share the w128 weight blob in the original snapshot.
SOURCES = {
    1: ("decoder-stage1", "18ce5dd37048db9013db6fa787fad900f4665a220c7aee9390d0ee97b1f9e2ec"),
    2: ("decoder_stage_2_2d_fixed_w128", "28caeccc8b2b22219d61911b9cf21d23ad15fba18648337a67d84158f34dfe08"),
    3: ("decoder_stage_3_2d_fixed_w1536", "6500ee71912576f99da7aa5851542e0c34c90223ac3ea0c48fc08d9c1098c5cd"),
}


def constant(decl, expr, weights):
    if "BLOBFILE" in expr:
        offset = int(re.search(r"offset = .*?\((\d+)\)", expr)[1]) + 64
        shape = ast.literal_eval(re.search(r"\[.*?\]", decl)[0])
        return np.fromfile(weights, "<f2", count=np.prod(shape), offset=offset).reshape(shape)
    value = expr.split("val = ")[1].split("(")[1].split(")")[0]
    if decl.startswith(("fp16", "tensor<fp16")):
        if value.startswith("["):
            return np.array([float.fromhex(value[1:-1])], dtype=np.float16)
        return np.float16(float.fromhex(value))
    return ast.literal_eval(value)


def polyphase(x, weight, bias, width):
    # Kernel length = 2 * stride. Compute both taps per phase, interleave
    # the phases, then crop the original symmetric transposed-convolution pad.
    channels, outputs, _, kernel = weight.shape
    stride = kernel // 2
    phases = weight.reshape(channels, outputs, 2, stride).transpose(1, 3, 0, 2)
    taps = phases[..., ::-1].copy().reshape(outputs * stride, channels, 1, 2)
    y = mb.conv(x=x, weight=taps, bias=bias.repeat(stride), pad_type="custom", pad=[0, 0, 1, 1])
    y = mb.reshape(x=y, shape=[1, outputs, stride, width + 1])
    y = mb.transpose(x=y, perm=[0, 1, 3, 2])
    y = mb.reshape(x=y, shape=[1, outputs, 1, (width + 1) * stride])
    pad = stride // 2
    return mb.slice_by_index(x=y, begin=[0, 0, 0, pad], end=[1, outputs, 1, width * stride + pad])


def build(root, stage, width, package):
    name, digest = SOURCES[stage]
    graph = root / (name + ".mlmodelc")
    mil = (graph / "model.mil").read_bytes()
    if hashlib.sha256(mil).hexdigest() != digest:
        raise ValueError(f"Unsupported {name} layout. Use the v0.1.0 snapshot.")
    # The first function contains the shared parameters. Re-infer shapes for each window.
    body = mil.decode().split("    func ")[1].split("} ->")[0].splitlines()[1:]
    shape = (1, 3072 >> stage, 1, width)

    @mb.program(input_specs=[mb.TensorSpec(shape=shape, dtype=types.fp16)], opset_version=ct.target.iOS17)
    def net(stage_input):
        values = {"stage_input": stage_input}
        for line in body:
            if " = " not in line:
                continue
            decl, expr = line.strip().split(" = ", 1)
            key = decl.split()[-1]
            op = expr.split("(")[0]
            if op == "const":
                values[key] = constant(decl, expr, graph / "weights/weight.bin")
                continue
            args = {k: values[v] for k, v in re.findall(r"(\w+) = (\w+)", expr.split(")[name")[0])}
            if op == "conv_transpose":
                args.pop("output_shape", None)
                if stage < 3:
                    values[key] = polyphase(args["x"], args["weight"], args["bias"], width)
                    continue
            values[key] = getattr(mb, op)(**args, name=key)
        return values["stage_output"]

    model = ct.convert(net, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17,
                       skip_model_load=True)
    model.save(str(package))


def optimize(root, destination):
    if (root / "fp16/decoder_stage_0.mlmodelc").is_dir():
        root = root / "fp16"
    if destination.exists() or destination.is_relative_to(root):
        raise ValueError("Choose a new output directory outside the input folder.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        out = work / "graphs"
        out.mkdir()
        for graph in ["decoder_stage_0", SOURCES[3][0]]:
            folder = graph + ".mlmodelc"
            shutil.copytree(root / folder, out / folder)
        functions = ct.utils.MultiFunctionDescriptor()
        for width in (13, 24, 64):
            package = work / f"f{width}.mlpackage"
            build(root, 1, width, package)
            functions.add_function(str(package), src_function_name="main", target_function_name=f"f{width}")
        functions.default_function_name = "f64"
        first = work / "decoder-stage1.mlpackage"
        ct.utils.save_multifunction(functions, str(first))
        packages = [first]
        for stage, width in [(2, 128), (2, 768), (3, 576)]:
            package = work / f"decoder_stage_{stage}_2d_fixed_w{width}.mlpackage"
            build(root, stage, width, package)
            packages.append(package)
        for package in packages:
            subprocess.run(["xcrun", "coremlcompiler", "compile", package, out], check=True)
        out.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    optimize(args.input.resolve(), args.output.resolve())
