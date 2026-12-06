"""Generate end-to-end fixed-point reference vectors for the FPGA network."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.fixed_point.inference import fixed_forward, quantize

DIMENSIONS = [256, 128, 64, 10]
BITS = 12
FRACTIONAL_BITS = 6
ACCUMULATOR_BITS = 32


def write_values(handle, values):
    for value in np.asarray(values).reshape(-1):
        handle.write(f"{int(value)}\n")


def main():
    source = ROOT / "site_assets/network-view.json"
    data = json.loads(source.read_text())

    if data["config"]["dimensions"] != DIMENSIONS:
        raise ValueError("Unexpected network architecture")

    snapshots = [
        item for item in data["snapshots"]
        if item["epoch"] == 1000
    ]

    if len(snapshots) != 1:
        raise ValueError("Expected one epoch-1000 checkpoint")

    snapshot = snapshots[0]

    weights = [
        np.asarray(value, dtype=np.float64)
        for value in snapshot["weights"]
    ]
    biases = [
        np.asarray(value, dtype=np.float64)
        for value in snapshot["biases"]
    ]

    for index in range(3):
        expected_shape = (DIMENSIONS[index], DIMENSIONS[index + 1])
        if weights[index].shape != expected_shape:
            raise ValueError(f"Unexpected weight shape in layer {index + 1}")
        if biases[index].shape != (DIMENSIONS[index + 1],):
            raise ValueError(f"Unexpected bias shape in layer {index + 1}")

    samples = data["samples"]
    inputs = np.asarray(
        [sample["pixels"] for sample in samples],
        dtype=np.float64,
    )

    if inputs.shape != (len(samples), DIMENSIONS[0]):
        raise ValueError("Unexpected validation input shape")

    integer_weights = []
    integer_biases = []
    weight_clips = []
    bias_clips = []

    for weight, bias in zip(weights, biases):
        q_weight, w_clips = quantize(weight, BITS, FRACTIONAL_BITS)
        q_bias, b_clips = quantize(
            bias, ACCUMULATOR_BITS, 2 * FRACTIONAL_BITS
        )
        integer_weights.append(q_weight)
        integer_biases.append(q_bias)
        weight_clips.append(w_clips)
        bias_clips.append(b_clips)

    integer_inputs, input_clips = quantize(
        inputs, BITS, FRACTIONAL_BITS
    )

    output = ROOT / "build/sim/full-network-model-vectors.txt"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w") as handle:
        handle.write(
            f"{len(samples)} {' '.join(map(str, DIMENSIONS))}\n"
        )

        # Store all trained parameters in row-major order.
        for weight in integer_weights:
            write_values(handle, weight)

        for bias in integer_biases:
            write_values(handle, bias)

        # Each sample contains its input, all intermediate activations,
        # final logits, and both saturation flags for each layer.
        for sample_index in range(len(samples)):
            reference = fixed_forward(
                inputs[sample_index:sample_index + 1],
                weights,
                biases,
                bits=BITS,
                fractional_bits=FRACTIONAL_BITS,
                accumulator_bits=ACCUMULATOR_BITS,
            )

            write_values(handle, integer_inputs[sample_index])

            for layer_index in range(3):
                write_values(
                    handle,
                    reference["activations"][layer_index + 1][0],
                )

                statistics = reference["layers"][layer_index]

                handle.write(
                    f"{int(statistics['accumulator_saturations'] > 0)}\n"
                )
                handle.write(
                    f"{int(statistics['activation_saturations'] > 0)}\n"
                )

    print("Full-network model vectors generated")
    print(f"Architecture: {' -> '.join(map(str, DIMENSIONS))}")
    print(f"Validation samples: {len(samples)}")
    print(f"Weight quantization clips: {weight_clips}")
    print(f"Bias quantization clips: {bias_clips}")
    print(f"Input quantization clips: {input_clips}")
    print("Reference: full-network Python fixed-point inference, Q6/Q12")
    print(f"Saved: {output.relative_to(ROOT)}")
    print(f"File size: {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
