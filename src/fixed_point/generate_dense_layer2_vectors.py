
"""Generate full first-layer reference vectors for dense RTL simulation."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.fixed_point.inference import fixed_forward, quantize


INPUT_SIZE = 128
OUTPUT_SIZE = 64
BITS = 12
FRACTIONAL_BITS = 6
ACCUMULATOR_BITS = 32
SOURCE_INPUT_SIZE = 256


def write_values(handle, values):
    for value in np.asarray(values).reshape(-1):
        handle.write(f"{int(value)}\n")


def main():
    source = ROOT / "site_assets/network-view.json"
    data = json.loads(source.read_text())

    if data["config"]["dimensions"] != [256, 128, 64, 10]:
        raise ValueError("Unexpected network architecture")

    snapshots = [
        item for item in data["snapshots"]
        if item["epoch"] == 1000
    ]

    if len(snapshots) != 1:
        raise ValueError("Expected exactly one epoch-1000 checkpoint")

    snapshot = snapshots[0]

    weights = [
        np.asarray(value, dtype=np.float64)
        for value in snapshot["weights"]
    ]
    biases = [
        np.asarray(value, dtype=np.float64)
        for value in snapshot["biases"]
    ]

    if weights[1].shape != (INPUT_SIZE, OUTPUT_SIZE):
        raise ValueError("Unexpected first-layer weight shape")

    if biases[1].shape != (OUTPUT_SIZE,):
        raise ValueError("Unexpected first-layer bias shape")

    samples = data["samples"]

    if not samples:
        raise ValueError("No validation samples found")

    inputs = np.asarray(
        [sample["pixels"] for sample in samples],
        dtype=np.float64,
    )

    if inputs.shape != (len(samples), SOURCE_INPUT_SIZE):
        raise ValueError("Unexpected input shape")

    integer_inputs, input_clips = quantize(
        inputs, BITS, FRACTIONAL_BITS
    )

    integer_weights, weight_clips = quantize(
        weights[1], BITS, FRACTIONAL_BITS
    )

    integer_biases, bias_clips = quantize(
        biases[1], ACCUMULATOR_BITS, 2 * FRACTIONAL_BITS
    )

    output = ROOT / "build/sim/dense-layer2-model-vectors.txt"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w") as handle:
        handle.write(
            f"{len(samples)} {INPUT_SIZE} {OUTPUT_SIZE}\n"
        )

        # NumPy row-major ordering: input index, then output index.
        write_values(handle, integer_weights)
        write_values(handle, integer_biases)

        for sample_index in range(len(samples)):
            reference = fixed_forward(
                inputs[sample_index:sample_index + 1],
                weights,
                biases,
                bits=BITS,
                fractional_bits=FRACTIONAL_BITS,
                accumulator_bits=ACCUMULATOR_BITS,
            )

            expected = reference["activations"][2][0]
            statistics = reference["layers"][1]

            write_values(handle, reference["activations"][1][0])
            write_values(handle, expected)

            handle.write(
                f"{int(statistics['accumulator_saturations'] > 0)}\n"
            )
            handle.write(
                f"{int(statistics['activation_saturations'] > 0)}\n"
            )

    print("Second-layer model vectors generated")
    print(f"Architecture: {INPUT_SIZE} -> {OUTPUT_SIZE}")
    print(f"Validation samples: {len(samples)}")
    print(f"Weight quantization clips: {weight_clips}")
    print(f"Bias quantization clips: {bias_clips}")
    print(f"Input quantization clips: {input_clips}")
    print("Reference: Python fixed-point inference, Q6/Q12")
    print(f"Saved: {output.relative_to(ROOT)}")
    print(f"File size: {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
