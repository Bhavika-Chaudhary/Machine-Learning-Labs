import torch

from common import (build_data, describe, dynamic_quantize, get_config, load_lab7_model, markdown_table,
                    results_dir, set_backend, set_seed, write_csv)


def main():
    cfg = get_config("Lab 8 Task 2: dynamic quantization")
    out = results_dir("task2_dynamic")
    set_seed(cfg["seed"])
    backend = set_backend(cfg)
    print(f"Quantization backend: {backend}")
    _, test_loader = build_data(cfg)

    model = load_lab7_model(cfg, "baseline")
    quantized = dynamic_quantize(model)
    print(quantized)

    rows = [describe(model, "baseline_fp32", test_loader, cfg),
            describe(quantized, "baseline_dynamic_int8", test_loader, cfg)]
    for row in rows:
        row["backend"] = backend
    rows[1]["quantized_layers"] = "fc1, fc2 (nn.Linear)"
    rows[0]["quantized_layers"] = "none"

    base, quant = rows
    notes = (f"Backend: {backend}. Supported engines: {', '.join(torch.backends.quantized.supported_engines)}.\n\n"
             f"Accuracy change: {quant['test_acc'] - base['test_acc']:+.4f}. "
             f"Size: {base['size_kb']:.0f} KB -> {quant['size_kb']:.0f} KB "
             f"({base['size_kb'] / quant['size_kb']:.2f}x smaller). "
             f"Latency batch 1: {base['latency_b1_ms']:.3f} -> {quant['latency_b1_ms']:.3f} ms, "
             f"batch 128: {base['latency_b128_ms']:.2f} -> {quant['latency_b128_ms']:.2f} ms.\n")

    write_csv(rows, out / "dynamic_quant.csv")
    summary = "## Task 2 - Dynamic quantization\n\n" + markdown_table(rows) + "\n" + notes
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
