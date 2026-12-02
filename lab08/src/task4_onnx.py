import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import (build_data, export_dir, get_config, load_lab7_model, markdown_table, median_ms, results_dir,
                    set_seed, torch_latency, write_csv)


def export(model, path, opset):
    torch.onnx.export(
        model,
        torch.randn(1, 1, 28, 28),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
    )
    onnx.checker.check_model(onnx.load(str(path)))


def ort_latency(session, cfg):
    lat = cfg["latency"]
    x1 = np.random.randn(1, 1, 28, 28).astype(np.float32)
    xb = np.random.randn(lat["batch_size"], 1, 28, 28).astype(np.float32)
    return {
        "ort_latency_b1_ms": median_ms(lambda: session.run(None, {"image": x1}), lat["single_repeats"], lat["warmup"]),
        "ort_latency_b128_ms": median_ms(lambda: session.run(None, {"image": xb}), lat["batch_repeats"],
                                         lat["warmup"]),
    }


@torch.no_grad()
def compare(model, session, loader, limit):
    max_diff = 0.0
    sum_diff = 0.0
    count = 0
    agree = 0
    correct_torch = 0
    correct_ort = 0
    checked = 0
    for x, y in loader:
        torch_out = model(x).numpy()
        ort_out = session.run(None, {"image": x.numpy()})[0]
        diff = np.abs(torch_out - ort_out)
        if checked < limit:
            max_diff = max(max_diff, float(diff.max()))
            sum_diff += float(diff.sum())
            count += diff.size
        checked += x.shape[0]
        agree += int((torch_out.argmax(1) == ort_out.argmax(1)).sum())
        correct_torch += int((torch_out.argmax(1) == y.numpy()).sum())
        correct_ort += int((ort_out.argmax(1) == y.numpy()).sum())
    return {
        "max_abs_diff": max_diff,
        "mean_abs_diff": sum_diff / count,
        "prediction_agreement": agree / checked,
        "torch_test_acc": correct_torch / checked,
        "ort_test_acc": correct_ort / checked,
    }


def main():
    cfg = get_config("Lab 8 Task 4: ONNX export")
    out = results_dir("task4_onnx")
    set_seed(cfg["seed"])
    _, test_loader = build_data(cfg)
    tolerance = cfg["onnx"]["tolerance"]

    rows = []
    for key in ("baseline", "pruned", "distilled"):
        model = load_lab7_model(cfg, key)
        path = export_dir() / f"{cfg['models'][key]}.onnx"
        export(model, path, cfg["onnx"]["opset"])
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        row = {"model": cfg["models"][key], "onnx_file_kb": path.stat().st_size / 1024}
        row.update(compare(model, session, test_loader, cfg["onnx"]["check_images"]))
        row["within_tolerance"] = row["max_abs_diff"] < tolerance
        row.update(torch_latency(model, cfg))
        row.update(ort_latency(session, cfg))
        rows.append(row)
        print(f"{row['model']}: max |diff| {row['max_abs_diff']:.2e} (< {tolerance}: {row['within_tolerance']}), "
              f"torch b1 {row['latency_b1_ms']:.3f} ms, ORT b1 {row['ort_latency_b1_ms']:.3f} ms")

    write_csv(rows, out / "onnx_results.csv")
    summary = (f"## Task 4 - ONNX export\n\nopset {cfg['onnx']['opset']}, onnxruntime {ort.__version__}, "
               f"tolerance {tolerance}, numerical check on the first {cfg['onnx']['check_images']} test images "
               f"(agreement and accuracy on all 10,000).\n\n" + markdown_table(rows))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
