import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (build_data, evaluate, get_config, load_lab7_model, markdown_table, results_dir, set_seed,
                    write_csv)


def quantize_symmetric(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        max_abs = w.abs().flatten(1).max(dim=1).values.clamp(min=1e-12)
        scale = (max_abs / qmax).view(-1, *([1] * (w.dim() - 1)))
    else:
        scale = w.abs().max().clamp(min=1e-12) / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q.to(torch.int8), scale, q * scale


def main():
    cfg = get_config("Lab 8 Task 1: manual quantization")
    out = results_dir("task1_manual_quant")
    set_seed(cfg["seed"])
    _, test_loader = build_data(cfg)
    model = load_lab7_model(cfg, "baseline")
    params = dict(model.named_parameters())
    fp32_acc = evaluate(model, test_loader)

    rows = []
    for tensor_name in cfg["manual_quant"]["tensors"]:
        w = params[tensor_name].detach().clone()
        signal = w.pow(2).mean().item()
        for bits in cfg["manual_quant"]["bits"]:
            for per_channel in (False, True):
                q, scale, w_hat = quantize_symmetric(w, bits, per_channel)
                error = w - w_hat
                mse = error.pow(2).mean().item()
                quant_model = copy.deepcopy(model)
                with torch.no_grad():
                    dict(quant_model.named_parameters())[tensor_name].copy_(w_hat)
                n_scales = scale.numel()
                rows.append({
                    "tensor": tensor_name,
                    "shape": "x".join(str(s) for s in w.shape),
                    "bits": bits,
                    "scaling": "per-channel" if per_channel else "per-tensor",
                    "levels_used": int(torch.unique(q).numel()),
                    "scale_example": float(scale.flatten()[0]),
                    "mse": mse,
                    "max_abs_error": error.abs().max().item(),
                    "sqnr_db": 10 * torch.log10(torch.tensor(signal / mse)).item() if mse > 0 else float("inf"),
                    "storage_kb": (w.numel() * bits + n_scales * 32) / 8 / 1024,
                    "fp32_storage_kb": w.numel() * 4 / 1024,
                    "test_acc_with_tensor_quantized": evaluate(quant_model, test_loader),
                })
                print(f"{tensor_name} {bits}-bit {rows[-1]['scaling']}: MSE {mse:.3e}, "
                      f"acc {rows[-1]['test_acc_with_tensor_quantized']:.4f}")

    w = params["fc1.weight"].detach()
    q8, scale8, w8 = quantize_symmetric(w, 8, False)
    check = {
        "tensor": "fc1.weight",
        "max_abs_w": w.abs().max().item(),
        "scale = max_abs_w / 127": scale8.item(),
        "int8_min": int(q8.min()),
        "int8_max": int(q8.max()),
        "first_weight": w.flatten()[0].item(),
        "first_weight_int8": int(q8.flatten()[0]),
        "first_weight_restored": w8.flatten()[0].item(),
    }

    write_csv(rows, out / "manual_quant.csv")
    write_csv([check], out / "int8_example.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for tensor_name, color in zip(cfg["manual_quant"]["tensors"], ["#4C72B0", "#C44E52"]):
        for scaling, style in (("per-tensor", "o-"), ("per-channel", "s--")):
            sub = [r for r in rows if r["tensor"] == tensor_name and r["scaling"] == scaling]
            bits = [r["bits"] for r in sub]
            axes[0].plot(bits, [r["mse"] for r in sub], style, color=color, label=f"{tensor_name}, {scaling}")
            axes[1].plot(bits, [r["test_acc_with_tensor_quantized"] for r in sub], style, color=color,
                         label=f"{tensor_name}, {scaling}")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("MSE (log scale)")
    axes[0].set_title("Reconstruction error")
    axes[1].axhline(fp32_acc, color="gray", linestyle=":", label="FP32 model")
    axes[1].set_ylabel("Test accuracy")
    axes[1].set_title("Accuracy with only this tensor quantized")
    for ax in axes[:2]:
        ax.set_xlabel("Bits")
        ax.set_xticks(cfg["manual_quant"]["bits"])
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    sample = w.flatten()
    axes[2].hist(sample.numpy(), bins=200, color="#999999")
    _, scale4, _ = quantize_symmetric(w, 4, False)
    for level in range(-7, 8):
        axes[2].axvline(level * scale4.item(), color="#C44E52", linewidth=0.8)
    axes[2].set_yscale("log")
    axes[2].set_title("fc1 weights and the 15 per-tensor 4-bit levels")
    axes[2].set_xlabel("Weight value")
    fig.tight_layout()
    fig.savefig(out / "manual_quant.png", dpi=150)
    plt.close(fig)

    columns = ["tensor", "bits", "scaling", "levels_used", "mse", "max_abs_error", "sqnr_db", "storage_kb",
               "test_acc_with_tensor_quantized"]
    summary = (f"## Task 1 - Manual quantization\n\nFP32 test accuracy: {fp32_acc:.4f}\n\n"
               + markdown_table(rows, columns) + "\n### int8 example\n\n" + markdown_table([check]))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
