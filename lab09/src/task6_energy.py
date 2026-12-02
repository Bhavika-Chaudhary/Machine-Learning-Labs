import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import (environment_markdown, fresh_model, get_config, load_model, load_test, load_train,
                    markdown_table, results_dir, save_environment, set_seed, write_csv)


def run_tracked(name, fn, cfg, out):
    from codecarbon import OfflineEmissionsTracker

    tracker = OfflineEmissionsTracker(country_iso_code=cfg["energy"]["country"], project_name=name,
                                      output_dir=str(out), output_file="emissions.csv",
                                      measure_power_secs=1, log_level="error")
    tracker.start()
    start = time.perf_counter()
    work = fn()
    seconds = time.perf_counter() - start
    emissions_kg = tracker.stop()
    data = tracker.final_emissions_data

    def get(attr):
        value = getattr(data, attr, None)
        return float(value) if isinstance(value, (int, float)) else value

    return {
        "run": name,
        "duration_s": seconds,
        "work": work,
        "energy_kwh": get("energy_consumed"),
        "cpu_energy_kwh": get("cpu_energy"),
        "ram_energy_kwh": get("ram_energy"),
        "cpu_power_w": get("cpu_power"),
        "ram_power_w": get("ram_power"),
        "emissions_kg_co2eq": float(emissions_kg) if emissions_kg is not None else get("emissions"),
        "country": get("country_name"),
        "cpu_model_seen_by_codecarbon": get("cpu_model"),
        "tracking_mode": get("tracking_mode"),
    }


def main():
    cfg = get_config("Lab 9 Task 6: energy and carbon")
    out = results_dir("task6_energy")
    env = save_environment(out)
    e = cfg["energy"]

    set_seed(cfg["seed"])
    train_set = load_train(cfg)
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(train_set, batch_size=e["train_batch_size"], shuffle=True, generator=generator)
    model = fresh_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    def train():
        model.train()
        images = 0
        for _ in range(e["train_epochs"]):
            for x, y in train_loader:
                optimizer.zero_grad()
                F.cross_entropy(model(x), y).backward()
                optimizer.step()
                images += y.size(0)
        return images

    trained_model, _ = load_model(cfg)
    test_loader = DataLoader(load_test(cfg), batch_size=256, shuffle=False)

    @torch.inference_mode()
    def infer():
        trained_model.eval()
        images = 0
        for _ in range(e["inference_passes"]):
            for x, _ in test_loader:
                trained_model(x)
                images += x.size(0)
        return images

    rows = [run_tracked("training", train, cfg, out), run_tracked("inference", infer, cfg, out)]
    rows[0]["work"] = f"{rows[0]['work']:,} training images ({e['train_epochs']} epoch, batch {e['train_batch_size']})"
    n_inf = rows[1]["work"]
    rows[1]["work"] = f"{n_inf:,} test images ({e['inference_passes']} passes, batch 256)"

    train_kwh = rows[0]["energy_kwh"]
    infer_kwh_per_image = rows[1]["energy_kwh"] / n_inf
    derived = {
        "inference_wh_per_1000_images": infer_kwh_per_image * 1000 * 1000,
        "training_g_co2eq": rows[0]["emissions_kg_co2eq"] * 1000,
        "inference_mg_co2eq_per_1000_images": rows[1]["emissions_kg_co2eq"] / n_inf * 1000 * 1e6,
        "images_inferred_for_energy_of_one_training_epoch": train_kwh / infer_kwh_per_image,
        "grid_intensity_g_per_kwh": rows[0]["emissions_kg_co2eq"] / train_kwh * 1000,
    }

    write_csv(rows, out / "energy.csv")
    write_csv([derived], out / "energy_derived.csv")
    summary = ("## Task 6 - Energy and carbon (CodeCarbon)\n\n" + environment_markdown(env)
               + markdown_table(rows) + "\n### Derived\n\n" + markdown_table([derived]))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
