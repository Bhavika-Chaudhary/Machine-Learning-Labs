# Crochet Stitch Classifier – ML Lab Project Proposal

**Title:** Pocket Stitch Guide – On-Device Crochet Stitch Recognition with Texture Pretraining and Quantization

**Student:** Bhavika Chaudhary · **ID:** 73586 · **Course:** Machine Learning Systems Lab

## Problem

Beginner crocheters often cannot tell which stitch they made, or whether it matches the pattern (e.g. single vs. double crochet). A phone app that names the stitch from a camera photo would give instant feedback, and should also say when the fabric is not crochet at all. It must work offline and react in real time, so the model must be small and fast.

## Dataset

The project combines a **self-collected crochet dataset** with the public **DTD (Describable Textures Dataset)**, giving **6 classes**: single crochet (sc), half double crochet (hdc), double crochet (dc), treble crochet (tr), granny square cluster, and **other textile** (not crochet).

- **Own crochet photos (≈700):** 4 swatches per stitch (10×10 cm), each in a different yarn color and thickness, so the model learns stitch shape and not color. Each swatch is filmed under varied angle, light and background, and ≈35 frames are extracted per video.
- **DTD (`dtd` in TensorFlow Datasets):** ≈5,600 images in 47 texture classes (e.g. knitted, woven, lacelike, braided). Used for texture pretraining and for part of the "other textile" class.
- **"Other textile" class (≈140):** half DTD textile images, half own photos of non-crochet fabrics (sweaters, towels, denim). Mixing sources stops the model from learning "phone photo vs. internet photo" instead of "crochet vs. not crochet" (shortcut learning).
- **Preprocessing and augmentation:** resize to 224×224, scale pixels for MobileNetV2; rotation, flips, zoom, brightness, contrast and hue shifts on training data only.
- **Split by swatch, not by photo:** per stitch, 2 swatches train, 1 validation, 1 test; own fabric items are split the same way. Photos of one swatch never appear in two splits, so the test measures recognition of *new* crochet work.

## Model

**MobileNetV2 with two-step transfer learning** in TensorFlow/Keras: ImageNet → DTD textures → crochet stitches. The pretrained base is first fine-tuned on DTD so it learns fabric and pattern features, then a new 6-class head is trained on the crochet data and the top layers are fine-tuned with a low learning rate.

Two versions are compared to test whether texture pretraining helps a small dataset: **Version A** (ImageNet → crochet) and **Version B** (ImageNet → DTD → crochet). The better one becomes the baseline for optimization.

## Success metrics

- **Test accuracy ≥ 85%** on held-out swatches (lower than for public datasets: hdc and dc look very similar and the dataset is small).
- **Macro-F1 ≥ 0.83**, plus a **confusion matrix** showing which stitches get mixed up.
- **"Other textile" recall ≥ 85%**, so non-crochet fabric is rarely labeled as a stitch.
- **Transfer comparison:** accuracy and macro-F1 of Version A vs. Version B.
- **Accuracy drop ≤ 2 percentage points** after optimization; both deployment constraints met.

## Deployment constraints

| Constraint | Limit | How it is measured |
| --- | --- | --- |
| Latency | ≤ 50 ms per image | TFLite interpreter, batch size 1, single CPU thread (to mimic a phone), median and 95th percentile over 500 runs after 20 warm-up runs |
| Model size | ≤ 5 MB | Size of the final `.tflite` file on disk |

The float32 MobileNetV2 is about 9 MB, so the baseline does **not** meet the size limit. Optimization is required.

## Planned optimization

The main technique is **quantization**, with **pruning** as a smaller extra experiment.

1. **Baseline:** the better of Version A/B as a float32 Keras model; record accuracy, macro-F1, size and latency.
2. **Dynamic-range quantization:** weights stored as INT8 when converting to TFLite.
3. **Full INT8 quantization:** weights and activations INT8, calibrated with about 100 training images.
4. **Extra – pruning + INT8:** prune 50% of weights with the TensorFlow Model Optimization Toolkit, fine-tune, then apply full INT8 quantization.

All versions are compared in one results table and an accuracy vs. model size chart.

## Expected results and limitations

Full INT8 quantization should shrink the model about 4× (roughly 9 MB to 2.5 MB), keep latency well under 50 ms, and lose at most 1–2 points of accuracy. Version B is expected to beat Version A, most clearly on the hard hdc vs. dc pair.

**Limitations:** all swatches are made by one person, so tension and yarn choice vary less than in real use; DTD images differ in style from phone photos (domain shift); the test set is small, so results carry noticeable uncertainty. The dataset is documented (classes, yarns, sources, photo conditions) so these limits are visible.

**Course concepts covered:** edge deployment (ML Systems), data collection, combining datasets, domain shift and leakage-free splitting (Data Engineering), multi-step transfer learning (DNN Architectures, AI Training), Keras to TFLite conversion (AI Frameworks), quantization and pruning (Model Optimizations), latency and size measurement (Benchmarking AI), and dataset documentation (Responsible AI).