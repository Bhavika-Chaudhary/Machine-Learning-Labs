# Lab 3: Architectures and Their Costs

## 1. Objective

The objective of this lab was to implement and compare a Multi-Layer Perceptron (MLP), a Convolutional Neural Network (CNN), and a Transformer-based attention model using PyTorch. The comparison considers parameter count, computational cost, inference latency, test accuracy, and training time.

## 2. Dataset and experimental setup

Fashion-MNIST was used for image classification. Each grayscale image has a resolution of 28 × 28 pixels and belongs to one of ten clothing categories.

The official training dataset was split into 55,000 training examples and 5,000 validation examples. The official test set contains 10,000 examples.

Images were converted to tensors and normalized using a mean of 0.2860 and a standard deviation of 0.3530. The batch size was 128.

All models were trained for five epochs using Adam with a learning rate of 0.001. Experiments were conducted on the CPU using PyTorch.

## 3. Architectures

### 3.1 MLP

The MLP flattens each 28 × 28 image into a vector of 784 features. It uses fully connected layers of sizes 784 → 256 → 128 → 10, with ReLU activations between the hidden layers.

### 3.2 CNN

The CNN uses two convolutional layers. The first maps one input channel to 16 channels, and the second maps 16 channels to 32 channels. Each convolution is followed by ReLU and 2 × 2 max pooling. The resulting 32 × 7 × 7 representation is flattened and passed to a 10-class linear classifier.

### 3.3 Attention model

The image is divided into sixteen non-overlapping 7 × 7 patches. Each patch is projected from 49 pixel values into a 64-dimensional embedding. Two Transformer encoder layers use four attention heads and a feed-forward dimension of 128. Mean pooling combines the patch representations, and a final linear layer produces ten class scores.

## 4. Parameter count and computational cost

| Model | Parameters | Hand-calculated FLOPs per image | THOP-reported operations |
|---|---:|---:|---:|
| MLP | 235,146 | 469,504 | 234,752 |
| CNN | 20,490 | 2,063,488 | 1,031,744 |
| Attention | 70,794 | 2,329,856 | 50,816 |

For linear layers, the main FLOP estimate uses 2 × input features × output features. For convolutional layers, it uses 2 × kernel height × kernel width × input channels × output channels × output height × output width.

For the MLP and CNN, twice the THOP operation count matches the hand-calculated estimate under the multiply-accumulate convention used here.

The attention model has a substantial discrepancy. THOP does not fully count all Transformer operations in this implementation, so its reported operation count should not be interpreted as the complete computational cost. The hand calculation includes patch projection, QKV projections, attention score and value products, output projections, feed-forward layers, and the final classifier. It excludes normalization and activation overhead.

The prescribed architectures do not fall within the stated target of 100,000–150,000 parameters: the MLP has 235,146 parameters, the CNN has 20,490, and the attention model has 70,794. The implementations were kept consistent with the specified layer configurations, and the actual parameter counts are reported transparently.

## 5. Inference latency

Median CPU inference latency was measured after warm-up, using 100 timed runs for batch size 1 and 20 timed runs for batch size 128.

| Model | Batch 1 latency (ms) | Batch 128 latency (ms) |
|---|---:|---:|
| MLP | 0.3161 | 0.7899 |
| CNN | 0.3952 | 7.5705 |
| Attention | 1.6483 | 5.8675 |

In this run, the MLP had the lowest measured latency at both batch sizes. The CNN was slightly slower for a single image but had a higher batch-128 latency than the other models. The attention model had the highest single-image latency, reflecting the overhead of its Transformer operations.

These measurements depend on the CPU, software versions, and runtime conditions, and should not be generalized to all hardware.

## 6. Training results

| Model | Best validation accuracy | Test accuracy | Training time (s) |
|---|---:|---:|---:|
| MLP | 88.14% | 87.83% | 95.8 |
| CNN | 89.04% | 89.08% | 81.5 |
| Attention | 84.66% | 84.28% | 313.9 |

The CNN achieved the highest test accuracy at 89.08%, followed by the MLP at 87.83% and the attention model at 84.28%.

The CNN also had the shortest measured training time. The attention model took the longest to train, approximately 313.9 seconds. These results reflect the specified five-epoch training protocol and do not establish the maximum performance each architecture could achieve with longer training or hyperparameter tuning.

## 7. Accuracy and cost trade-offs

The accuracy-versus-parameter plot compares classification performance with model size. The CNN achieved the highest accuracy despite having the fewest parameters. The MLP used substantially more parameters but achieved lower test accuracy in this experiment. The attention model fell between the other models in parameter count but had the lowest accuracy.

The accuracy-versus-latency plot compares test accuracy with single-image inference latency. The MLP was the fastest model for batch size 1, while the CNN achieved the highest accuracy with a small increase in single-image latency. The attention model was slower for single-image inference and less accurate after five epochs.

The CNN therefore offered the best overall balance of accuracy, parameter count, and training time in these experiments. The MLP may still be attractive when simple fully connected operations and low single-image latency are priorities. The attention model's cost and performance should be reconsidered in light of its training configuration and the limitations of the THOP estimate.

The lab's access-pattern considerations also matter: convolution exploits local spatial structure and weight sharing, whereas an MLP processes a flattened vector and attention explicitly relates image patches to one another.

## 8. Conclusion

The three architectures were implemented, profiled, and trained on Fashion-MNIST. The experiment demonstrates that model size alone does not determine accuracy or latency. Under the tested configuration, the CNN was the most cost-effective choice because it achieved the highest test accuracy with the fewest parameters and the shortest training time.

The FLOP comparison also illustrates why profiling tools must be interpreted carefully. THOP's estimates agreed with the manual calculations for the MLP and CNN under the chosen convention, but substantially undercounted the Transformer-based attention model.

## 9. Generated evidence

The results directory contains the profiling and training CSV files, the comparison table, the two accuracy trade-off plots, and the saved model checkpoints. These artifacts provide the measurements supporting the conclusions in this report.
