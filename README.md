# Tracking memory during PyTorch training

I built a PyTorch training pipeline with automatic checkpointing, early stopping and learning rate scheduling. I tracked memory use and utilisation on two NVIDIA Tesla T4 GPUs after each epoch.

[View the project on my website](https://www.kshitijdesai.com/projects/pytorch-training)

## Approach

I used synthetic inputs and random labels to test how PyTorch DataParallel distributed work across two GPUs. I logged allocated and reserved memory separately to see how much memory each device was using and how much PyTorch kept available.

## Results

Early stopping ended the run after six epochs in 45.35 seconds. At the final reading, active tensors occupied 211 MB on the first GPU and 16 MB on the second. These measurements show how memory was distributed across devices. They do not measure training speedup.

| Device | Allocated memory | Reserved memory | Utilisation |
| --- | ---: | ---: | ---: |
| GPU 0 | 211 MB | 334 MB | 70% |
| GPU 1 | 16 MB | 140 MB | 54% |

## Run on Kaggle

Import the notebook into Kaggle. Choose a runtime with two GPUs to see how PyTorch splits the work. The notebook generates its own inputs. Compare the memory readings for each device with the training and validation losses.
