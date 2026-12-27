# Tracking memory during PyTorch training

I built a PyTorch training loop to track memory use on each graphics processing unit (GPU) alongside training and validation loss.

[View the project on my website](https://www.kshitijdesai.com/projects/pytorch-training)

## How it works

I used synthetic data to test the training loop. When multiple GPUs are available, PyTorch DataParallel splits each batch across them. The loop records allocated and reserved memory separately and uses validation loss to decide when to stop.

## Run on Kaggle

Import the notebook into Kaggle. Choose a runtime with two GPUs to see how PyTorch splits the work. The notebook generates its own inputs. Compare the memory readings for each device with the training and validation losses.
