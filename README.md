# Convolutional Autoencoder

A compact TensorFlow/Keras implementation of a convolutional autoencoder for single-channel 28×28 images.

The model is built from three parts:

1. **Encoder:** applies convolution and max-pooling layers to compress an image from 28×28 to a 7×7×8 latent representation.
2. **Decoder:** applies convolution and upsampling layers to reconstruct the image back to 28×28.
3. **Autoencoder:** connects the encoder and decoder and is compiled with the Adam optimizer and mean squared error loss.

## Architecture

```text
Input image (28 × 28 × 1)
        |
   Conv2D (16)
        |
   MaxPooling (14 × 14)
        |
   Conv2D (8)
        |
   MaxPooling (7 × 7 × 8)
        |
   Latent representation
        |
   Conv2D + UpSampling
        |
   Conv2D + UpSampling
        |
   Conv2D (1, sigmoid)
        |
Reconstructed image (28 × 28 × 1)
```

## Requirements

- Python 3
- TensorFlow

Install TensorFlow:

```bash
pip install tensorflow
```

## Run

```bash
python autoencoder.py
```

The script constructs the model and prints its summary. It does not currently load a dataset, train the network, or evaluate reconstruction quality; those steps can be added as a next stage.

## Key Concepts

- Convolutional feature extraction
- Max-pooling and upsampling
- Latent-space representation
- Reconstruction with a sigmoid output layer
- Mean squared error as a reconstruction loss

---

Created by [Karan Pratap Singh](https://github.com/kpsingh777).