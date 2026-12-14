# Generative Adversarial Networks (GANs)

A hands-on deep learning project exploring two Generative Adversarial Network architectures: a **Vanilla GAN** built with fully connected layers and a **Deep Convolutional GAN (DCGAN)** built with convolutional layers.

The notebooks use the CelebA face dataset and PyTorch to train a Generator to create synthetic images that resemble the training distribution.

## Project Overview

| Model | Architecture | Main idea |
| --- | --- | --- |
| Vanilla GAN | Fully connected Generator and Discriminator | Learn image generation with a basic adversarial setup |
| DCGAN | Convolutional Generator and Discriminator | Use learned spatial features and up/down-sampling for image generation |

## Repository Structure

```text
Generative-Adversarial-Networks/
├── README.md
├── requirements.txt
├── .gitignore
├── vanilla_gan.ipynb
└── dcgan.ipynb
```

## 1. Vanilla GAN

The Vanilla GAN notebook implements the original adversarial learning idea using dense neural networks.

- **Generator:** maps a 100-dimensional random noise vector through fully connected layers and reshapes the output into a 64 × 64 RGB image.
- **Discriminator:** flattens an RGB image and predicts whether it is real or generated.
- **Training:** alternates between updating the Discriminator and Generator using binary cross-entropy loss and Adam optimizers.
- **Image preprocessing:** center-crops and resizes CelebA images, converts them to tensors, and normalizes pixel values to [-1, 1].

## 2. Deep Convolutional GAN (DCGAN)

The DCGAN notebook replaces dense image-generation layers with convolutional operations.

- **Generator:** uses ConvTranspose2d, Batch Normalization, and ReLU blocks to upsample a latent noise tensor into a 64 × 64 RGB image.
- **Discriminator:** uses Conv2d, Batch Normalization, and LeakyReLU blocks to classify real and generated images.
- **Training:** uses binary cross-entropy loss, Adam optimizers, and fixed noise for monitoring generated samples.
- **Initialization:** includes a DCGAN-style weight initialization helper.

## Dataset

These notebooks are configured for the **CelebA** aligned face images directory:

```text
img_align_celeba/
├── 000001.jpg
├── 000002.jpg
└── ...
```

Download the dataset from the official [CelebA project page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), then place or point the notebooks to the extracted `img_align_celeba` directory. The dataset is not included in this repository.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/chandusriii/Generative-Adversarial-Networks.git
cd Generative-Adversarial-Networks
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\\Scripts\\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Open a notebook

```bash
jupyter notebook
```

Open `vanilla_gan.ipynb` or `dcgan.ipynb`, confirm the dataset path, and run the cells in order.

## Configuration

The notebooks are configured around 64 × 64 RGB images and a latent dimension of 100. Training settings such as batch size, number of epochs, learning rate, and model feature widths can be adjusted in the notebook.

The code automatically selects an available Apple MPS or CUDA device, and falls back to CPU.

## Concepts Demonstrated

- Generative Adversarial Networks
- Generator–Discriminator adversarial training
- Latent noise vectors
- Fully connected neural networks
- Convolutional and transposed-convolutional layers
- Batch Normalization, ReLU, and LeakyReLU
- Binary cross-entropy loss
- Adam optimization
- Image preprocessing and generated-image visualization

## Notes

- Training quality depends on dataset size, compute resources, and training duration.
- The notebooks use short demonstration training runs by default; generated results should be evaluated visually rather than treated as benchmark-quality outputs.
- For DCGAN, ensure the final batch has the configured batch size (for example, set `drop_last=True` in the DataLoader) because the current training loop creates noise using the configured batch size.

## References

- [PyTorch DCGAN tutorial](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)
- [CelebA dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

---

**Author:** [Chandu Sri](https://github.com/chandusriii)
