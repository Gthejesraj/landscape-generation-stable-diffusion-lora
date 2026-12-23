# Parameter-Efficient Stable Diffusion Fine-Tuning for Image Generation

An end-to-end experiment adapting Stable Diffusion v1.5 to landscape image generation using Low-Rank Adaptation (LoRA). Developed as part of a graduate Generative AI coursework competition.

## Research objective

Can a pretrained text-to-image diffusion model be adapted to a specific visual domain without updating all its parameters? This project explores LoRA-based adaptation of both the denoising U-Net and text encoder, with validation monitoring and prompt-conditioned generation.

## End-to-end methodology

```mermaid
flowchart TD
    A[Image dataset and captions] --> B[Preprocessing and seeded dataset split]
    B --> C[Images]
    B --> D[Text captions]
    C --> E[Frozen VAE encoder]
    E --> F[Latent representation]
    F --> G[Add noise at sampled timestep]
    D --> H[Tokenizer and LoRA text encoder]
    G --> I[LoRA U-Net noise predictor]
    H --> I
    I --> J[MSE noise prediction loss]
    J --> K[Update adapters and monitor validation]
    K --> L[Prompt-conditioned image generation]
    L --> M[CLIP similarity and visual inspection]
```

## Data preparation

The notebook samples up to 2,000 images, shuffles with seed 42 and creates separate training, validation and test partitions. It attempts to load Artificio/WikiScenes, falls back to huggan/landscapes, and finally to a subset of Tiny ImageNet if neither is available. Existing text captions are retained where present; otherwise, generic landscape prompts are assigned cyclically. Those fallback captions are not verified image-specific annotations, an important limitation for evaluating text-image alignment.

| Partition | Images in recorded configuration |
|---|---:|
| Training | 1,600 |
| Validation | 200 |
| Test | 200 |

## Model and training configuration

| Parameter | Configuration in notebook |
|---|---|
| Base model | Stable Diffusion v1.5 |
| Trainable components | LoRA adapters in U-Net and text encoder attention projections |
| LoRA rank / alpha | 16 / 32 |
| U-Net / text encoder dropout | 0.10 / 0.05 |
| VAE | Frozen during training |
| Optimizer | AdamW, learning rate 1e-5, weight decay 0.01 |
| Batch size | 4 |
| Gradient accumulation | 4 steps |
| Learning-rate schedule | Cosine annealing |
| Maximum epochs | 8 |
| Early stopping patience | 3 epochs |
| Training objective | Mean squared error between predicted and sampled noise |

Images are encoded into latent space using the VAE. Gaussian noise is added at a randomly selected diffusion timestep, and the U-Net predicts the noise conditioned on caption embeddings. Gradients update the LoRA adapters rather than the complete pretrained model. Validation loss is tracked and the best adapters are saved.

## Generation and evaluation

The notebook generates two images for each of five landscape prompts with deterministic seeds, 512 × 512 output resolution, 50 inference steps and classifier-free guidance scale 7.5. It includes visual comparison and CLIP-based text-image similarity evaluation.

**Previously recorded result:** the earlier project documentation reports a best validation loss of approximately **0.1125**. This is a noise-prediction loss, not a clinical accuracy metric or a measure of absolute image quality. The historical checkpoint and full experiment outputs are not distributed, and the result has not been independently reproduced here.

The notebook saves best adapters during training, but its generation cell uses the in-memory trained components. To evaluate the best validation checkpoint specifically, reload the saved adapters before inference.

## Relevance to medical imaging research

The experiment demonstrates transferable methods in parameter-efficient generative model adaptation, latent denoising, conditioning and experimental evaluation. These techniques are relevant to research questions in image synthesis and restoration. However, this project uses nonclinical imagery, not MRI, CT or PET data. It does not establish anatomical preservation, diagnostic utility or clinical generalization. Applying the methodology to radiology would require modality-specific data, appropriate conditioning, rigorous independent evaluation and clinical review.

## Reproduce the workflow

```bash
git clone https://github.com/Gthejesraj/landscape-generation-stable-diffusion-lora.git
cd landscape-generation-stable-diffusion-lora
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Part2.ipynb
```

A CUDA-capable GPU, access to the pretrained model and dataset downloads are required. Review notebook installation cells and dataset selection before execution. For meaningful comparisons, fix the dataset source, seed, dependency versions and evaluation prompts. Model weights, datasets and generated artifacts are excluded from this repository.

## Repository contents

- [Part2.ipynb](Part2.ipynb): dataset preparation, model configuration, training, validation, generation and evaluation.
- [requirements.txt](requirements.txt): dependencies.

## References

- Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752), CVPR 2022.
- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), ICLR 2022.
- Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020), ICML 2021.

**Author:** Thejes Raj Gangadhar — graduate coursework project.
