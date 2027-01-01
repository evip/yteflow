# Sparsely Supervised Flow Matching for Privacy-Preserving Rare Skin Lesion Synthesis on ISIC 2024

**Manuscript Version:** 0.1 (Pre-Execution Draft — Experimental Tables Pending Colab Pro GPU Run)  
**Code Repository:** `https://github.com/evip/yteflow`  
**Status:** Methodology, verified literature review, and evaluation protocol complete; quantitative tables auto-populated from `/content/drive/MyDrive/yteflow/outputs/evaluation_summary.csv` via `scripts/fill_manuscript_results.py`.

---

## Abstract

**Background:** Automated skin cancer triage from non-dermoscopic, smartphone-resolution lesion crops—exemplified by the ISIC 2024 SLICE-3D benchmark—suffers from severe class imbalance, with malignant cases representing roughly 0.1% of over 400,000 lesions. While generative augmentation via diffusion or flow-based models offers a promising remedy, modern generative transformers trained on scarce positive patient cohorts are highly susceptible to *training data memorization*, creating unacceptable patient-privacy risks and inflating apparent visual fidelity without improving clinical generalization.

**Methods:** We introduce **Sparsely Supervised Flow Matching (SSFM)**, a lightweight latent-space generative framework built on a class-conditional Diffusion/Interpolant Transformer (`DiT-Small`) operating on frozen Stable Diffusion VAE latents ($32 \times 32 \times 4$). During Optimal Transport (OT) Flow Matching, SSFM applies a stochastic binary spatial supervision mask $M_\eta$ with masking probability $\eta \in \{0.0, 0.5, 0.85, 0.95, 0.98\}$, restricting velocity regression to only the unmasked fraction $(1 - \eta)$ of spatial locations at each step while preserving full spatial context in the transformer input. To prevent patient leakage, all splits strictly partition cohorts by `patient_id` via 5-fold `StratifiedGroupKFold`. We jointly evaluate synthetic malignant lesions along three axes: (i) distributional fidelity (Fréchet Inception Distance, FID, and DINOv2 Fréchet Distance), (ii) patient anti-memorization via frozen DINOv2 Nearest Neighbor Distance Ratio ($\text{NNDR} = d_1 / d_2$ at $\tau \in \{0.5, 0.6\}$), and (iii) downstream clinical utility measured by the official ISIC 2024 partial Area Under the ROC Curve above 80% true positive rate ($\text{pAUC}_{\ge 0.80}$) using a ConvNeXt-Tiny classifier.

**Results:** *(Pending GPU execution on ISIC 2024 — run `notebooks/colab_runner.ipynb` and `scripts/fill_manuscript_results.py` to populate exact values.)* Across ablation ratios $\eta \in \{0.0, 0.5, 0.85, 0.95, 0.98\}$, SSFM will be compared against Vanilla OT Flow Matching ($\eta = 0.0$) on FID (`[PENDING_FID]`), DINOv2 memorization rate at $\tau = 0.5$ (`[PENDING_MEM_05]`) and $\tau = 0.6$ (`[PENDING_MEM_06]`), and downstream $\text{pAUC}_{\ge 0.80}$ gain over real-only training (`[PENDING_PAUC_DELTA]`).

**Keywords:** Flow Matching, Sparse Supervision, Anti-Memorization, Medical Image Synthesis, ISIC 2024, Skin Cancer Detection, Partial AUC, DINOv2.

---

## 1. Introduction

Early triage of malignant cutaneous lesions in primary care and teledermatology can markedly reduce skin cancer morbidity and mortality, yet most public dermatology benchmarks rely on specialized dermoscopic photography rather than everyday macro-resolution imagery. The **ISIC 2024 SLICE-3D** dataset (Kurtansky et al., 2024) addresses this clinical gap by releasing 401,059 cropped lesion tiles extracted from 3D Total Body Photography (TBP) across seven international dermatology centers, closely matching smartphone-like optical resolution. However, mirroring real-world screening populations, SLICE-3D exhibits extreme long-tail class imbalance, with fewer than 0.1% biopsy-confirmed malignant lesions.

Deep generative models—specifically Latent Diffusion Models (LDMs; Rombach et al., 2022) and continuous-time Flow Matching (Lipman et al., 2023; Liu et al., 2023; Ma et al., 2024)—are increasingly used to augment rare clinical classes. Yet recent security and medical imaging audits demonstrate that high-capacity generative models trained on small or duplicated patient cohorts can *memorize and replicate* training patients nearly verbatim (Carlini et al., 2023; Somepalli et al., 2023; Akbar et al., 2023; Dar et al., 2023). Crucially, conventional perceptual metrics such as Fréchet Inception Distance (FID) reward near-exact training copies and therefore fail to detect privacy leakage.

In this work, we hypothesize that full dense velocity supervision over every spatial token on small rare-disease cohorts encourages local memorization of patient-specific skin texture and background artifacts. To mitigate this without altering the inference-time generative ODE, we propose **Sparsely Supervised Flow Matching (SSFM)**. At each training iteration, the network receives the complete noisy latent state $x_t$—preserving global anatomical coherence—but velocity regression is supervised only on a random unmasked subset of spatial sites defined by a binary mask $M_\eta$ with masking probability $\eta$.

Our contributions are fourfold:
1. **Sparsely Supervised Flow Matching (SSFM):** We formulate a simple, plug-and-play masked Optimal Transport Flow Matching objective with a single controllable sparsity hyperparameter $\eta \in [0, 1)$, recovering Vanilla Flow Matching at $\eta = 0.0$ and acting as an implicit anti-memorization regularizer at high masking ratios ($\eta \in \{0.5, 0.85, 0.95, 0.98\}$).
2. **Leak-Free ISIC 2024 Generative Benchmark Protocol:** We establish an end-to-end, reproducible patient-disjoint benchmark (`StratifiedGroupKFold` grouped strictly by `patient_id`) with pre-encoded SD-VAE latent caching optimized for single-GPU workflows (Colab Pro L4/A100 in `bfloat16`).
3. **Tri-Axis Evaluation (Fidelity, Privacy, Clinical Utility):** We pair distributional fidelity (FID / DINOv2 FD) with self-supervised anti-memorization auditing (DINOv2 NNDR at $\tau \in \{0.5, 0.6\}$) and official ISIC 2024 clinical triage performance ($\text{pAUC}_{\ge 0.80}$).
4. **Open-Source Reproducible Pipeline:** All training, auto-resuming checkpointing, multi-NFE ODE sampling (`NFE` $\in \{10, 20, 50\}$), and evaluation scripts are openly released at `https://github.com/evip/yteflow`.

---

## 2. Related Work

### 2.1 Flow Matching and Diffusion Transformers
Flow Matching (Lipman et al., 2023) and Rectified Flow (Liu et al., 2023) formulate continuous normalizing flows via simulation-free regression onto conditional velocity fields along straight Optimal Transport (OT) paths, achieving straighter sampling trajectories and fewer function evaluations (NFE) than stochastic denoising diffusion. Architectural scaling shifted from U-Nets to Diffusion Transformers (DiT; Peebles & Xie, 2023) with adaptive LayerNorm-Zero (`adaLN-Zero`) conditioning, later unified with continuous interpolants in Scalable Interpolant Transformers (SiT; Ma et al., 2024). Masked Transformer training has also been explored to accelerate diffusion convergence—for example, MaskDiT (Zheng et al., 2024) masks 50% of input patches with an auxiliary reconstruction task. In contrast, SSFM keeps the full latent grid visible to the transformer at input time while stochastically sparsifying the *velocity loss supervision* up to $\eta = 0.98$ specifically to curb patient memorization in scarce medical regimes.

### 2.2 Training Data Memorization in Generative Medical Imaging
Carlini et al. (2023) and Somepalli et al. (2023) proved that large diffusion models extract and replicate specific training images, especially for duplicated or underrepresented modes. In medical imaging, Akbar et al. (2023) showed that diffusion models trained on brain MRI and chest X-rays memorize substantially more training samples than GANs, particularly when cohort size is small. Similarly, Dar et al. (2023) audited 3D latent diffusion models on coronary CT and knee MRI using self-supervised contrastive embeddings and documented widespread patient replication even under data augmentation. Building on self-supervised visual descriptors from DINOv2 (Oquab et al., 2024), Nearest Neighbor Distance Ratio (NNDR) provides a scale-invariant diagnostic separating genuine interpolation ($d_1 / d_2 \approx 1$) from near-copy memorization ($d_1 / d_2 \ll 1$).

### 2.3 Generative Augmentation on ISIC 2024
The ISIC 2024 SLICE-3D Grand Challenge (Kurtansky et al., 2024) adopted partial AUC above 80% sensitivity ($\text{pAUC}_{\ge 0.80}$) because clinical skin-cancer screening requires high sensitivity to avoid missed melanomas while minimizing unnecessary referrals. Contemporary hybrid approaches on SLICE-3D have combined vision backbones, tabular metadata, and synthetic lesion augmentation to counter the ~1000:1 benign-to-malignant ratio. However, systematic evaluation of the *trade-off between anti-memorization and clinical $\text{pAUC}_{\ge 0.80}$ gain* under controlled patient-level splits remains underexplored.

---

## 3. Methodology

### 3.1 Latent Space Representation
To reduce GPU memory footprint and training wall-clock time while preserving lesion morphology (border irregularity, pigmentation variegation, and background skin tone), each RGB lesion crop $I \in [-1, 1]^{3 \times 256 \times 256}$ is encoded once using a frozen pretrained Stable Diffusion variational autoencoder (`stabilityai/sd-vae-ft-ema`; Rombach et al., 2022) scaled by $\alpha = 0.18215$:

$$x_1 = \alpha \cdot \mu_{\text{VAE}}(I) \in \mathbb{R}^{4 \times 32 \times 32}.$$

Caching all scaled latents in `float16` on persistent storage decouples VAE encoding from generative optimization and preserves full decoding fidelity via $\hat{I} = \mathcal{D}_{\text{VAE}}(\hat{x}_1 / \alpha)$.

### 3.2 Optimal Transport Flow Matching
Let $x_0 \sim \mathcal{N}(0, I)$ denote standard Gaussian noise in latent space and $(x_1, y) \sim p_{\text{data}}$ denote a clean latent sample paired with binary diagnostic class $y \in \{0: \text{benign},\ 1: \text{malignant}\}$. For a batch of size $B$, we draw continuous flow times $t \in [0, 1]$ using variance-reduced stratified sampling:

$$t_i = \frac{\pi(i) + u_i}{B}, \quad u_i \sim \mathcal{U}[0, 1),$$

where $\pi$ is a uniform random permutation of $\{0, \dots, B-1\}$. The linear Optimal Transport conditional path and its constant target velocity field are defined as:

$$x_t = (1 - t) x_0 + t x_1, \qquad v_{\text{target}} = \frac{dx_t}{dt} = x_1 - x_0.$$

### 3.3 Sparsely Supervised Flow Matching (SSFM) Objective
Vanilla Flow Matching minimizes dense squared error across all $C \times H \times W$ coordinates of $u_\theta(x_t, t, y) - (x_1 - x_0)$. When malignant training examples number only a few hundred, dense per-site gradients permit high-capacity transformers to memorize exact spatial constellations of individual patient tiles.

SSFM introduces a stochastic binary spatial mask $M_\eta \in \{0, 1\}^{1 \times H \times W}$ broadcast across the $C = 4$ latent channels, where each spatial position $(h, w)$ is independently masked ($0$) with probability $\eta$ and supervised ($1$) with probability $1 - \eta$ (guaranteeing at least one active site per sample when $\eta < 1$). The **SSFM loss** is:

$$\mathcal{L}_{\text{SSFM}}(\theta) = \mathbb{E}_{t, x_0, x_1, M_\eta} \left[ \frac{\left\| M_\eta \odot \left( u_\theta(x_t, t, y) - (x_1 - x_0) \right) \right\|_2^2}{\|M_\eta\|_1 + \epsilon} \right],$$

with $\epsilon = 10^{-6}$ computed in `float32` for numerical stability under mixed-precision training. Normalizing by $\|M_\eta\|_1$ ensures that loss magnitudes remain directly comparable across the entire ablation sweep $\eta \in \{0.0, 0.5, 0.85, 0.95, 0.98\}$, reducing strictly to Vanilla Flow Matching at $\eta = 0.0$. Crucially, the network input $x_t$ remains *unmasked*, so self-attention aggregates global lesion structure while sparse backpropagation prevents overfitting individual spatial coordinates.

### 3.4 Backbone Architecture (`DiT-Small`) and CFG Sampling
We parameterize $u_\theta(x_t, t, y)$ using a compact `DiT-Small` / `SiT-Small` backbone (Peebles & Xie, 2023; Ma et al., 2024):
- **Patchification:** Patch size $p = 2$ converts $32 \times 32 \times 4$ latents into $16 \times 16 = 256$ tokens with fixed 2D sinusoidal positional embeddings.
- **Transformer Trunk:** 12 `adaLN-Zero` blocks (`hidden_size = 384`, 6 attention heads, MLP expansion ratio $4.0$, PyTorch FlashAttention/SDPA), with zero-initialized modulation gates and output velocity head for stable training.
- **Conditioning & CFG:** Continuous time $t$ (scaled by $1000$ before sinusoidal projection) and class label $y \in \{0, 1\}$ are embedded and summed into conditioning vector $c$. During training, class labels are replaced with a learned null embedding $\varnothing$ with probability $p_{\text{drop}} = 0.10$ for Classifier-Free Guidance (Ho & Salimans, 2022).
- **EMA & Deterministic ODE Sampling:** An Exponential Moving Average (EMA) shadow model with decay $0.999$ is updated every step. At inference, we integrate $\frac{dx}{dt} = u_{\text{cfg}}(x, t, y)$ from $t = 0$ to $t = 1$ using Euler, Midpoint, or 4th-order Runge-Kutta (RK4) solvers across $\text{NFE} \in \{10, 20, 50\}$ with guidance scale $s = 2.0$:

$$u_{\text{cfg}}(x, t, y) = u_\theta(x, t, \varnothing) + s \left( u_\theta(x, t, y) - u_\theta(x, t, \varnothing) \right).$$

---

## 4. Experimental Setup

### 4.1 Dataset and Leak-Free Patient-Level Splitting
We evaluate on the ISIC 2024 SLICE-3D training set (`train-image.hdf5` and `train-metadata.csv`; Kurtansky et al., 2024). Because a single patient contributes dozens to hundreds of 3D-TBP lesion tiles, naive random splitting causes severe patient leakage between train and test splits. We therefore partition all lesions using 5-fold `StratifiedGroupKFold` strictly grouped by `patient_id` and stratified by `target` (Fold 0 = validation, Fold 1 = held-out test, Folds 2–4 = training), programmatically asserting zero patient overlap across splits.

<!-- DATASET_STATS_START -->
> **[PENDING_COLAB_RUN]** Dataset statistics (`metadata_rows`, `positive_malignant`, `negative_benign`, `unique_patients`, `hdf5_images`) will be automatically inserted here from `/content/drive/MyDrive/yteflow/outputs/dataset_manifest.json`.
<!-- DATASET_STATS_END -->

For class-conditional generative training, we construct a balanced training subset comprising **all** training-split malignant lesions (`target == 1`) paired with randomly subsampled training-split benign lesions at a $4:1$ benign-to-malignant ratio. Validation and test patients are strictly excluded from VAE caching, SSFM training, and DINOv2 memorization reference sets.

### 4.2 Training Configuration
All generative models are trained for 200 epochs with AdamW ($\text{lr} = 10^{-4}$, weight decay $0.01$, gradient clip $1.0$, batch size $64$, EMA decay $0.999$) using native `bfloat16` mixed precision on Google Colab Pro GPUs (NVIDIA L4 24GB / A100 40GB). To verify pipeline integrity before full ablation runs, every component supports a fast `--debug` mode (2 epochs on 100 cached latents).

### 4.3 Evaluation Metrics
1. **Visual & Distributional Fidelity:** Standard Inception-v3 **FID** (lower is better) computed between real training lesions and generated lesions, complemented by **DINOv2 Fréchet Distance** ($\text{FD}_{\text{DINOv2}}$) in L2-normalized DINOv2 feature space.
2. **Anti-Memorization (DINOv2 NNDR):** Using a frozen `vit_small_patch14_dinov2.lvd142m` encoder (Oquab et al., 2024), we extract unit-normalized embeddings for all real generative-training images $X_{\text{train}}$ and synthetic images $X_{\text{gen}}$. For each synthetic sample $z_i \in X_{\text{gen}}$, let $d_1(z_i)$ and $d_2(z_i)$ denote its Euclidean distances to the nearest and second-nearest real training embeddings. We compute:

   $$\text{NNDR}(z_i) = \frac{d_1(z_i)}{d_2(z_i) + \epsilon}, \qquad \text{MemRate}(\tau) = \frac{100}{|X_{\text{gen}}|} \sum_{i=1}^{|X_{\text{gen}}|} \mathbb{I}\!\left[\text{NNDR}(z_i) < \tau\right].$$

   We report mean/median NNDR (higher indicates stronger novelty) and memorization rate (%) at $\tau \in \{0.50, 0.60\}$ (lower is safer).
3. **Clinical Downstream Utility (ISIC 2024 $\text{pAUC}_{\ge 0.80}$):** We train a `ConvNeXt-Tiny` binary classifier (Liu et al., 2022) with class-balanced `BCEWithLogitsLoss` under two controlled regimes on identical patient-disjoint validation/test splits:
   - **Scenario A (Real Only):** Real training images only.
   - **Scenario B (Real + SSFM):** Real training images augmented with synthetic malignant lesions generated by SSFM ($\eta$).
   We report the official ISIC 2024 partial AUC above 80% TPR ($\text{pAUC}_{\ge 0.80} \in [0.00, 0.20]$), full AUROC, and the augmentation gain $\Delta \text{pAUC} = \text{pAUC}_{\text{Real+SSFM}} - \text{pAUC}_{\text{Real}}$.

---

## 5. Results

### 5.1 Ablation on Sparse Supervision Mask Ratio ($\eta$)
Table 1 summarizes the trade-off between generative fidelity, patient anti-memorization, and downstream clinical triage performance across $\eta \in \{0.0, 0.5, 0.85, 0.95, 0.98\}$.

<!-- TABLE_ABLATION_START -->
| Experiment | Mask Ratio ($\eta$) | Solver / NFE | FID ($\downarrow$) | $\text{FD}_{\text{DINOv2}}$ ($\downarrow$) | Mean NNDR ($\uparrow$) | MemRate @ $\tau=0.50$ ($\downarrow$, %) | MemRate @ $\tau=0.60$ ($\downarrow$, %) | $\text{pAUC}_{\text{Real}}$ | $\text{pAUC}_{\text{Real+SSFM}}$ ($\uparrow$) | $\Delta\text{pAUC}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ssfm_eta000_dit_small` (Vanilla FM) | 0.00 | RK4 / 20 | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `ssfm_eta050_dit_small` | 0.50 | RK4 / 20 | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `ssfm_eta085_dit_small` | 0.85 | RK4 / 20 | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `ssfm_eta095_dit_small` | 0.95 | RK4 / 20 | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `ssfm_eta098_dit_small` | 0.98 | RK4 / 20 | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
<!-- TABLE_ABLATION_END -->

### 5.2 ODE Sampling Efficiency Across NFE Budgets
Table 2 analyzes visual fidelity, memorization stability, and sampling latency across $\text{NFE} \in \{10, 20, 50\}$.

<!-- TABLE_NFE_START -->
| Experiment | Mask Ratio ($\eta$) | Solver | Requested NFE | Actual NFE | FID ($\downarrow$) | Mean NNDR ($\uparrow$) | MemRate @ $\tau=0.50$ (%) | $\text{pAUC}_{\text{Real+SSFM}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Pending Colab Pro GPU run* | — | — | 10 / 20 / 50 | — | — | — | — | — |
<!-- TABLE_NFE_END -->

### 5.3 Qualitative Inspection
Representative $4 \times 4$ synthetic grids (top two rows: benign `y=0`; bottom two rows: rare malignant `y=1`) are saved every 20 epochs to `/content/drive/MyDrive/yteflow/samples/{exp_name}/epoch_*.png` alongside final NFE grids in `/content/drive/MyDrive/yteflow/generated/{exp_name}/nfe_*/grid_4x4.png` for blinded dermatological visual inspection. *(Figure 1 to be inserted after Colab GPU run.)*

---

## 6. Discussion

*(Qualitative and quantitative synthesis will be finalized once Table 1 and Table 2 are populated from the Colab Pro GPU experiments.)*

### 6.1 Expected Mechanism of Sparse Supervision Regularization
By randomly zeroing out a fraction $\eta$ of the velocity supervision map while keeping the full latent $x_t$ visible to self-attention, SSFM acts as a stochastic output-space dropout on the regression targets. At moderate-to-high sparsity ($\eta \approx 0.85$), each gradient update forces global transformer representations to predict coherent local velocities from surrounding anatomical context rather than memorizing exact patient-specific pixel/latent layouts. At extreme sparsity ($\eta = 0.98$), variance in the gradient estimator increases, potentially trading off fine-grained lesion sharpness (higher FID) for minimal replication.

### 6.2 Limitations and Ethical Considerations
1. **Latent Bottleneck:** Encoding $256 \times 256$ lesions with a general-domain SD-VAE (`sd-vae-ft-ema`) may attenuate subtle sub-millimeter pigmented network textures; domain-adapted medical VAEs warrant future study.
2. **Synthetic Data Governance:** Low NNDR memorization rate reduces—but does not mathematically guarantee in the differential privacy sense—immunity against membership inference attacks. Clinical deployment of synthetic dermatology cohorts still requires formal privacy auditing and expert dermatological verification.
3. **Tabular Metadata Integration:** ISIC 2024 includes rich patient-relative tabular descriptors (lesion diameter, color contrast vs. surrounding skin); extending SSFM to joint image-metadata conditioning is left for future work.

---

## 7. Conclusion

We presented **Sparsely Supervised Flow Matching (SSFM)** and an open, patient-leak-free evaluation benchmark on ISIC 2024 SLICE-3D targeting the joint challenge of rare-lesion augmentation and patient anti-memorization. Manuscript Version 0.1 establishes the complete mathematical formulation, literature positioning, and automated evaluation pipeline; Manuscript Version 0.2 will integrate the empirical Colab Pro GPU results across $\eta \in \{0.0, 0.5, 0.85, 0.95, 0.98\}$ and $\text{NFE} \in \{10, 20, 50\}$.

---

## References

1. Akbar, M. U., Wang, W., & Eklund, A. (2023). Beware of diffusion models for synthesizing medical images—a comparison with GANs in terms of memorizing brain MRI and chest x-ray images. *arXiv preprint arXiv:2305.07644*.
2. Carlini, N., Hayes, J., Nasr, M., Jagielski, M., Sehwag, V., Tramèr, F., Balle, B., Ippolito, D., & Wallace, E. (2023). Extracting training data from diffusion models. *Proceedings of the 32nd USENIX Security Symposium (USENIX Security 23)*, 5253–5270.
3. Dar, S. U., Ghanaat, A., Kahmann, J., Ayx, I., Papavassiliu, T., Schoenberg, S. O., & Engelhardt, S. (2023). Investigating data memorization in 3D latent diffusion models for medical image synthesis. *arXiv preprint arXiv:2307.01148*.
4. Ho, J., & Salimans, T. (2022). Classifier-free diffusion guidance. *arXiv preprint arXiv:2207.12598*.
5. Kurtansky, N. R., et al. (2024). The SLICE-3D dataset: 400,000 skin lesion image crops extracted from 3D TBP for skin cancer detection. *Scientific Data*, 11(1), 884. https://doi.org/10.1038/s41597-024-03743-w
6. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow matching for generative modeling. *International Conference on Learning Representations (ICLR)*. arXiv:2210.02747.
7. Liu, X., Gong, C., & Liu, Q. (2023). Flow straight and fast: Learning to generate and transfer data with rectified flow. *International Conference on Learning Representations (ICLR)*. arXiv:2209.03003.
8. Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11976–11986.
9. Ma, N., Goldstein, M., Albergo, M. S., Boffi, N. M., Vanden-Eijnden, E., & Xie, S. (2024). SiT: Exploring flow and diffusion-based generative models with Scalable Interpolant Transformers. *European Conference on Computer Vision (ECCV)*. arXiv:2401.08740.
10. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., ... & Bojanowski, P. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research (TMLR)*. arXiv:2304.07193.
11. Peebles, W., & Xie, S. (2023). Scalable diffusion models with transformers. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 4195–4205.
12. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 10684–10695.
13. Somepalli, G., Singla, V., Goldblum, M., Geiping, J., & Goldstein, T. (2023). Diffusion art or digital forgery? Investigating data replication in diffusion models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 6048–6058.
14. Zheng, H., Nie, W., Vahdat, A., & Anandkumar, A. (2024). Fast training of diffusion models with masked transformers. *Transactions on Machine Learning Research (TMLR)*. arXiv:2306.09305.
