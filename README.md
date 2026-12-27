# DLBCL Agentic AI

A multimodal deep-learning pipeline for analysing diffuse large B-cell lymphoma (DLBCL) histopathology data, learning stain-specific and morphological representations, performing agentic modality routing, and estimating patient survival with fairness-aware fusion.

The implementation combines histopathology image modelling with nuclei segmentation, morphology supervision, adaptive patch routing, FairLoRA-based agent learning, survival prediction, and Grad-CAM-based visual explanations.

## Figures

<p align="center">
  <img src="figures/figure_01.png" alt="Figure 1" width="95%">
</p>

<p align="center">
  <img src="figures/figure_02.png" alt="Figure 2" width="95%">
</p>

<p align="center">
  <img src="figures/figure_03.png" alt="Figure 3" width="95%">
</p>

## Project overview

The workflow is organised into four executable scripts:

1. **Dataset acquisition** downloads the DLBCL-Morph archive and the MoNuSeg training data. The downloader uses Figshare metadata, supports resumable transfers, and checks downloaded file integrity.
2. **Dataset auditing and preprocessing** inspects clinical metadata and stain availability, creates patient-level training, validation, and test partitions, prepares image manifests, verifies data files, and builds morphology and segmentation inputs.
3. **Training and validation** benchmarks multiple image encoders and implements the three-stage modelling workflow: morphological learning, agentic routing with FairLoRA, and modality-aware survival fusion.
4. **Final evaluation and explainability** evaluates the saved Swin Transformer-Tiny experiment on the configured test cohort, reports classification, survival, and fairness metrics, and produces multi-stain Grad-CAM explanations.

### Modelling stages

| Stage | Main purpose | Key components |
|---|---|---|
| Stage 1 — Morphological learning | Learn histopathology representations using stain labels, nuclei information, and morphology targets. | Swin Transformer image encoder, stain classification, nuclei segmentation, morphology regression. |
| Stage 2 — Agentic AI and FairLoRA | Route image patches and modality-specific evidence to survival agents, using confidence- and margin-aware routing. | Agentic routing, modality-specific survival agents, low-rank adaptation, fairness-aware objectives. |
| Stage 3 — Modality-aware survival fusion | Combine available modality-specific evidence for patient-level survival estimation. | Modality-aware fusion, survival discrimination, age-group fairness assessment. |

The training script also runs a ten-backbone benchmark. The final evaluation script is configured around the Swin Transformer-Tiny experiment and its saved checkpoints.

## Repository structure

```text
DLBCL-Agentic-AI/
├── figures/
│   ├── Figure_1.png
│   ├── Figure_2.png
│   └── Figure_3.png
├── 01_dataset_download.py
├── 02_preprocessing_and_split.py
├── 03_training_and_validation.py
├── 04_gradcam_and_evaluation.py
├── README.md
└── requirements.txt
```

## Dataset

The pipeline uses the following publicly hosted resources:

- **DLBCL-Morph:** the primary multimodal DLBCL histopathology dataset, obtained from [Figshare](https://springernature.figshare.com/articles/dataset/DLBCL-Morph/12964772).
- **MoNuSeg:** nuclei-segmentation training images and instance masks, downloaded from the [RationAI MoNuSeg dataset on Hugging Face](https://huggingface.co/datasets/RationAI/MoNuSeg).

The downloader retrieves the DLBCL-Morph Figshare file using its article and file metadata. It also downloads the MoNuSeg Parquet file used by the preprocessing script to construct image tiles and combined nuclei masks.

## Requirements

- Google Colab environment.
- GPU runtime enabled for model training and final evaluation.
- Google Drive mounted and sufficient storage for the downloaded datasets, intermediate files, checkpoints, and generated results.
- Python packages listed in `requirements.txt`.

The scripts use Google Colab's Drive integration and expect the working dataset directory to be:

```text
/content/drive/MyDrive/Datasets/DLBCL-Morph/
```

The scripts mount Google Drive automatically. Keep the four numbered scripts in the same working directory when executing them in Colab.

## Installation and execution

### 1. Open the repository in Google Colab

Clone the repository and move into its directory:

```python
!git clone https://github.com/machinelearning377-coder/dlbcl-agentic-ai.git
%cd dlbcl-agentic-ai
```

Select a GPU runtime from **Runtime → Change runtime type → GPU**.

### 2. Install the Python dependencies

```python
!pip install -r requirements.txt
```

Google Colab normally provides the CUDA-enabled PyTorch installation and the `google.colab` package. The requirements file therefore lists the project-level libraries while leaving the Colab-managed PyTorch/CUDA stack to the runtime. The training and evaluation scripts check for CUDA and require an available GPU.

### 3. Run the pipeline in order

Run each script from the repository directory:

```python
%run 01_dataset_download.py
%run 02_preprocessing_and_split.py
%run 03_training_and_validation.py
%run 04_gradcam_and_evaluation.py
```

Each script performs a distinct part of the pipeline. Complete the preceding stage successfully before starting the next one, because later scripts consume the datasets, manifests, checkpoints, and configuration files generated by earlier stages.

## Outputs

The pipeline creates its working files under `MyDrive/Datasets/DLBCL-Morph/`. Depending on the stage, outputs include:

- Dataset audit reports, clinical metadata summaries, modality manifests, and patient splits.
- Preprocessed image manifests, segmentation tiles, morphology targets, and normalization statistics.
- Model checkpoints, benchmark configurations, training histories, and validation summaries.
- Classification and segmentation metrics, survival metrics, age-stratified fairness results, and modality-routing summaries.
- Grad-CAM visualisations, explanation reports, and final evaluation status files.

Generated files are saved by the scripts; they are not required to be committed to the repository.

## Evaluation

The implementation reports task-specific measures, including stain-classification accuracy and macro-F1, segmentation Dice and IoU, agent-routing coverage and accuracy, survival C-index, 3-year and 5-year AUROC, Brier scores, and age-stratified C-index and fairness gap. The final evaluation script also records Grad-CAM reconstruction information and evaluation-status metadata.

Metrics should be interpreted from the output files produced by an actual run. This README does not report performance values because results depend on the executed experiment and its generated checkpoints.

## Notes

- Run the scripts in numerical order; later stages depend on files created by earlier stages.
- The training and evaluation code uses a CUDA-enabled runtime and is not intended to run as a CPU-only workflow.
- The dataset archive and derived files are large. Confirm that Google Drive has enough free storage before starting the download and training stages.
- Keep the generated directory names and file structure intact unless the corresponding paths in the scripts are updated as well.
