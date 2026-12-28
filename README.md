# Pediatric Appendicitis Classification from Ultrasound Images

**Comparing a black-box CNN with an interpretable Concept Bottleneck Model**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Deep-learning classifiers can detect appendicitis in ultrasound images, but they do not explain which clinical findings led to the diagnosis. This project compares two models under the same patient-level protocol:

- **ResNet-18**: predicts the diagnosis directly from the image.
- **Concept Bottleneck Model (CBM)**: first predicts nine ultrasound findings, such as free fluid or the target sign, and then derives the diagnosis only from them.

Final project of the course ID1214 (Artificial Intelligence and Applied Methods) at KTH Royal Institute of Technology, 2026.

> **Research prototype.** It must not be used for clinical decisions.

## Key results

Results on 57 test patients (42 with appendicitis and 15 without), averaged over the images of each patient:

| Metric | ResNet-18 | CBM |
|---|---|---|
| AUROC | **0.844** | 0.678 (95% CI 0.532–0.810) |
| Sensitivity | **0.881** (37/42) | 0.714 (30/42) |
| Specificity | **0.533** (8/15) | 0.400 (6/15) |
| F1-score | **0.860** | 0.741 |
| Mean AUROC of the nine concepts | – | 0.541 |
| AUROC with the recorded concepts | – | 0.852 |

- The ResNet-18 was better in every metric, so interpretability came at a cost in performance.
- The CBM shows **where** it fails. When its predicted concepts are replaced with the ones recorded by the clinicians, its AUROC rises from 0.678 to 0.852. The findings are informative, but the model does not recognize them reliably in the images.

<p align="center">
  <img src="docs/figures/cbm_interventions.png" width="620" alt="Diagnosis AUROC of the CBM as its predicted concepts are replaced with the recorded ones">
</p>

<details>
<summary><b>More figures</b></summary>

**Confusion matrices on the test set**

![Confusion matrices of the ResNet-18 and the CBM](docs/figures/confusion_matrices.png)

**Learning curves of the ResNet-18**

![Learning curves of the ResNet-18](docs/figures/cnn_learning_curves.png)

**Learning curves of the CBM concept predictor**

![Learning curves of the CBM concept predictor](docs/figures/cbm_learning_curves.png)

**AUROC of each concept on the test set**

![AUROC of each concept](docs/figures/cbm_concept_auroc.png)

</details>

## How it works

```mermaid
flowchart TD
    A["Ultrasound images and clinical records<br/>1,705 images, 577 patients"] --> B["Preprocessing<br/>annotation removal (DeepFill), crop and pad to 400 × 400, CLAHE, normalization"]
    B --> C["ResNet-18 → diagnosis"]
    B --> D["ResNet-18 → 9 clinical concepts"]
    D --> E["Small network (9-5-1) → diagnosis"]
    C --> F["Average over the images of each patient → threshold → result"]
    E --> F
```

- **No patient leakage.** The data are split by patient: 442 for training, 78 for validation and 57 for testing. The test patients are those of the original study.
- **Fair comparison.** Both models share the images, preprocessing, optimizer (Adam, learning rate 10⁻⁴), batch size (4), number of epochs (15) and random seed (42).
- **Selection on validation.** The best epochs and the decision thresholds (sensitivity of at least 0.90) were chosen on validation patients.
- **Rare concepts.** The concept loss is weighted by the ratio of negative to positive training images, capped at 10.

## Repository structure

```
├── docs/figures/          Figures used in this README
├── results/cbm/           Metrics, training histories and figures of the CBM
├── src/
│   ├── common/            Image loader and dataset shared by both models
│   ├── dataset/           Data exploration, cohort selection, splits and concept labels
│   ├── preprocessing/     Annotation removal, cropping and verification
│   │   └── review/        Visual tests on a few images before the full run
│   ├── cnn/               Training and evaluation of the ResNet-18
│   └── cbm/               Architecture, training and evaluation of the CBM
└── requirements.txt
```

The images, the trained models and the predictions of individual patients are not included.

## Getting started

### 1. Installation

```bash
git clone https://github.com/jaaaviii-3/PEDIATRIC_APPENDICITIS.git
cd PEDIATRIC_APPENDICITIS
python -m pip install -r requirements.txt
python -m src.common.check_setup
```

A GPU is not required. All the experiments were run on a CPU.

### 2. Data

1. Download the [Regensburg Pediatric Appendicitis Dataset](https://doi.org/10.5281/zenodo.7711412) and place the images, `app_data.xlsx`, `test_set_codes.csv` and `multiple_in_one` in `data/raw/`.
2. Clone the [code of the original authors](https://github.com/i6092467/semi-supervised-multiview-cbm) into `appendicitis_paper_reference/`, with the pretrained DeepFill model in `DeepFill/pretrained_model/`. It is only needed for the preprocessing.

### 3. Run the pipeline

Run the commands from the main folder of the repository, in this order:

| Step | Command | Purpose |
|---|---|---|
| 1 | `python -m src.dataset.prepare_dataset` | Link images and records, apply the exclusions |
| 2 | `python -m src.preprocessing.deepfill_full_dataset` | Remove the scanner annotations (300 images per run, repeat until none are pending) |
| 3 | `python -m src.preprocessing.crop_images` | Crop and pad the images |
| 4 | `python -m src.dataset.create_model_splits` | Create the validation partition |
| 5 | `python -m src.dataset.inspect_concept_labels` | Encode the nine concepts |
| 6 | `python -m src.preprocessing.verify_preprocessing` | Check all the processed images |
| 7 | `python -m src.cnn.train_cnn` | Train the ResNet-18 (about 50 minutes) |
| 8 | `python -m src.cnn.evaluate_cnn` | Evaluate the ResNet-18 on the test set |
| 9 | `python -m src.cbm.train_cbm_concepts` | Train the concept predictor (about 80 minutes) |
| 10 | `python -m src.cbm.train_cbm_diagnosis` | Train the diagnosis network |
| 11 | `python -m src.cbm.evaluate_cbm` | Evaluate the CBM on validation |
| 12 | `python -m src.cbm.evaluate_cbm --test` | Evaluate the CBM on the test set |

Step 2 took about six hours for the whole dataset. If a run of step 2 or 9 is interrupted, run it again and it continues where it stopped.

On Windows, the preprocessing needs a temporary folder without accented characters in its path. If yours has them, set the environment variable `APPENDICITIS_WORK_DIR` to another folder.

## Limitations

- The test set is small, with only 15 patients without appendicitis, and each model was trained once. The results are indicative.
- The CBM was evaluated twice on the test set. The first test used 6 training epochs and gave an AUROC of 0.538. The training was then extended to 15 epochs, as in the ResNet-18, and the final model was again chosen on validation data. The second test is therefore not fully independent. The metrics of the first one are in [`results/cbm/first_test_6_epochs`](results/cbm/first_test_6_epochs).
- Seven of the nine concepts were not recorded for more than 60% of the training patients. They were encoded as absent, which may explain part of the weak concept prediction.
- The result files of the ResNet-18 were not kept in the repository. Its values come from the project report.

## Authors

- **Javier Ramírez Rodrigo** ([@jaaaviii-3](https://github.com/jaaaviii-3)): Concept Bottleneck Model
- **Paula Ucha Pérez-Luna** ([@paulauchapl](https://github.com/paulauchapl)): ResNet-18 baseline

## References

1. R. Marcinkevičs et al., "Interpretable and intervenable ultrasonography-based machine learning models for pediatric appendicitis," *Medical Image Analysis*, vol. 91, 103042, 2024. [doi:10.1016/j.media.2023.103042](https://doi.org/10.1016/j.media.2023.103042)
2. R. Marcinkevičs et al., "Regensburg Pediatric Appendicitis Dataset," Zenodo, 2023. [doi:10.5281/zenodo.7711412](https://doi.org/10.5281/zenodo.7711412)
3. P. W. Koh et al., "Concept Bottleneck Models," *ICML*, 2020. [PMLR 119:5338–5348](https://proceedings.mlr.press/v119/koh20a.html)
4. K. He et al., "Deep Residual Learning for Image Recognition," *CVPR*, 2016. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)

## License

The code is available under the [MIT License](LICENSE). The dataset and the code of the original authors are not included and have their own licenses.
