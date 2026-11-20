## Project Progress — 20 November 2026

### Completed
- Python development environment and GitHub repository configured.
- Regensburg Pediatric Appendicitis dataset downloaded and extracted.
- Clinical information loaded from `app_data.xlsx`.
- Ultrasound images identified and matched to clinical records using `US_Number`.
- Patients with missing diagnosis labels identified.

### Dataset Exploration Results
- Total patient records: 782
- Total ultrasound images: 2,097
- Unique image identifiers: 707
- Matched patients: 579
- Images with matching clinical records: 1,727
- Patients with valid diagnoses: 578
- Images with valid diagnoses: 1,721
- Appendicitis patients: 382
- Non-appendicitis patients: 196

### Next Steps
1. Explore the nine ultrasound medical concepts used in Concept Bottleneck Models (CBMs).
2. Analyze missing values and categorical encodings.
3. Continue dataset preprocessing and patient-level splitting.
4. Define the CNN and CBM architectures.

### Important Notes
- The dataset is stored locally in `data/raw/` and excluded from GitHub.
- Each collaborator must download the dataset locally.
- No neural network has been trained yet.
- All images belonging to the same patient must remain in the same training, validation, or test partition.