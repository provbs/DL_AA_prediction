# Deep learning-based ankle angle and gait-phase estimation in a rat sciatic nerve injury model

<p align="center"><img src='./MI2RL_logo.png' width="440" height="150"></p>

- **Institution**: Asan Medical Center, South Korea  
- **Project**: Deep learning-based ankle angle and gait-phase estimation in a rat sciatic nerve injury model  

<p align="center"><img src='./figure4.png'></p>

---

### Repository Structure

```text
DL_AA_prediction/
├── rat_detection/                               # Stage 1: Rat ROI detection module
│   ├── dataset.py                               # Dataset loader for rat detection
│   ├── train.py                                 # Training script for rat detector
│   ├── inference.py                             # Inference script for ROI cropping
│   └── main.py                                  # Entry point for rat detection pipeline
├── keypointRCNN/                                # Stage 2: Anatomical keypoint & gait-phase estimation
│   ├── dataloader.py                            # Data loader for keypoints and gait phases
│   ├── train.py                                 # Training script for Keypoint R-CNN
│   └── inference.py                             # Inference & ankle angle calculation script
├── frame_dataset_samples_with_annotations/      # Representative sample frames & annotations
│   ├── 1_0000.png, 1.json                       # Sample frame and annotation #1
│   ├── 185_0000.png, 185.json                   # Sample frame and annotation #2
│   ├── 641_0000.png, 641.json                   # Sample frame and annotation #3
│   ├── 3015_0000.png, 3015.json                 # Sample frame and annotation #4
│   └── 3030_0000.png, 3030.json                 # Sample frame and annotation #5
├── figure4.png                                  # Overview of the proposed framework
├── MI2RL_logo.png                               # Institution/Lab logo
└── README.md
```

---

### Dataset & Annotations

- **Sample Data (`frame_dataset_samples_with_annotations/`)**: Representative frame images (`*_0000.png`) and corresponding manual annotations (`*.json`) are provided in this repository for verification and testing purposes[cite: 1].
- **Anatomical Keypoints & Gait Phases**: Each annotated frame contains three anatomical landmarks (**lower third of the tibia**, **calcaneus**, and **5th metatarsal head**) along with one of four gait-cycle phases (**initial contact**, **mid-stance**, **toe-off**, or **mid-swing**).
- **Full Dataset & Raw Videos**: Due to large file sizes and repository storage constraints, the complete processed frame dataset and the underlying raw gait videos are not publicly hosted here, but can be obtained from the corresponding author upon reasonable request.

---

### Usage

1. **Rat Detection (ROI Extraction)**
   ```bash
   cd rat_detection
   python train.py        # Train the rat detection model
   python inference.py    # Run inference to extract rat bounding boxes
   ```

2. **Keypoint & Gait-Phase Estimation**
   ```bash
   cd keypointRCNN
   python train.py        # Train the Keypoint R-CNN model
   python inference.py    # Predict keypoints, gait phases, and ankle angles
   ```

---

### Publications

---

### Author Affiliations

- **Youngjae Kim**† — Department of Biomedical Engineering (AMIST) & Department of Convergence Medicine, Asan Medical Center, University of Ulsan College of Medicine, Seoul, Republic of Korea  <provbs36@gmail.com>
- **Won Sun Lee**†, MD — Department of Orthopedic Surgery, Asan Medical Center, University of Ulsan College of Medicine, Seoul, Republic of Korea
- **Min-Young Jo** — Department of Orthopedic Surgery, Asan Medical Center, University of Ulsan College of Medicine, Seoul, Republic of Korea  
- **Chae-Min Ryu**, PhD — Center for Cell Therapy, Asan Medical Center, Seoul, Republic of Korea  
- **Hyunna Lee**, PhD* — Bigdata Research Center, Asan Institute for Life Science, Asan Medical Center, Seoul, Republic of Korea <hyunnalee@gmail.com>  
- **Jae-Kwang Kim**, MD, PhD* — Department of Orthopedic Surgery, Asan Medical Center, University of Ulsan College of Medicine, Seoul, Republic of Korea <orth4535@gmail.com>  

† Equal contribution · *Corresponding author
