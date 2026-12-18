
# Deep learning-based ankle angle and gait-cycle estimation in a rat sciatic nerve injury model

<p align="center"><img src='./MI2RL_logo.png' width="440" height="150"></p>

- **Institution**: Asan Medical Center, South Korea  
- **Project**: Deep learning-based ankle angle and gait-cycle estimation in a rat sciatic nerve injury model  

<p align="center"><img src='./figure4.png'></p>

---

### Overview

The pipeline consists of three models:

| Stage | Model | Task |
|---|---|---|
| 1 | Faster R-CNN | Rat detection and ROI extraction (1024 × 1024) |
| 2 | Keypoint R-CNN | Detection of three hind-limb keypoints and ankle angle calculation |
| 3 | ResNet-18 | Gait cycle classification (initial contact, mid-stance, toe-off, mid-swing) |

The Keypoint R-CNN and the ResNet-18 classifier are trained together and are both included in `keypointRCNN/`.

---

### Repository Structure

```text
DL_AA_prediction/
├── rat_detection/                               # Stage 1: Rat ROI detection (Faster R-CNN)
│   ├── dataset.py                               
│   ├── train.py                                 
│   ├── inference.py                             
│   └── main.py                                  
├── keypointRCNN/                                # Stage 2-3: Keypoint detection (Keypoint R-CNN) & gait cycle classification (ResNet-18)
│   ├── dataloader.py                            
│   ├── train.py                                 
│   └── inference.py                             
├── frame_dataset_samples_with_annotations/      # Representative sample frames & annotations
│   ├── 1_0000.png, 1.json                       # Sample frame and annotation #1
│   ├── 185_0000.png, 185.json                   # Sample frame and annotation #2
│   ├── 641_0000.png, 641.json                   # Sample frame and annotation #3
│   ├── 1072_0000.png, 1072.json                 # Sample frame and annotation #4
│   ├── 3015_0000.png, 3015.json                 # Sample frame and annotation #5
│   └── 3030_0000.png, 3030.json                 # Sample frame and annotation #6
├── figure4.png                                  # Overview of the proposed framework
├── MI2RL_logo.png                               
└── README.md
```

---

### Requirements

- Python 3.10
- PyTorch 2.0.0, torchvision 0.15 (CUDA 11.8)
- numpy < 2, opencv-python, pillow, matplotlib, tqdm

```bash
pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
pip install "numpy<2" opencv-python pillow matplotlib tqdm
```

---

### Dataset & Annotations

- **Sample Data (`frame_dataset_samples_with_annotations/`)**: Representative ROI frame images (`*_0000.png`, 1024 × 1024) and corresponding manual annotations (`*.json`) are provided in this repository for verification and testing purposes.
- **Anatomical Keypoints & Gait Cycles**: Each annotated frame contains three anatomical landmarks (**lower third of the tibia**, **calcaneus**, and **5th metatarsal head**) along with one of four gait cycles (**initial contact**, **mid-stance**, **toe-off**, or **mid-swing**).
- **Full Dataset & Raw Videos**: Due to large file sizes and repository storage constraints, the complete processed frame dataset and the underlying raw gait videos are not publicly hosted here, but can be obtained from the corresponding author upon reasonable request.

---

### Usage

1. **Rat Detection (ROI Extraction)**
   ```bash
   cd rat_detection
   python train.py        # Train the rat detection model (Faster R-CNN)
   python inference.py    # Run inference to extract rat bounding boxes
   ```
   ROIs (1024 × 1024) are cropped around the center of the bounding box with the highest confidence score and used as input for the next stage.

2. **Keypoint Detection & Gait Cycle Classification**
   ```bash
   cd keypointRCNN
   python train.py        # Train the Keypoint R-CNN and the ResNet-18 gait cycle classifier

   # Predict keypoints, ankle angles, and gait cycles from ROI images
   python inference.py --input_dir roi_images --output_dir results \
       --keypoint_weights keypoint_rcnn.pth \
       --classifier_weights classifier_resnet18.pth
   ```
   Add `--save_images` to also save images with the predicted keypoints, ankle angle, and gait cycle drawn on them.  
   For example, the sample frames can be used as input: `--input_dir ../frame_dataset_samples_with_annotations`

---

### Publications

---

### Author Affiliations

- **Youngjae Kim**† — Department of Biomedical Engineering (AMIST) & Department of Convergence Medicine, Asan Medical Center, University of Ulsan College of Medicine, Seoul, Republic of Korea
  <provbs36@gmail.com>
- **Won Sun Lee**†, MD — Department of Orthopedic Surgery, Asan Medical Center, University of Ulsan College of Medicine, Seoul, Republic of Korea
- **Min-Young Jo** — Department of Orthopedic Surgery, Asan Medical Center, University of Ulsan College of Medicine, Seoul, Republic of Korea  
- **Chae-Min Ryu**, PhD — Center for Cell Therapy, Asan Medical Center, Seoul, Republic of Korea  
- **Hyunna Lee**, PhD* — Bigdata Research Center, Asan Institute for Life Science, Asan Medical Center, Seoul, Republic of Korea <hyunnalee@gmail.com>  
- **Jae-Kwang Kim**, MD, PhD* — Department of Orthopedic Surgery, Asan Medical Center, University of Ulsan College of Medicine, Seoul, Republic of Korea <orth4535@gmail.com>  

† Equal contribution · *Corresponding author
