# Brain Tumor Segmentation (Hybrid Deep Learning)

A hybrid deep learning framework for **brain tumor segmentation from MRI scans**, combining CNNs, Transformers, and GANs to achieve high accuracy and refined boundaries.

---

## Overview

This project integrates multiple architectures to capture both **local spatial features** and **global contextual information**:

- **U-Net** → Core segmentation backbone  
- **EfficientNetV2-S** → Strong feature extraction  
- **Transformer** → Captures global dependencies  
- **GAN (Pix2Pix)** → Refines segmentation boundaries  

The hybrid approach improves segmentation performance compared to standalone models.

---

## Architecture

![Architecture](assets/Architecture.png)

---

## Datasets

- BraTS 2020 Dataset:  
  https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation  

![BraTS Dataset sample](assets/brats_gif3_patient50.gif)  

- Figshare Brain Tumor Dataset:  
  https://www.kaggle.com/datasets/ashkhagan/figshare-brain-tumor-dataset 

![Figshare Dataset sample](assets/figshare_gif4_patients.gif)

---

## Results

- Results on BraTS 2020 Dataset: 
![BraTS segmentation](graphs/Already_in_ppt/BraTSResults.png)

- Results on Figshare Brain Tumor Dataset: 
![Figshare segmentation](graphs/Already_in_ppt/FigShareResults.png)

- Evaluated on **BraTS 2020** and **Figshare datasets**
- Metrics used:
  - Dice Score
  - IoU (Intersection over Union)

✅ GAN-based post-processing improves boundary accuracy and visual quality.

---

## Tech Stack

- Python
- PyTorch
- OpenCV
- NumPy / Matplotlib

---