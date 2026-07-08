# MSAD-HoVerNet

Official implementation of **MSAD-HoVerNet: Multi-Scale Adaptive Decoding HoVerNet for Zero-Shot Myocardial Nuclei Segmentation**.

MSAD-HoVerNet is a zero-shot cross-domain nuclei segmentation framework designed for myocardial histopathology images. The method improves the generalization capability of HoVerNet under domain shifts by introducing multi-scale adaptive feature extraction and dynamic decoding strategies.

The code structure and running procedures are consistent with the original HoVerNet framework.

---

## Installation and Usage

Please follow the official HoVerNet repository for environment setup, dataset preparation, training, and inference procedures:

HoVerNet official repository:

https://github.com/vqdang/hover_net


The implementation of MSAD-HoVerNet can be directly integrated into the HoVerNet framework by replacing the corresponding network modules.

---

## Pretrained Model

The pretrained MSAD-HoVerNet model weights can be downloaded from:

Google Drive:

https://drive.google.com/file/d/1VEkXZVO-soAPSqEHSaLhmu9pHKgsGVQY/view?usp=sharing


After downloading, please place the weight file into the corresponding checkpoint directory following the HoVerNet folder structure.

---

## Dataset

The datasets used in this study are publicly available datasets.

For myocardial pathology evaluation, the dataset is not publicly available due to privacy and ethical restrictions.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{MSADHoVerNet,
  title={Zero-shot generalization of nuclei segmentation to unseen myocardial pathology via adaptive decoding},
  author={},
  journal={},
  year={2026}
}
