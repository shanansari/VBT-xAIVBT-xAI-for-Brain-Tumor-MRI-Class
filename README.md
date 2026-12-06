<div align="center">

# VBT-xAI

### Framework of CBAM-EfficientNet and Vision Transformer Representations for Explainable Brain Tumor MRI Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

Official code for the paper *"Framework of CBAM-EfficientNet and Vision Transformer Representations for Explainable Brain Tumor MRI Classification"* (under review). Method details and results are described in the paper.

## Repository layout

```text
VBT-xAI_BrainTumor-MRI_Br35H/
├── notebooks/
│   └── VBT-xAI_Br35H_end_to_end.ipynb
├── src/
│   ├── model.py
│   ├── losses.py
│   ├── metrics.py
│   ├── br35h_data.py
│   └── xai_faithfulness_eval.py
├── results/
├── requirements.txt
├── LICENSE
└── README.md
```

## Requirements

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended. The notebook was developed on Google Colab.

## Datasets

The datasets are not redistributed in this repository. Download them from their original sources and follow their licences and terms of use.

| Dataset | Source | Reference |
|---|---|---|
| Br35H :: Brain Tumor Detection 2020 | [Kaggle](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) | Hamada, 2020 [1] |
| Br35H expert tumor annotations | [GitHub](https://github.com/AhmedHamada0/Brain-Tumor-Detection-Dataset) | Hamada, 2020 [1] |
| Figshare brain tumor dataset | [Figshare](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) | Cheng, 2017 [2]; Cheng et al., 2015 [3]; Cheng et al., 2016 [4] |
| Brain Tumor MRI Dataset | [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) | Nickparvar, 2021 [5] |
| BraTS 2020 | [CBICA, UPenn](https://www.med.upenn.edu/cbica/brats2020/data.html) | Menze et al., 2015 [6]; Bakas et al., 2017 [7]; Bakas et al., 2018 [8] |

**Dataset references**

1. A. Hamada, "Br35H :: Brain Tumor Detection 2020," Kaggle, 2020. https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection
2. J. Cheng, "Brain tumor dataset," figshare, 2017. https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
3. J. Cheng, W. Huang, S. Cao, R. Yang, W. Yang, Z. Yun, Z. Wang, and Q. Feng, "Enhanced performance of brain tumor classification via tumor region augmentation and partition," *PLoS ONE*, vol. 10, no. 10, e0140381, 2015. https://doi.org/10.1371/journal.pone.0140381
4. J. Cheng, W. Yang, M. Huang, W. Huang, J. Jiang, Y. Zhou, R. Yang, J. Zhao, Y. Feng, Q. Feng, and W. Chen, "Retrieval of brain tumors by adaptive spatial pooling and Fisher vector representation," *PLoS ONE*, vol. 11, no. 6, e0157112, 2016. https://doi.org/10.1371/journal.pone.0157112
5. M. Nickparvar, "Brain Tumor MRI Dataset," Kaggle, 2021. https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
6. B. H. Menze, A. Jakab, S. Bauer, J. Kalpathy-Cramer, K. Farahani, J. Kirby, et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," *IEEE Transactions on Medical Imaging*, vol. 34, no. 10, pp. 1993–2024, 2015. https://doi.org/10.1109/TMI.2014.2377694
7. S. Bakas, H. Akbari, A. Sotiras, M. Bilello, M. Rozycki, J. S. Kirby, et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features," *Scientific Data*, vol. 4, 170117, 2017. https://doi.org/10.1038/sdata.2017.117
8. S. Bakas, M. Reyes, A. Jakab, S. Bauer, M. Rempfler, A. Crimi, et al., "Identifying the best machine learning algorithms for brain tumor segmentation, progression assessment, and overall survival prediction in the BRATS challenge," arXiv:1811.02629, 2018. https://arxiv.org/abs/1811.02629

## Usage

Open `notebooks/VBT-xAI_Br35H_end_to_end.ipynb` and run the cells in order. Set the dataset, checkpoint and results paths in the configuration cell. A Kaggle API token is needed to download the Kaggle datasets.

## Citation

If you use this code, please cite:

```bibtex
@article{afzal2026vbtxai,
  title   = {Framework of {CBAM}-{EfficientNet} and Vision Transformer Representations
             for Explainable Brain Tumor {MRI} Classification},
  author  = {Afzal, Zeshan and Nauman, Muhammad and Aslam, Saba and
             Sid'El Moctar, Sidi Mohamed and Rasool, Abdur and Bunterngchit, Chayut},
  journal = {Under review},
  year    = {2026}
}
```

Please also cite the datasets you use (see above).

## License

Code released under the [MIT License](LICENSE). The datasets are subject to their own licences.

## Contact

Zeshan Afzal (shanansari@gmail.com)
