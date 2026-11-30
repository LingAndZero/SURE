# SURE: Semantic Uncertainty-Aware Refinement of Negative Labels for Reliable Zero-Shot OOD Detection

This repository contains the source code for the paper "SURE: Semantic Uncertainty-Aware Refinement of Negative Labels for Reliable Zero-Shot OOD Detection".

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download datasets

- In-distribution dataset: ImageNet-1k
- OOD datasets: iNaturalist, SUN, Places, Textures, OpenImages-O, ImageNet-O, NINCO

- Download the datasets and put them in the `data` folder.Modify the address configuration under utils/dataset.py when necessary.

### 3. Run the code

```bash
python ood_eval.py 
```
```
usage: ood_eval.py [-h] [--ind_dataset IND_DATASET]
                   [--ood_dataset OOD_DATASET [OOD_DATASET ...]] [--model MODEL]
                   [--gpu GPU] [--random_seed RANDOM_SEED] [--bs BS]
                   [--ood_method OOD_METHOD]

options:
  -h, --help            show this help message and exit
  --ind_dataset IND_DATASET
                        ID dataset
  --ood_dataset OOD_DATASET [OOD_DATASET ...]
                        OOD dataset list
  --model MODEL         Model type
  --gpu GPU             GPU id to use.
  --random_seed RANDOM_SEED
                        Random seed
  --bs BS               Batch size
  --ood_method OOD_METHOD
                        OOD detection method
```