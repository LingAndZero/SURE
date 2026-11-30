import os
import numpy as np
from torchvision import datasets, transforms
from PIL import Image

def get_dataset(dataset,preprocess):
    train_dataset = None
    test_dataset = None
    
  
    if dataset == "cifar10":
        from torchvision.datasets import CIFAR10
        train_dataset = CIFAR10("./data/cifar10", train=True, transform=preprocess, download=True)
        test_dataset = CIFAR10("./data/cifar10", train=False, transform=preprocess, download=True)
    elif dataset == "cifar100":
        from torchvision.datasets import CIFAR100
        train_dataset = CIFAR100("./data/cifar100", train=True, transform=preprocess, download=True)
        test_dataset = CIFAR100("./data/cifar100", train=False, transform=preprocess, download=True)
    elif dataset == "imagenet":
        train_dataset = datasets.ImageFolder(root='./data/ImageNet-1k/imagenet/train', transform=preprocess)
        test_dataset = datasets.ImageFolder(root='./data/ImageNet-1k/imagenet/val', transform=preprocess)
    elif dataset == "imagenetv2":
        test_dataset = datasets.ImageFolder(root='./data/imagenet-v2/imagenetv2-matched-frequency-format-val', transform=preprocess)
    elif dataset == "imagenet_sketch":
        test_dataset = datasets.ImageFolder(root='./data/imagenet-sketch/sketch', transform=preprocess)
    elif dataset == "car196":
        test_dataset = ImageFolderWithoutLabels(root='./data/car196/cars_test', transform=preprocess)
    elif dataset == "bird200":
        test_dataset = datasets.ImageFolder(root='./data/cub200/test', transform=preprocess)
    elif  dataset == "food101":
        test_dataset = datasets.ImageFolder(root='./data/food101/images', transform=preprocess)
    elif dataset == "pet37":
        test_dataset = datasets.ImageFolder(root='./data/pet', transform=preprocess)
    elif dataset == "inat":
        test_dataset = datasets.ImageFolder(root='./data/iNaturalist', transform=preprocess)
    elif dataset == "sun":
        test_dataset = datasets.ImageFolder(root='./data/SUN', transform=preprocess)
    elif dataset == "places":
        test_dataset = datasets.ImageFolder(root='./data/Places', transform=preprocess)
    elif dataset == "textures":
        test_dataset = datasets.ImageFolder(root='./data/dtd/images', transform=preprocess)
    elif dataset == "ninco":
        test_dataset = datasets.ImageFolder(root='./data/ninco', transform=preprocess)
    elif dataset == "openimage_o":
        test_dataset = datasets.ImageFolder(root='./data/openimage_o', transform=preprocess)
    elif dataset == "imagenet_o":   
        test_dataset = datasets.ImageFolder(root='./data/imagenet-o', transform=preprocess)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return train_dataset, test_dataset


class ImageFolderWithoutLabels(datasets.VisionDataset):
    def __init__(self, root, transform=None):
       
        self.root_dir = root
        self.transform = transform
        
        self.image_paths = []
        supported_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
        for f in os.listdir(root):
            path = os.path.join(root, f)
            if os.path.isfile(path) and f.lower().endswith(supported_formats):
                self.image_paths.append(path)

    def __len__(self):
       
        return len(self.image_paths)

    def __getitem__(self, idx):
       
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')


        if self.transform:
            image = self.transform(image)
        return image, 0