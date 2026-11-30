import torch
import clip

import torch


class ProcessorTransform:
    def __init__(self, processor):
        self.processor = processor
    
    def __call__(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs['pixel_values'].squeeze(0)


def get_model(args):
   
    model,preprocess = None, None
    if args.model == "vit":
        model, preprocess = clip.load("ViT-B/16")
    elif args.model == "rn50x16":
        model, preprocess = clip.load("RN50x16")
    elif args.model == "vitl":
        model, preprocess = clip.load("ViT-L/14")
    elif args.model == "vitb32":
        model, preprocess = clip.load("ViT-B/32")
    elif args.model == "resnet":
        model, preprocess = clip.load("RN50")
    elif args.model == "align":
        from transformers import AlignModel, AutoProcessor
        model = AlignModel.from_pretrained("kakaobrain/align-base")
        preprocess = AutoProcessor.from_pretrained("kakaobrain/align-base")
        preprocess = ProcessorTransform(preprocess)
    elif args.model == "altclip":
        from transformers import AltCLIPModel, AutoProcessor
        model = AltCLIPModel.from_pretrained("BAAI/AltCLIP")
        preprocess = AutoProcessor.from_pretrained("BAAI/AltCLIP")
        preprocess = ProcessorTransform(preprocess)
    elif args.model == "groupvit":
        from transformers import GroupViTModel, AutoProcessor
        model = GroupViTModel.from_pretrained("nvidia/groupvit-gcc-yfcc")
        preprocess = AutoProcessor.from_pretrained("nvidia/groupvit-gcc-yfcc")
        preprocess = ProcessorTransform(preprocess)


    return model,preprocess


