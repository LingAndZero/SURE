import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
import torch
import clip


class MCM:

    def __init__(self,args,model, ID_labels, device,preprocess=None,):
        self.model_name = args.model
        self.model = model
        self.model.eval()
        self.device = device
        self.preprocess = preprocess

        prompts = [f"a photo of a {label}" for label in ID_labels]

        if self.model_name in ["align", "altclip", "groupvit"]:
            text_inputs_pos = self.preprocess(text=prompts, padding=True, return_tensors="pt").to(self.device)
            self.text_features = self.model.get_text_features(**text_inputs_pos)
        else:
            text_inputs_pos = torch.cat([clip.tokenize(f"{c}") for c in prompts]).to(self.device)
            self.text_features = self.model.encode_text(text_inputs_pos)
        self.text_features /= self.text_features.norm(dim=-1, keepdim=True)
       

        self.t = 1


    @torch.no_grad()
    def eval(self, data_loader):

        result = []
        
        for (images, _) in tqdm(data_loader):
            images = images.to(self.device)
            if self.model_name in ["align","altclip","groupvit"]:
                image_features  = self.model.get_image_features(pixel_values=images)
            else :
                image_features=  self.model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            
            output = image_features @ self.text_features.T

            smax = (F.softmax(output / self.t, dim=1)).data.cpu().numpy()
            output = np.max(smax, axis=1)

            result.append(output)

        return np.concatenate(result)
