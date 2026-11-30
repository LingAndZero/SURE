import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
import torch
import clip
import json
from utils.class_names import subspace_templates,prompt_templates
import os
from torch.linalg import eigh 
import time
class SURE:

    def __init__(self,args,model, ID_labels, device,preprocess=None,
                neg_topk=0.15,
                emb_batchsize=1000,
                prompt_idx_pos=85,
                prompt_idx_neg=85,
                gamma=0.1,
                dump_neg=False,
                load_dump_neg=False,
                pencentile=0.95,
                ngroup=20,
                wordnet_database="./txtfiles/",
                txt_exclude='noun.person.txt,noun.quantity.txt,noun.group.txt,noun.shape.txt,noun.state.txt,adj.pert.txt',
                 ):
        
        self.model_name = args.model
        self.model = model
        self.model.eval()
        self.device = device
        self.preprocess = preprocess
        self.gamma = gamma
        self.ngroup = ngroup
        self.ind_dataset = args.ind_dataset
        
        ps = self.generate_subspace(ID_labels)
        
        if prompt_idx_pos is None:
            prompt_idx_pos = -1
        prompts = [prompt_templates[prompt_idx_pos].format(c) for c in ID_labels]
        with torch.no_grad():
            if self.model_name in ["align", "altclip", "groupvit"]:
                text_inputs_pos = preprocess(text=prompts, padding=True, return_tensors="pt").to(device)
                self.text_features_pos = self.model.get_text_features(**text_inputs_pos).to(torch.float32)
            else:
                text_inputs_pos = torch.cat([clip.tokenize(f"{c}") for c in prompts]).to(self.device)
                self.text_features_pos = self.model.encode_text(text_inputs_pos).to(torch.float32)
            self.text_features_pos /= self.text_features_pos.norm(dim=-1, keepdim=True)

        self.pos_sim = self.text_features_pos @ self.text_features_pos.T
                
        self.neg_words = []
        if not load_dump_neg or not os.path.exists(os.path.join("cache", self.model_name, args.ind_dataset, "neg_embedding", "neg_dump.pth")):
            txtfiles = os.listdir(wordnet_database)
            if txt_exclude:
                file_names = txt_exclude.split(',')
              
                for file in file_names:
                    txtfiles.remove(file)
            words_noun = []
            simple_noun_words = []
            words_adj = []
            if prompt_idx_neg is None:
                prompt_idx_neg = -1
            prompt_templete = dict(
                    adj='This is a {} photo',
                    noun=prompt_templates[prompt_idx_neg],
                )
            dedup = dict()
            for file in txtfiles:
                filetype = file.split('.')[0]
                if filetype not in prompt_templete:
                    continue
                with open(os.path.join(wordnet_database, file), 'r') as f:
                    lines = f.readlines()
                    for line in lines:
                        if line.strip() in dedup:
                            continue
                        dedup[line.strip()] = None
                        if filetype == 'noun':
                            self.neg_words.append(line.strip())
                            simple_noun_words.append(line.strip())
                            words_noun.append(prompt_templete[filetype].format(line.strip()))
                        elif filetype == 'adj':
                            self.neg_words.append(line.strip())
                            words_adj.append(prompt_templete[filetype].format(line.strip()))
                        else:
                            raise TypeError


            if self.model_name in ["align", "altclip", "groupvit"]:
                
                text_inputs_neg_noun = preprocess(text=words_noun, padding=True, return_tensors="pt")
                text_inputs_neg_adj = preprocess(text=words_adj, padding=True, return_tensors="pt")
                
                noun_length = len(words_noun)
                adj_length = len(words_adj)
                
                all_words = words_noun + words_adj
                
                with torch.no_grad():
                    self.text_features_neg = []
                    for i in range(0, len(all_words), emb_batchsize):
                        batch_texts = all_words[i : i + emb_batchsize]
                        batch_inputs = preprocess(text=batch_texts, padding=True, return_tensors="pt").to(self.device)
                        x = self.model.get_text_features(**batch_inputs)
                        self.text_features_neg.append(x)
                    
                    self.text_features_neg = torch.cat(self.text_features_neg, dim=0)
                    self.text_features_neg /= self.text_features_neg.norm(dim=-1, keepdim=True)
            else:
                text_inputs_neg_noun = torch.cat([clip.tokenize(f"{c}") for c in words_noun]).to(self.device)
                text_inputs_neg_adj = torch.cat([clip.tokenize(f"{c}") for c in words_adj]).to(self.device)
                text_inputs_neg = torch.cat([text_inputs_neg_noun, text_inputs_neg_adj], dim=0)
                noun_length=len(text_inputs_neg_noun)
                adj_length = len(text_inputs_neg_adj)

                with torch.no_grad():
                    self.text_features_neg = []
                    for i in range(0, len(text_inputs_neg), emb_batchsize):
                        x = self.model.encode_text(text_inputs_neg[i : i + emb_batchsize])
                        self.text_features_neg.append(x)
                    self.text_features_neg = torch.cat(self.text_features_neg, dim=0)
                    self.text_features_neg /= self.text_features_neg.norm(dim=-1, keepdim=True)
            if dump_neg:
                tmp = self.text_features_neg.cpu()
                dump_dict=dict(neg_emb=tmp, noun_length=noun_length, adj_length=adj_length, neg_words=self.neg_words)
                os.makedirs(os.path.join("cache", self.model_name, args.ind_dataset, "neg_embedding"), exist_ok=True)
                torch.save(dump_dict, os.path.join("cache", self.model_name, args.ind_dataset, "neg_embedding", "neg_dump.pth"))
        else:
            dump_dict = torch.load(os.path.join("cache", self.model_name, args.ind_dataset, "neg_embedding", "neg_dump.pth"))
            self.text_features_neg = dump_dict['neg_emb'].to(self.device)
            noun_length = dump_dict['noun_length']
            adj_length = dump_dict['adj_length']
            self.neg_words = dump_dict['neg_words']

        with torch.no_grad():
            self.text_features_neg = self.text_features_neg.to(torch.float32)

         
            neg_sim = []
            t2 = self.text_features_pos @ ps  @ ps.T
            t2 /= t2.norm(dim=-1, keepdim=True)
            for i in range(0, noun_length, emb_batchsize):
                    end_idx = min(i + emb_batchsize, noun_length)
                   
                    t1 = self.text_features_neg[i: end_idx]  @ ps  @ ps.T
                    t1 /= t1.norm(dim=-1, keepdim=True)
                  
                    tmp = t1 @ t2.T


                    tmp = tmp.to(torch.float32)
                    sim = torch.quantile(tmp, q=pencentile, dim=-1)
                    maximum = torch.max(tmp, dim=1)[0]
                    sim[maximum > 0.95] = 1.0
                    neg_sim.append(sim)
            
            for i in range(0, adj_length, emb_batchsize):
                end_idx = min(noun_length + i + emb_batchsize, noun_length + adj_length)
                t1 = self.text_features_neg[i+noun_length: end_idx] @ ps @ ps.T
                t1 /= t1.norm(dim=-1, keepdim=True)
                tmp = t1 @ t2.T


                tmp = tmp.to(torch.float32)
                sim = torch.quantile(tmp, q=pencentile, dim=-1)
                maximum = torch.max(tmp, dim=1)[0]
                sim[maximum > 0.95] = 1.0
                neg_sim.append(sim)

               
            neg_sim = torch.cat(neg_sim, dim=0)

            neg_sim_noun = neg_sim[:noun_length]
            neg_sim_adj = neg_sim[noun_length:]
          

            text_features_neg_noun = self.text_features_neg[:noun_length]
            text_features_neg_adj = self.text_features_neg[noun_length:]

            ind_noun = torch.argsort(neg_sim_noun)
            ind_adj = torch.argsort(neg_sim_adj)

           

            ind_noun_top = ind_noun[0:int(len(ind_noun)*neg_topk)]          
            ind_adj_top = ind_adj[0:int(len(ind_adj)*neg_topk)]
            union_noun_indices = ind_noun_top
         
            self.text_features_neg = torch.cat([text_features_neg_noun[ind_noun_top],
                                                text_features_neg_adj[ind_adj_top]], dim=0)

            neg_words_noun = self.neg_words[:noun_length]
            neg_words_adj = self.neg_words[noun_length:]
            selected_neg_words_noun = [neg_words_noun[i] for i in ind_noun_top.cpu().numpy()]
            selected_neg_words_adj = [neg_words_adj[i] for i in ind_adj_top.cpu().numpy()]
            self.neg_words = selected_neg_words_noun + selected_neg_words_adj

            self.adj_start_idx = int(len(ind_noun) * neg_topk)
            self.noun_length = len(union_noun_indices)
            self.text_features_neg = self.text_features_neg.to(self.device).to(torch.float32)
            self.text_features_pos = self.text_features_pos.to(self.device).to(torch.float32)
    @torch.no_grad()
    def generate_subspace(self, ID_labels):
        
        f = open("utils/CuPL_prompts.json")
        prompts = json.load(f)
        clip_weights = []
        for classname in ID_labels:
            classname = classname.replace('_', ' ')
            
            template_texts = [t.format(classname) for t in subspace_templates]
            cupl_texts = prompts.get(classname, [])
            texts = template_texts + cupl_texts
            if self.model_name in ["align", "altclip", "groupvit"]:
                texts_token = self.preprocess(text=texts, padding=True, return_tensors="pt").to(self.device)
                class_embeddings = self.model.get_text_features(**texts_token)
            else:
                texts_token = clip.tokenize(texts, truncate=True).to(self.device)
                class_embeddings = self.model.encode_text(texts_token)
            
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embeddings = class_embeddings.mean(dim=0)
            class_embeddings /= class_embeddings.norm()

            clip_weights.append(class_embeddings)

        clip_weights = torch.stack(clip_weights, dim=1).to(self.device).to(torch.float32)

        ps ,ns = self.compute_spaces(clip_weights.T, DIM=int(clip_weights.shape[0]*0.5))
        return ps



    def compute_spaces(self, data_tensor, DIM):
        data_centered = data_tensor - data_tensor.mean(dim=0)
        cov = torch.mm(data_centered.T, data_centered) / (data_tensor.shape[0] - 1)
       
        eig_vals, eigen_vectors = eigh(cov)  
      
        idx = torch.argsort(eig_vals, descending=True)
        eig_vals = eig_vals[idx]
        eigen_vectors = eigen_vectors[:, idx]
        
        PS = eigen_vectors[:, :DIM]
        NS = eigen_vectors[:, DIM:]
        
        return PS, NS


    def grouping(self,pos, neg, ngroup=20, random_permute=True):
        group = ngroup
        drop = neg.shape[1] % ngroup
        if drop > 0:
            neg = neg[:, :-drop]
        if random_permute:
            SEED=0
            torch.manual_seed(SEED)
            torch.cuda.manual_seed(SEED)
            idx = torch.randperm(neg.shape[1])
            neg = neg.T
            negs = neg[idx].T.reshape(pos.shape[0], group, -1).contiguous()
        else:
            negs = neg.reshape(pos.shape[0], group, -1).contiguous()
        scores = []
        for i in range(group):
            full_sim = torch.cat([pos, negs[:, i, :]], dim=-1)
            full_sim = full_sim.softmax(dim=-1)
            neg_score = full_sim[:, pos.shape[1]:].sum(dim=-1)
            
            
            neg_sim =  negs[:, i, :].softmax(dim=-1)
            confidence_score = torch.sum(neg_sim.pow(self.gamma)*(1-neg_sim).pow(self.gamma), dim=1)
            
            pos_score =  -neg_score*confidence_score
            scores.append(pos_score.unsqueeze(-1))
        scores = torch.cat(scores, dim=-1)
        score = scores.mean(dim=-1)
    
        return score

    def get_sim(self,image_features):
        image_features = image_features.to(torch.float32)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        pos_sim = (100.0 * image_features @ self.text_features_pos.T)
        neg_sim = (100.0 * image_features @ self.text_features_neg.T)
        
        return pos_sim, neg_sim




    @torch.no_grad()
    def eval(self, data_loader):

        result = []
        
        for (images, _) in tqdm(data_loader):
            images = images.to(self.device)
           
            if self.model_name in ["align","altclip","groupvit"]:
                feature  = self.model.get_image_features(pixel_values=images)
            else :
                feature=  self.model.encode_image(images)
            feature /= feature.norm(dim=-1, keepdim=True)
            pos_sim,neg_sim = self.get_sim(feature)
            score= self.grouping(pos_sim, neg_sim, ngroup=self.ngroup).cpu().numpy()
           

            result.append(score)

        return np.concatenate(result)
