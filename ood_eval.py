import time
import argparse
import torch
import clip
import numpy as np
from torch.utils.data import DataLoader

from utils.class_names import CLASS_NAME
from utils.utils import fix_random_seed
from utils.dataset import get_dataset
from utils.metrics import cal_metric
from utils.model import get_model

def get_eval_options():
    parser = argparse.ArgumentParser()

    parser.add_argument("--ind_dataset", type=str, default="imagenet", help="ID dataset")
    parser.add_argument("--ood_dataset",type=str,nargs='+', default=["inat","sun","places","textures"],help="OOD dataset list")    
    parser.add_argument("--model", type=str, default="vit", help="Model type")
    parser.add_argument("--gpu", type=int, default=0, help="GPU id to use.")

    parser.add_argument("--random_seed", type=int, default=0, help="Random seed")
    parser.add_argument("--bs", type=int, default=256, help="Batch size")
    parser.add_argument("--ood_method", type=str, default="SURE", help="OOD detection method")

    args = parser.parse_args()
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    return args

if __name__ == "__main__":
    start_time = time.time()
    
    args = get_eval_options()
    fix_random_seed(args.random_seed)

    model, preprocess = get_model(args)
    _, ind_dataset = get_dataset(args.ind_dataset, preprocess)
    
    
    ind_loader = DataLoader(dataset=ind_dataset, batch_size=args.bs, pin_memory=True, num_workers=8, shuffle=False)
   
    ID_labels = CLASS_NAME[args.ind_dataset]

    

    if args.ood_method == "MCM":
        from ood_methods.mcm.mcm import MCM
        ood = MCM(args, model, ID_labels, args.device, preprocess=preprocess)
  
    elif args.ood_method == "SURE":
        from ood_methods.sure.sure import SURE
        ood = SURE(args,model, ID_labels, args.device,preprocess = preprocess)
   

    ind_scores = ood.eval(ind_loader)
    finish_time = time.time()
    print("Time: {}".format(finish_time - start_time))
    auc_list = []
    fpr_list = []
    result = []
    for ood_dataset_name in args.ood_dataset:
        start_time = time.time()
        print(ood_dataset_name)
        _, ood_dataset = get_dataset(ood_dataset_name,preprocess)
        ood_loader = DataLoader(dataset=ood_dataset, batch_size=args.bs, pin_memory=True, num_workers=8, shuffle=False)

        ood_scores = ood.eval(ood_loader)

        ind_labels = np.ones(ind_scores.shape[0])
        ood_labels = np.zeros(ood_scores.shape[0])

        labels = np.concatenate([ind_labels, ood_labels])
        scores = np.concatenate([ind_scores, ood_scores])

        auroc, aupr, fpr = cal_metric(labels, scores)
        auroc = float(auroc * 100)
        fpr = float(fpr * 100)
        auc = round(auroc, 2)
        fpr = round(fpr, 2)

        result.append("{:.2f}".format(auc))
        result.append("{:.2f}".format(fpr))
        auc = float(auc)
        fpr = float(fpr)
        auc_list.append(auc)
        fpr_list.append(fpr)
        print("AUROC:", auc)
        print("FPR:", fpr)
        end_time = time.time()
        print("Time: {}".format(end_time - start_time))

avg_auc = sum(auc_list) / len(auc_list)
avg_fpr = sum(fpr_list) / len(fpr_list)
avg_auc = round(avg_auc, 2)  
avg_fpr = round(avg_fpr, 2)
result.append("{:.2f}".format(avg_auc))
result.append("{:.2f}".format(avg_fpr))
print("& ".join(result))