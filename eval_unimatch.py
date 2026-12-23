import argparse
import torch
import yaml
from pathlib import Path
from orsi_common import ORSITest, Scores, save_result
from model.semseg.deeplabv3plus import DeepLabV3Plus
from model.pfd import PFD

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='../UniMatch-main/dataset/ORSI-4199')
    p.add_argument('--config',default='configs/ORSSD.yaml')
    p.add_argument('--baseline',default='exp/cross_framework/UniMatch/baseline/best.pth')
    p.add_argument('--pfd',default='exp/cross_framework/UniMatch/pfd_v6/best_pfd.pth')
    p.add_argument('--output',default='exp/orsi4199/UniMatch')
    p.add_argument('--expected',type=int,default=2199)
    a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text()); device=torch.device('cuda')
    host=DeepLabV3Plus(cfg).to(device)
    b=torch.load(a.baseline,map_location='cpu'); host.load_state_dict({(k[7:] if k.startswith('module.') else k):v for k,v in b['model'].items()},strict=True)
    host.eval().requires_grad_(False)
    ckpt=torch.load(a.pfd,map_location='cpu'); pfd=PFD(channels=256,num_classes=2,num_prototypes=4,alpha=0.3).to(device)
    pfd.load_state_dict({(k[7:] if k.startswith('module.') else k):v for k,v in ckpt['pfd'].items()},strict=True)
    pfd.eval().requires_grad_(False)
    ds=ORSITest(a.root,a.expected);off,on=Scores(),Scores()
    with torch.inference_mode():
        for i in range(len(ds)):
            im,mask,_=ds[i];im=im.unsqueeze(0).to(device)
            feat=host.extract_features(im)
            off.add(host.classifier(feat),mask)
            refined=pfd.refine(feat,classifier=host.classifier)
            on.add(host.classifier(refined),mask)
            if (i+1)%100==0:print('[UniMatch] {}/{}'.format(i+1,len(ds)),flush=True)
    save_result(a.output,'UniMatch',off,on,dict(baseline=a.baseline,pfd=a.pfd),a.expected)
if __name__=='__main__':main()
