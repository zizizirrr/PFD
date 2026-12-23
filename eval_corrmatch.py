import argparse
from pathlib import Path
import torch,yaml
from corrmatch_pfd_adapter import FrozenCorrMatch
from model.pfd import PFD
from orsi_common import ORSITest,Scores,save_result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='../UniMatch-main/dataset/ORSI-4199')
    p.add_argument('--config',default='configs/orssd.yaml')
    p.add_argument('--baseline',default='exp/cross_framework/CorrMatch/baseline/resnet101_89.831.pth')
    p.add_argument('--pfd',default='exp/cross_framework/CorrMatch/pfd_v6/best_pfd.pth')
    p.add_argument('--output',default='exp/orsi4199/CorrMatch');p.add_argument('--expected',type=int,default=2199)
    a=p.parse_args();cfg=yaml.safe_load(Path(a.config).read_text()); device=torch.device('cuda')
    host=FrozenCorrMatch(cfg,a.baseline).to(device).eval().requires_grad_(False)
    ckpt=torch.load(a.pfd,map_location='cpu')
    if Path(ckpt['baseline_path']).name != Path(a.baseline).name:raise ValueError('Checkpoint baseline mismatch')
    pfd=PFD(channels=256,num_classes=2,num_prototypes=4,alpha=0.3).to(device)
    pfd.load_state_dict(ckpt['pfd'],strict=True);pfd.eval().requires_grad_(False)
    ds=ORSITest(a.root,a.expected);off,on=Scores(),Scores();parity=0.
    with torch.inference_mode():
        for i in range(len(ds)):
            im,mask,_=ds[i];im=im.unsqueeze(0).to(device)
            feats=host.extract_features(im);base=host.classify(feats,mask.shape)
            native=host(im)
            err=(native-base).abs().max().item();parity=max(parity,err)
            if err>1e-5:raise RuntimeError('Host parity mismatch at index {}: {}'.format(i,err))
            refined=pfd.refine(feats,classifier=host.classifier)
            off.add(base,mask);on.add(host.classify(refined,mask.shape),mask)
            if (i+1)%100==0:print('[CorrMatch] {}/{}'.format(i+1,len(ds)),flush=True)
    print('Native parity max error',parity)
    save_result(a.output,'CorrMatch',off,on,dict(baseline=a.baseline,pfd=a.pfd),a.expected)
if __name__=='__main__':main()
