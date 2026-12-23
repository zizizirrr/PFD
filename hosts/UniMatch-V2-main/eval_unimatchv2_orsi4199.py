import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from unimatchv2_pfd_adapter_orsi4199 import FrozenUniMatchV2
from model.pfd import PFD
from orsi_common import ORSITest,Scores,save_result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='../UniMatch-main/dataset/ORSI-4199')
    p.add_argument('--baseline',default='exp/cross_framework/UniMatchV2/baseline/best.pth')
    p.add_argument('--pfd',default='exp/cross_framework/UniMatchV2/pfd_v6/best_pfd.pth')
    p.add_argument('--output',default='exp/orsi4199/UniMatchV2');p.add_argument('--expected',type=int,default=2199)
    a=p.parse_args();device=torch.device('cuda')
    host=FrozenUniMatchV2(a.baseline).to(device).eval().requires_grad_(False)
    ckpt=torch.load(a.pfd,map_location='cpu')
    if Path(ckpt['baseline_path']).resolve()!=Path(a.baseline).resolve():raise ValueError('Checkpoint baseline mismatch')
    pfd=PFD(channels=256,num_classes=2,num_prototypes=4,alpha=0.3).to(device)
    pfd.load_state_dict(ckpt['pfd'],strict=True);pfd.eval().requires_grad_(False)
    ds=ORSITest(a.root,a.expected);off,on=Scores(),Scores();parity=0.
    def classifier(f256):return host.host.head.scratch.output_conv(host.from_pfd(f256))
    with torch.inference_mode():
        for i in range(len(ds)):
            im,mask,_=ds[i];im=im.unsqueeze(0).to(device)
            h,w=im.shape[-2:];padded=F.pad(im,(0,(-w)%14,0,(-h)%14))
            f64=host.extract_features(padded);f256=host.to_pfd(f64)
            base=F.interpolate(classifier(f256),size=padded.shape[-2:],mode='bilinear',align_corners=True)
            native=host(padded)
            if native.shape[-2:]!=padded.shape[-2:]:native=F.interpolate(native,size=padded.shape[-2:],mode='bilinear',align_corners=True)
            err=(base-native).abs().max().item();parity=max(parity,err)
            if err>1e-5:raise RuntimeError('UniMatchV2 native parity mismatch {} {}'.format(i,err))
            refined=pfd.refine(f256,classifier=classifier)
            on_logits=F.interpolate(classifier(refined),size=padded.shape[-2:],mode='bilinear',align_corners=True)
            off.add(base[:,:,:h,:w],mask);on.add(on_logits[:,:,:h,:w],mask)
            if (i+1)%100==0:print('[UniMatchV2] {}/{}'.format(i+1,len(ds)),flush=True)
    print('Native parity max error',parity)
    save_result(a.output,'UniMatchV2',off,on,dict(baseline=a.baseline,pfd=a.pfd),a.expected)
if __name__=='__main__':main()
