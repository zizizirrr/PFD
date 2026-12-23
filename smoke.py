"""CPU check using synthetic features, without a dataset or a host checkout."""
import torch
from pfd import PFD

def check():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    module = PFD()
    x = torch.randn(2, 256, 8, 9)
    target = torch.randint(0, 2, (2, 16, 18))
    target[:, :2] = 255
    module.bank.update(x, target)
    classifier = torch.nn.Conv2d(256, 2, 1).requires_grad_(False)
    module.eval()
    with torch.no_grad():
        y = module(x, classifier=classifier)
    assert y.shape == x.shape and torch.isfinite(y).all()
    print('PFD smoke OK', tuple(y.shape))

if __name__ == '__main__':
    check()
