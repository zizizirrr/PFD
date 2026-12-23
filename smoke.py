"""CPU checks for the shared and EORSSD full-PFD inference paths."""
import torch
from pfd import PFD
from hosts.EORSSD.model.pfd import PFD as EORSSDPFD


def check(cls=PFD):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    module = cls()
    x = torch.randn(2, 256, 8, 9)
    target = torch.randint(0, 2, (2, 16, 18))
    target[:, :2] = 255
    module.bank.update(x, target)
    classifier = torch.nn.Conv2d(256, 2, 1).requires_grad_(False)
    module.eval()
    # Recreate the recovery endpoint with the original forward path:
    # multiplying sigmoid(0) by 2 gives a unit residual scale.
    legacy = cls(alpha=2.0, fixed_gate=None).eval()
    legacy.load_state_dict(module.state_dict(), strict=True)
    legacy.refine_gate.register_forward_hook(
        lambda layer, args, logits: torch.zeros_like(logits)
    )

    def reject_gate(*args):
        raise AssertionError("Fixed inference must bypass the spatial gate")

    module.refine_gate.register_forward_pre_hook(reject_gate)
    with torch.no_grad():
        recovered = legacy(x, classifier=classifier)
        expected = x + 0.16 * (recovered - x)
        y = module(x, classifier=classifier)
        assert y.shape == x.shape and torch.isfinite(y).all()
        torch.testing.assert_close(y, expected, atol=2e-6, rtol=1e-5)
        module.fixed_gate = 0.0
        assert torch.equal(module(x, classifier=classifier), x)
    print(cls.__module__, "fixed 0.16 OK", tuple(y.shape))


if __name__ == '__main__':
    check()
    check(EORSSDPFD)
