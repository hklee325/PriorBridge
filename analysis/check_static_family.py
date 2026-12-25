"""Numerical illustration of the static-family construction and the fixed-A derivative."""
import torch


def verify(seed=43):
    rng = torch.Generator().manual_seed(seed)
    def draw(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float64)

    e = draw(6, 8).requires_grad_()
    w = draw(8, 8).requires_grad_()
    a = draw(6, 6).softmax(dim=1)
    context, readout = draw(11, 1, 8), draw(8)
    ident = torch.eye(6, dtype=e.dtype)

    def output(c):
        normalized = torch.nn.functional.layer_norm(c + context, (8,))
        return torch.nn.functional.gelu(normalized) @ readout

    for source, target in ((a, ident), (ident, a)):
        c = e + source @ e @ w.T
        replacement = c.detach()
        reconstructed = replacement + target @ replacement @ torch.zeros_like(w).T
        torch.testing.assert_close(output(c), output(reconstructed), rtol=0, atol=0)

    c = e + a @ e @ w.T
    g = draw(6, 8)
    de, dw = torch.autograd.grad((g * c).sum(), (e, w))
    torch.testing.assert_close(de, g + a.T @ g @ w)
    torch.testing.assert_close(dw, g.T @ a @ e)


if __name__ == "__main__":
    verify()
    print("Static-family construction and two analytic gradients agree in float64.")
