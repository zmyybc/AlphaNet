import math

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")
from alphanet.ops.scalarization import _FusedScalarizationMLP

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def reference(S, frame, W, b, v, c, i, j):
    outputs = []
    for index in (i, j):
        p = torch.bmm(frame.transpose(1, 2), S[index]).transpose(1, 2)
        t = torch.stack((p[..., 0], p[..., 1].square(), p[..., 2]), -1)
        hidden = F.silu(F.linear(t, W, b))
        outputs.append(
            (F.linear(hidden, v[None, :], c).squeeze(-1) + p[..., 0]) / math.sqrt(S.shape[2])
        )
    return tuple(outputs)


def fused(S, frame, W, b, v, c, i, j, inference_only=False):
    return _FusedScalarizationMLP.apply(
        S.contiguous(),
        frame.contiguous(),
        i.contiguous(),
        j.contiguous(),
        W.contiguous(),
        b.contiguous(),
        v.contiguous(),
        c.contiguous(),
        1 / math.sqrt(S.shape[2]),
        inference_only,
    )


def inputs(E, H, noncontiguous=False):
    torch.manual_seed(42)
    S = (
        torch.randn(5, H, 3, device="cuda").transpose(1, 2)
        if noncontiguous
        else torch.randn(5, 3, H, device="cuda")
    )
    frame = torch.randn(E, 3, 3, device="cuda") * 0.2
    W = torch.randn(H // 4, 3, device="cuda") * 0.2
    b = torch.randn(H // 4, device="cuda") * 0.2
    v = torch.randn(H // 4, device="cuda") * 0.2
    c = torch.randn(1, device="cuda") * 0.2
    values = [x.requires_grad_() for x in (S, frame, W, b, v, c)]
    i = torch.randint(5, (E,), device="cuda")
    j = torch.randint(5, (E,), device="cuda")
    return values, i, j


@pytest.mark.parametrize(
    "E,H,noncontiguous", [(0, 8, False), (7, 8, False), (19, 28, True), (33, 176, False)]
)
def test_first_and_second_derivatives(E, H, noncontiguous):
    values, i, j = inputs(E, H, noncontiguous)
    g = [torch.randn(E, H, device="cuda", requires_grad=True) for _ in range(2)]
    cotangents = [torch.randn_like(x) for x in values]
    outputs, gradients, second = [], [], []
    for fn in (reference, fused):
        out = fn(*values, i, j)
        first = torch.autograd.grad(out, values, grad_outputs=g, create_graph=True)
        double = torch.autograd.grad(first, values + g, grad_outputs=cotangents, allow_unused=True)
        outputs.append(out)
        gradients.append(first)
        second.append(double)
    for pairs in (zip(*outputs), zip(*gradients), zip(*second)):
        for a, b in pairs:
            if a is None:
                assert b is None or torch.count_nonzero(b) == 0
            else:
                assert b is not None
                torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-5)


@pytest.mark.parametrize("E,H", [(0, 8), (19, 28), (33, 176)])
def test_geometry_only_backward(E, H):
    values, i, j = inputs(E, H, noncontiguous=True)
    g = [torch.randn(E, H, device="cuda") for _ in range(2)]
    expected = torch.autograd.grad(reference(*values, i, j), values[:2], grad_outputs=g)
    actual = torch.autograd.grad(
        fused(*values, i, j, inference_only=True), values, grad_outputs=g, allow_unused=True
    )
    for a, b in zip(expected, actual[:2]):
        torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-5)
    assert all(x is None for x in actual[2:])
    first = torch.autograd.grad(
        fused(*values, i, j, inference_only=True), values, grad_outputs=g, create_graph=True
    )
    assert all(x is not None for x in first)


def test_fp64_reference_gradcheck():
    values, i, j = inputs(2, 8)
    values = tuple(x.detach().double().requires_grad_() for x in values)

    def fn(*args):
        return reference(*args, i, j)

    assert torch.autograd.gradcheck(fn, values, fast_mode=True)
    assert torch.autograd.gradgradcheck(fn, values, fast_mode=True)


def test_missing_output_gradient():
    values, i, j = inputs(11, 28)
    out = fused(*values, i, j)[0]
    first = torch.autograd.grad(out.sum(), values, create_graph=True)
    loss = sum(x.square().sum() for x in first)
    assert all(
        torch.isfinite(x).all()
        for x in torch.autograd.grad(loss, values, allow_unused=True)
        if x is not None
    )


def test_second_directional_finite_difference():
    values, i, j = inputs(7, 8)
    direction = [torch.randn_like(x) * 0.1 for x in values]
    cotangents = [torch.randn(7, 8, device="cuda") for _ in range(2)]
    out = fused(*values, i, j)
    first = torch.autograd.grad(out, values, grad_outputs=cotangents, create_graph=True)
    hv = torch.autograd.grad(first, values, grad_outputs=direction, allow_unused=True)
    eps = 0.002
    samples = []
    for sign in (-1, 1):
        shifted = [(x + sign * eps * d).detach().requires_grad_() for x, d in zip(values, direction)]
        samples.append(torch.autograd.grad(fused(*shifted, i, j), shifted, grad_outputs=cotangents))
    for h, minus, plus in zip(hv, *samples):
        if h is not None:
            torch.testing.assert_close(h, (plus - minus) / (2 * eps), rtol=0.015, atol=2e-4)


@pytest.mark.parametrize("E,H", [(0, 8), (13, 28), (37, 176)])
def test_vector_message_derivatives(E, H):
    from alphanet.ops.message import fused_vector_message

    torch.manual_seed(3)
    values = [
        torch.randn(5, 3 * H, device="cuda", requires_grad=True),
        torch.randn(5, 3, H, device="cuda", requires_grad=True),
        torch.randn(E, 3 * H, device="cuda", requires_grad=True),
        torch.randn(E, 3, device="cuda", requires_grad=True),
        torch.rand(E, 1, device="cuda", requires_grad=True),
    ]
    edges = torch.randint(5, (2, E), device="cuda")
    g = torch.randn(5, 3, H, device="cuda", requires_grad=True)
    vectors = [torch.randn_like(x) for x in values]
    results = []
    for enabled in (False, True):
        x, vec, radial, direction, mask = values
        if enabled:
            y = fused_vector_message(x, vec, radial, direction, edges, mask)
        else:
            _, x2, x3 = (x[edges[0]] * radial).split(H, -1)
            message = (
                vec[edges[0]] * (x2 / math.sqrt(3))[:, None, :] + x3[:, None, :] * direction[:, :, None]
            ) / math.sqrt(H)
            y = torch.zeros_like(vec).index_add(0, edges[1], message * mask[:, :, None])
        first = torch.autograd.grad(y, values, grad_outputs=g, create_graph=True)
        second = torch.autograd.grad(first, values + [g], grad_outputs=vectors, allow_unused=True)
        results.append((y, first, second))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=3e-4, atol=2e-5)
    for stage in (1, 2):
        for a, b in zip(results[0][stage], results[1][stage]):
            if a is None:
                assert b is None or torch.count_nonzero(b) == 0
            else:
                torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-5)


@pytest.mark.parametrize("E,H,D", [(0, 8, 3), (13, 28, 1), (19, 176, 3)])
def test_gather_product_derivatives(E, H, D):
    from alphanet.ops.message import fused_gather_product

    torch.manual_seed(7)
    values = [
        torch.randn(5, H, device="cuda", requires_grad=True),
        torch.randn(E, H, device="cuda", requires_grad=True),
        torch.randn(E, D, device="cuda", requires_grad=True),
    ]
    edges = torch.randint(5, (2, E), device="cuda")
    g = torch.randn(5, D, H, device="cuda", requires_grad=True)
    vectors = [torch.randn_like(x) for x in values]
    results = []
    for fused_path in (False, True):
        x, b, c = values
        if fused_path:
            y = fused_gather_product(x, b, c, edges)
        else:
            message = (b[:, None, :] * c[:, :, None]) * x[edges[0]][:, None, :]
            y = x.new_zeros(5, D, H).index_add(0, edges[1], message)
        first = torch.autograd.grad(y, values, grad_outputs=g, create_graph=True)
        second = torch.autograd.grad(first, values + [g], grad_outputs=vectors, allow_unused=True)
        results.append((y, first, second))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=3e-4, atol=2e-5)
    for stage in (1, 2):
        for a, b in zip(results[0][stage], results[1][stage]):
            if a is None:
                assert b is None or torch.count_nonzero(b) == 0
            else:
                torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-5)
