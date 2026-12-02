"""Correctness tests for the custom kernels on every available backend.

    uv run pytest            # runs Metal on a Mac, CUDA on an NVIDIA box
"""
import pytest
import torch

from cudalab.kernels_api import get_kernels

BACKENDS = []
if torch.cuda.is_available():
    BACKENDS.append(("cuda", "cuda"))
if torch.backends.mps.is_available():
    BACKENDS.append(("metal", "mps"))

pytestmark = pytest.mark.skipif(not BACKENDS, reason="needs an NVIDIA or Apple GPU")


@pytest.fixture(params=BACKENDS, ids=[b for b, _ in BACKENDS])
def kd(request):
    backend, device = request.param
    K, _ = get_kernels(backend)
    return K, torch.device(device)


@pytest.mark.parametrize("n", [1, 31, 1000, 1_000_003])
def test_vector_add(kd, n):
    K, d = kd
    a, b = torch.randn(n, device=d), torch.randn(n, device=d)
    torch.testing.assert_close(K.vector_add(a, b), a + b)
    torch.testing.assert_close(K.vector_add_grid_stride(a, b), a + b)


@pytest.mark.parametrize("name", ["matmul_uncoalesced", "matmul_naive", "matmul_tiled"])
@pytest.mark.parametrize("shape", [(1, 1, 1), (33, 65, 17), (128, 128, 128), (300, 200, 170)])
def test_matmul(kd, name, shape):
    K, d = kd
    M, Kd, N = shape
    A, B = torch.randn(M, Kd, device=d), torch.randn(Kd, N, device=d)
    torch.testing.assert_close(getattr(K, name)(A, B), A @ B, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("name", ["sum_atomic", "sum_shared", "sum_warp"])
@pytest.mark.parametrize("n", [1, 255, 1 << 20, 1_000_003])
def test_reduction(kd, name, n):
    K, d = kd
    x = torch.randn(n, device=d)
    torch.testing.assert_close(getattr(K, name)(x).reshape(()), x.sum(), rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("shape", [(1, 1), (7, 33), (64, 1024), (16, 5000)])
def test_softmax(kd, shape):
    K, d = kd
    X = torch.randn(*shape, device=d) * 3
    torch.testing.assert_close(K.softmax(X), X.softmax(-1), rtol=1e-4, atol=1e-6)
