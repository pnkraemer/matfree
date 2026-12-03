"""Test the partial Cholesky decompositions."""

from matfree import low_rank, test_util
from matfree.backend import linalg, np, prng, testing
from matfree.backend.typing import Callable


def case_cholesky_partial():
    return low_rank.cholesky_partial


def case_cholesky_partial_pivot():
    return low_rank.cholesky_partial_pivot


@testing.parametrize("seed", [1, 2, 3])
def case_cholesky_partial_pivot_random(seed):
    def cholesky(mat_el, *, nrows, rank):
        chol = low_rank.cholesky_partial_pivot_random(
            mat_el, nrows=nrows, blocks=rank, block_size=1
        )
        return lambda *params: chol(prng.prng_key(seed), *params)

    return cholesky


@testing.parametrize("n", [5])
@testing.parametrize_with_cases("cholesky", cases=".", prefix="case_cholesky")
def test_full_rank_cholesky_reconstructs_matrix(cholesky, n):
    key_eig, key_mat = prng.split(prng.prng_key(2))

    cov_eig = 1.0 + prng.uniform(key_eig, shape=(n,), dtype=float)
    cov = test_util.hermitian_matrix_from_eigenvalues(cov_eig, key_mat)

    approximation, _info = cholesky(lambda i, j: cov[i, j], nrows=n, rank=n)()

    tol = 10 * np.finfo_eps(approximation.dtype)
    assert np.allclose(approximation @ approximation.T, cov, atol=tol, rtol=tol)


@testing.parametrize("n", [4])
@testing.parametrize("rank", [4])
@testing.parametrize_with_cases("cholesky", cases=".", prefix="case_cholesky")
def test_output_the_right_shapes(cholesky: Callable, n, rank):
    key_eig, key_mat = prng.split(prng.prng_key(1))

    cov_eig = 0.1 + prng.uniform(key_eig, shape=(n,))
    cov = test_util.hermitian_matrix_from_eigenvalues(cov_eig, key_mat)

    approximation, _info = cholesky(lambda i, j: cov[i, j], nrows=n, rank=rank)()
    assert approximation.shape == (n, rank)


@testing.parametrize("n", [10])
def test_full_rank_nopivot_matches_cholesky(n):
    key_eig, key_mat = prng.split(prng.prng_key(2))
    cov_eig = 0.01 + prng.uniform(key_eig, shape=(n,), dtype=float)
    cov = test_util.hermitian_matrix_from_eigenvalues(cov_eig, key_mat)
    reference = linalg.cholesky(cov)

    # Sanity check: pivoting should definitely not satisfy this:
    cholesky_p = low_rank.cholesky_partial_pivot(
        lambda i, j: cov[i, j], nrows=n, rank=n
    )
    received, _info = cholesky_p()
    assert not np.allclose(received, reference)

    # But without pivoting, we should get there!
    cholesky = low_rank.cholesky_partial(lambda i, j: cov[i, j], nrows=n, rank=n)
    received, _info = cholesky()
    assert np.allclose(received, reference, atol=1e-6)


@testing.parametrize("n", [10])
@testing.parametrize("rank", [5])
def test_pivoting_improves_the_estimate(n, rank):
    key_eig, key_mat = prng.split(prng.prng_key(1))

    cov_eig = 0.1 + prng.uniform(key_eig, shape=(n,))
    cov = test_util.hermitian_matrix_from_eigenvalues(cov_eig, key_mat)

    def element(i, j):
        return cov[i, j]

    nopivot, _info = low_rank.cholesky_partial(element, nrows=n, rank=rank)()
    pivot, _info = low_rank.cholesky_partial_pivot(element, nrows=n, rank=rank)()

    error_nopivot = linalg.matrix_norm(cov - nopivot @ nopivot.T, which="fro")
    error_pivot = linalg.matrix_norm(cov - pivot @ pivot.T, which="fro")
    assert error_pivot < error_nopivot


@testing.parametrize("seed", [1, 2, 3])
@testing.parametrize("block_size", [1, 2])
@testing.parametrize("dtype", [float, complex])
def test_random_pivoting_is_stable_beyond_the_numerical_rank(seed, block_size, dtype):
    """Factor a rank-4 matrix with rank 8.

    The later pivot blocks are numerically singular, and the default
    regularisation must keep the factorisation stable for all block sizes
    and for complex matrices.
    """
    n, rank_matrix = 8, 4
    key_mat, key_chol = prng.split(prng.prng_key(seed))
    cov_eig = np.concatenate(
        [1.0 + np.arange(rank_matrix), np.zeros((n - rank_matrix,))]
    )
    cov = test_util.hermitian_matrix_from_eigenvalues(cov_eig, key_mat, dtype=dtype)

    cholesky = low_rank.cholesky_partial_pivot_random(
        lambda i, j: cov[i, j], nrows=n, blocks=n // block_size, block_size=block_size
    )
    approximation, info = cholesky(key_chol)

    assert info["success"]
    assert len(set(info["pivots"][:rank_matrix].tolist())) == rank_matrix
    received = approximation @ approximation.T.conj()
    test_util.assert_allclose(received, cov)
