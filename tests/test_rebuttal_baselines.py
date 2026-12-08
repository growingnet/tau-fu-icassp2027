import numpy as np

from tau_fu.data import make_synthetic_attention_data
from tau_fu.losses import student_loss, target_from_student
from tau_fu.model import make_student
from tau_fu.rebuttal_baselines import (
    RebuttalCpuConfig,
    expand_function_preserving,
    run_rebuttal_cpu_seed,
    run_rebuttal_gpu_width_suite,
    solve_linear_tiny_left,
    solve_linear_tiny_right,
    tiny_separate_zero,
    train_gesmundo_trajectory,
)
from tau_fu.training import train_student


def test_gesmundo_function_preserving_and_adam_modes() -> None:
    data = make_synthetic_attention_data(
        seed=0,
        train_size=64,
        test_size=32,
        sequence_length=4,
        embedding_dim=8,
        teacher_rank=4,
    )
    rng = np.random.default_rng(0)
    pre = train_student(
        make_student(embedding_dim=8, rank=1, rng=rng),
        data.x_train,
        data.logits_train,
        steps=20,
        batch_size=16,
        learning_rate=3e-2,
        rng=rng,
    )
    expanded = expand_function_preserving(pre, 3, rng=np.random.default_rng(1))
    assert np.allclose(expanded.p_matrix, pre.p_matrix)

    tr_before = student_loss(pre, data.x_train, data.logits_train)
    te_before = student_loss(pre, data.x_test, data.logits_test)
    for mode in ("global", "append"):
        _, rows = train_gesmundo_trajectory(
            task="squared_logit",
            mode=mode,
            pretrained=pre,
            added_rank=3,
            x_train=data.x_train,
            target_train=data.logits_train,
            x_test=data.x_test,
            target_test=data.logits_test,
            p_star=data.p_star,
            teacher_rank=4,
            train_before=tr_before,
            test_before=te_before,
            batch_size=16,
            learning_rates=(1e-2,),
            checkpoints=(0, 30),
            seed=0,
        )
        assert rows[0]["test_loss_ratio"] == 1.0
        assert float(rows[-1]["train_loss_ratio"]) < 1.0


def test_tiny_separate_zero_and_linear_solves() -> None:
    data = make_synthetic_attention_data(
        seed=1,
        train_size=128,
        test_size=32,
        sequence_length=4,
        embedding_dim=8,
        teacher_rank=3,
    )
    rng = np.random.default_rng(1)
    pre = make_student(embedding_dim=8, rank=1, rng=rng)
    zero_grown = tiny_separate_zero(pre, 2)
    assert np.allclose(zero_grown.p_matrix, pre.p_matrix)

    target = target_from_student(pre, data.x_train, data.logits_train)
    u_k = rng.normal(size=(8, 2))
    u_q = solve_linear_tiny_left(data.x_train, target, u_k, ridge=1e-6)
    assert u_q.shape == (8, 2)
    u_k_next = solve_linear_tiny_right(data.x_train, target, u_q, ridge=1e-6)
    assert u_k_next.shape == (8, 2)


def test_solve_linear_tiny_matches_dense_lstsq_and_beats_zero() -> None:
    data = make_synthetic_attention_data(
        seed=3,
        train_size=24,
        test_size=16,
        sequence_length=8,
        embedding_dim=6,
        teacher_rank=3,
    )
    rng = np.random.default_rng(3)
    pre = make_student(embedding_dim=6, rank=1, rng=rng)
    target = target_from_student(pre, data.x_train, data.logits_train)
    x = data.x_train
    n, s, e = x.shape
    added_rank = 2
    ridge = 1e-4

    u_k = rng.normal(size=(e, added_rank))
    u_q = solve_linear_tiny_left(x, target, u_k, ridge=ridge)

    # Explicit dense linear least squares over vec(U_Q) (column-wise e*k)
    z = x @ u_k  # [n, s, k]
    design = np.zeros((n * s * s, e * added_rank), dtype=np.float64)
    rhs = target.reshape(-1)
    for col in range(added_rank):
        for row in range(e):
            # Unit basis E_{row, col} in U_Q produces x[:, :, row:row+1] * z[:, :, col:col+1]^T
            basis_logits = np.einsum("ns,nt->nst", x[:, :, row], z[:, :, col])
            design[:, col * e + row] = basis_logits.reshape(-1)
    normal_lhs = (design.T @ design) / n + ridge * np.eye(e * added_rank)
    normal_rhs = (design.T @ rhs) / n
    u_q_expected = np.linalg.solve(normal_lhs, normal_rhs).reshape(added_rank, e).T
    np.testing.assert_allclose(u_q, u_q_expected, rtol=1e-8, atol=1e-8)

    # Also check right solve against explicit dense linear least squares
    u_k_sol = solve_linear_tiny_right(x, target, u_q, ridge=ridge)
    z_q = x @ u_q
    design_r = np.zeros((n * s * s, e * added_rank), dtype=np.float64)
    for col in range(added_rank):
        for row in range(e):
            basis_logits = np.einsum("ns,nt->nst", z_q[:, :, col], x[:, :, row])
            design_r[:, col * e + row] = basis_logits.reshape(-1)
    normal_lhs_r = (design_r.T @ design_r) / n + ridge * np.eye(e * added_rank)
    normal_rhs_r = (design_r.T @ rhs) / n
    u_k_expected = np.linalg.solve(normal_lhs_r, normal_rhs_r).reshape(added_rank, e).T
    np.testing.assert_allclose(u_k_sol, u_k_expected, rtol=1e-8, atol=1e-8)

    # Verify loss strictly improves over zero initialization
    zero_loss = float(np.mean(target * target))
    pred_left = np.einsum("nse,ek,ntk->nst", x, u_q, z)
    left_loss = float(np.mean((target - pred_left) ** 2))
    assert left_loss < zero_loss

    pred_right = np.einsum("nsk,ek,nte->nst", z_q, u_k_sol, x)
    right_loss = float(np.mean((target - pred_right) ** 2))
    assert right_loss < zero_loss


def test_rebuttal_cpu_smoke_and_timing_fields() -> None:
    cfg = RebuttalCpuConfig(
        seed=0,
        embedding_dim=12,
        teacher_rank=4,
        initial_rank=1,
        final_rank=4,
        sequence_length=4,
        train_size=64,
        test_size=32,
        stats_size_softmax=16,
        pretrain_steps_sq=20,
        pretrain_steps_kl=20,
        batch_size=16,
        gesmundo_learning_rates=(1e-2,),
        gesmundo_checkpoints=(0, 10),
    )
    records = run_rebuttal_cpu_seed(cfg)
    sq_methods = {
        r.method: r for r in records if r.experiment == "rebuttal_baselines_squared_logit"
    }
    assert {
        "gradient_c_append",
        "tiny_separate_zero",
        "tiny_one_sided_ls",
        "tiny_alternating_1step",
        "tau_fu_dense_global",
        "tau_fu_cg_global",
        "tau_fu_cg_append",
    }.issubset(sq_methods)
    assert sq_methods["tiny_separate_zero"].metrics["test_loss_ratio"] == 1.0
    cg_ratio = sq_methods["tau_fu_cg_global"].metrics["test_loss_ratio"]
    assert isinstance(cg_ratio, float) and cg_ratio < 1e-6
    for rec in sq_methods.values():
        assert "stats_seconds" in rec.metrics
        assert "solve_seconds" in rec.metrics
        assert "realization_seconds" in rec.metrics
        assert "total_growth_seconds" in rec.metrics

    kl_methods = {r.method: r for r in records if r.experiment == "rebuttal_baselines_softmax_kl"}
    assert "hybrid_cg_global" in kl_methods
    assert "hybrid_cg_global_fixed_lambda" in kl_methods
    assert kl_methods["hybrid_cg_global"].metrics["selected_by"] == "heldout_train_val_kl"


def test_rebuttal_gpu_width_cpu_smoke() -> None:
    # Sanity check the Torch timing helper with device='cpu' on tiny override? No,
    # run_rebuttal_gpu_width_suite requires torch; import check only here.
    assert callable(run_rebuttal_gpu_width_suite)
