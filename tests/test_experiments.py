from tau_fu.experiments import (
    RecoveryConfig,
    RetrievalConfig,
    SoftmaxRecoveryConfig,
    run_low_rank_recovery,
    run_retrieval_attention,
    run_softmax_recovery,
)


def test_low_rank_recovery_experiment_smoke() -> None:
    config = RecoveryConfig(
        seed=7,
        train_size=256,
        test_size=128,
        sequence_length=4,
        embedding_dim=8,
        teacher_rank=3,
        initial_rank=1,
        final_rank=3,
        ridge=1e-7,
        pretrain_steps=5,
        finetune_steps=5,
        batch_size=32,
        learning_rate=1e-2,
    )

    records = run_low_rank_recovery(config)
    methods = {record.method for record in records}

    assert "fixed_initial" in methods
    assert "tau_fu_explicit_global" in methods
    assert "tau_fu_cg_global" in methods
    assert len(records) >= 8
    random_rec = next(r for r in records if r.method == "random_append")
    assert "line_step" in random_rec.metrics


def test_softmax_recovery_experiment_smoke() -> None:
    config = SoftmaxRecoveryConfig(
        seed=9,
        train_size=128,
        test_size=64,
        sequence_length=4,
        embedding_dim=8,
        teacher_rank=3,
        initial_rank=1,
        final_rank=3,
        ridge=1e-5,
        stats_size=64,
        pretrain_steps=5,
        batch_size=32,
        learning_rate=1e-2,
        teacher_scale=3.0,
        temperature=1.0,
        include_hybrid_append=True,
        include_finetune=True,
        include_auto_rank=True,
        finetune_steps=2,
    )

    records = run_softmax_recovery(config)
    methods = {record.method for record in records}

    assert "fixed_initial" in methods
    assert "tau_fu_explicit_global_grid" in methods
    assert "tau_fu_cg_global_grid" in methods
    assert "tau_fu_target_fisher_global_grid" in methods
    assert "tau_fu_hybrid_fisher_global_grid" in methods
    assert "tau_fu_hybrid_fisher_fixed_lambda_global_grid" in methods
    assert "tau_fu_hybrid_fisher_best_global_grid" in methods
    assert "tau_fu_hybrid_fisher_best_append_grid" in methods
    assert "tau_fu_hybrid_fisher_best_global_grid_finetuned" in methods
    assert "tau_fu_hybrid_fisher_best_append_grid_finetuned" in methods
    assert "tau_fu_explicit_global_auto_energy_95_grid" in methods
    assert "tau_fu_hybrid_fisher_global_auto_energy_95_grid" in methods
    best_rec = next(r for r in records if r.method == "tau_fu_hybrid_fisher_best_global_grid")
    assert best_rec.metrics["selected_by"] == "heldout_train_val_kl"
    assert len(records) >= 5


def test_retrieval_attention_experiment_smoke() -> None:
    config = RetrievalConfig(
        seed=11,
        train_size=96,
        test_size=48,
        sequence_length=4,
        embedding_dim=6,
        initial_rank=1,
        final_rank=3,
        ridge=1e-5,
        stats_size=48,
        pretrain_steps=4,
        finetune_steps=1,
        batch_size=24,
        learning_rate=1e-2,
    )

    records = run_retrieval_attention(config)
    methods = {record.method for record in records}

    assert "fixed_initial" in methods
    assert "gradient_c_append_grid" in methods
    assert "tau_fu_cg_global_grid" in methods
    assert "tau_fu_target_fisher_global_grid" in methods
    assert "tau_fu_hybrid_fisher_global_grid" in methods
    assert "tau_fu_hybrid_fisher_fixed_lambda_global_grid" in methods
    assert "tau_fu_hybrid_fisher_best_global_grid" in methods
    assert "tau_fu_hybrid_fisher_best_global_grid_finetuned" in methods
    best_rec = next(r for r in records if r.method == "tau_fu_hybrid_fisher_best_global_grid")
    assert best_rec.metrics["selected_by"] == "heldout_train_val_kl"
    assert all("test_query_top1_after" in record.metrics for record in records)
