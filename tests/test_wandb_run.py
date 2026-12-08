from tau_fu.wandb_run import finish_wandb, log_record, start_wandb


def test_disabled_wandb_is_a_noop() -> None:
    run = start_wandb(enabled=False, project="tau-fu", config={"seed": 0}, name="test")
    assert run is None
    log_record(
        run, experiment="cg_scalability", method="cg_none", seed=0, metrics={"iterations": 1}
    )
    finish_wandb(run)
