"""Drive ordered learner updates with at most one rollout batch prefetched."""

import logging


logger = logging.getLogger(__name__)

CHECKPOINT_CADENCES = ("completed-iteration", "job-local", "slime-zero-based")


def checkpoint_due(iteration, *, first, stop, interval, cadence="completed-iteration"):
    """Select checkpoint IDs on completed iterations, or reproduce an older run's numbering."""
    if cadence == "completed-iteration":
        count = iteration
    elif cadence == "job-local":
        count = iteration - first + 1
    elif cadence == "slime-zero-based":
        count = iteration + 1
    else:
        raise ValueError(f"Unknown checkpoint cadence: {cadence}")
    return bool(interval) and (iteration == stop - 1 or count % interval == 0)


def run_pipelined(
    first, stop, *, generate, wait, prepare_next, enter_training, train_step,
    save_due, save_model, publish_policy, cancel, save_cursor=None, clear_memory=None,
    prefetch=True,
):
    """Train updates in [first, stop). A publication receives the outstanding rollout, if any.

    prepare_next closes Spark admissions before the next batch can be prefetched.
    enter_training then transfers the Sparks to the learner while the Mac serves that batch.
    """
    if first >= stop:
        raise ValueError("Expected at least one learner update")
    pending = None
    publish_policy(first, pending)
    try:
        for iteration in range(first, stop):
            if pending is None:
                pending = generate(iteration)
            batch = wait(iteration, pending)
            pending = None
            save = save_due(iteration)
            if save and save_cursor is not None:
                # The rollout manager's cursor moves as soon as it starts the next batch.
                # The saved cursor becomes resumable when Megatron commits this iteration.
                save_cursor(iteration)
            prepare_next(iteration)
            if prefetch and iteration + 1 < stop:
                pending = generate(iteration + 1)
            enter_training(iteration)
            train_step(iteration, batch)
            if save:
                save_model(iteration)
            if clear_memory is not None:
                clear_memory()
            publish_policy(iteration + 1, pending)
    except BaseException:
        if pending is not None:
            try:
                cancel(pending)
            except Exception:
                logger.exception("Could not cancel the outstanding rollout")
        raise
