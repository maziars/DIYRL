# ALFWorld measurements

## Starter configuration checks

A clean clone rendered all four inventories for Qwen3-4B and Qwen3.5-4B with both short and full settings. The 16 commands passed the trainer argument parser. Each assigned four routing slots to every learner Spark. The two Mac inventories also selected their configured generator and one batch of async lookahead. Forty explicit placement combinations and five worker-capacity cases passed separately. To rerun the recipe tests in the trainer environment, use `python3 -m unittest discover -s tests -p test_release_recipes.py`. [Starter inventories and commands](../recipes/README.md) · [Regression tests](../tests/test_release_recipes.py)

## Release candidate hardware

All four Qwen3-4B starter placements completed two optimizer updates and saved checkpoint 2 with their default schedules and four generation slots per Spark. Each batch used two prompts × two samples. The joint runs used short lab inventories with the real worker addresses. After substituting those addresses, the shipped Mac templates produced identical trainer commands. The Studio advertised two additional slots for these checks.

| Setup | Evidence |
|---|---|
| One Spark without a Mac, Qwen3-4B-Instruct-2507 | The `one-spark.toml` starter served all 16 replies in each update on CUDA. The 394 and 396 scored tokens had zero policy lag. Collection took 7.03 s and 8.19 s. The CUDA scheduler released and rebuilt its cache, and the learner restored its optimizer on each pass. Host-wide memory in use peaked at 101.83 GiB. |
| Two Sparks without a Mac, Qwen3-4B-Instruct-2507 | The unmodified placement defaults in `two-sparks.toml` gave each Spark four generation slots. Both Sparks trained and each generated eight model replies per update. All 786 scored tokens used the current policy. Rollout collection took 7.06 s and 7.50 s. The same CUDA schedulers released and rebuilt their caches, and both ranks saved optimizer checkpoint 2. |
| One Spark and a Studio, Qwen3-4B-Instruct-2507 | The `one-spark-mac.toml` starter used bounded async with four Spark slots and two Studio slots. On the first update each generated eight replies, with 391 scored tokens at lag zero. The Studio completed all 16 replies for update 2 during lookahead, with 460 scored tokens at lag one. After policy publication, the learner waited 0.000184 s for the already collected batch. The Studio refreshed twice in the same MLX process. |
| Two Sparks and a Studio, Qwen3-4B-Instruct-2507 | All three generators served the first batch under the default bounded-async schedule. Spark A generated four replies, Spark B eight, and the Studio four. All 394 scored tokens used the current policy. The Studio generated all 16 follow-up batch replies at lag one (458 scored tokens). The learner’s wait for that batch after publication was 0.000152 s. The NAS held both Spark receipts, all four optimizer shards and both rollout files. |

These measurements came from historical trainer images. The reported collection times cover two short updates with an 8,192-token context. Use the same checkpoint, prompts, rollout settings and image for hardware comparisons. [Reproduce the short runs](../recipes/README.md#short-4b-topology-check)

## Clean install and optimizer resume

The v0.1.0 release checks use the trainer compiled from the public sources. On one Spark the check starts from the original Qwen3 weights, trains two colocated updates and saves checkpoint 2. A new container then reads that checkpoint from shared storage, checks the restored actor and optimizer, consumes the next four trajectories and saves checkpoint 3. The two-Spark check loads a previously saved two-rank checkpoint and exercises generation, training and saving across both GPUs. The release includes a machine-readable report with the build, per-check results and limits of the comparison. [v0.1.0 source-build results](https://github.com/maziars/DIYRL/releases/tag/v0.1.0) · [Resume a short recipe](../recipes/README.md#inspect-and-resume)

## Two Sparks with or without a Studio generator

Two Spark learners ran two synchronous Qwen3.5-4B updates with two prompts, two samples, up to four actions, two generation slots per Spark and Spark-local environments. With Spark-only generation, rollout collection took 24.64 and 24.68 seconds. Adding a Studio with two slots gave 24.8 and 17.4 seconds. The Studio served 16 of 30 turns in the joint case. These are single observations per configuration, and each batch had only four trajectories. A separate resume from the Spark-generated checkpoint matched all 426 initial actor tensors and completed the third optimizer update. [Matched smoke setup](../recipes/README.md#short-4b-topology-check)

## Other hardware checks

A one-Spark fixed-batch comparison against a Dressage baseline matched all 320 exported tensors at the two inspected checkpoints. A six-task frozen-policy evaluation of the base and two short-trained policies returned 0/6 for each. It checks the agent, tool and environment interfaces across all six task families. [Frozen-policy evaluation](heldout.md) · [Training reward history](training-history.json)
