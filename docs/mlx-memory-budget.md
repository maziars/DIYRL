# Choosing MLX memory limits for long rollouts

Start with [automatic admission](../experiments/qwen35_mlx/serving.md#automatic-studio-cache-sizing). The worker sizes the shared prefix cache and the private request budget at first model activation. Long prompts still need a private buffer when they hit a shared prefix. The controller queues requests that do not fit.

If you have measured a different split on your hardware, you can specify both pools and a reserve. This checks the total against available RAM and the Metal working-set limit. It avoids rejecting a feasible split solely because the private budget exceeds an automatically derived share.

## Select the sizing rule

All options below are for the unquantized Qwen3.5-4B BF16 Studio worker with `--max-total-tokens auto`. Values in positions are token counts. Values in GiB use 1,073,741,824 bytes per GiB.

| Worker options | Result |
|---|---|
| No additional options | Keep the automatic plan. It uses 75% of the smaller of available RAM and the Metal limit, then accounts for fixed costs and four equal KV allowances. |
| `--auto-kv-token-cap N` | Apply the same upper bound to each automatic pool. |
| `--shared-kv-tokens S --private-kv-tokens P --finish-pool-writes` | Preserve the v0.3.2 explicit checks, including the automatic private ceiling. |
| Explicit pair above plus `--kv-reserve-gib R` | Check both pools and the chosen reserve together. No separate automatic private ceiling applies. |
| Explicit pair above plus `--kv-budget-gib B` | Also cap the entire plan, including the reserve, at B GiB. The reserve is 24 GiB unless `--kv-reserve-gib` is supplied. |

The last two options can be combined. The effective budget is the smallest of available RAM, Metal's recommended working set and any explicit total cap. A cap cannot increase either hardware limit. Do not mix exact pools with the common automatic cap or a numeric `--max-total-tokens`. Exact pools require completed shared writes. The shared pool must be a multiple of 512 positions. The worker verifies the context, configured slots and actual model layout. Private positions need no 512-position rounding.

## Reproduce a measured setup

The example uses the [Mac installation and token setup](training-reference.md#run-generation-on-a-mac-studio) and a 256 GiB Studio. The matching training job uses a 66,560-position server context. Its actor context cap is 65,536 positions and its per-call output cap is 1,024 tokens. The native server still enforces its own input and total limits. Use a separate worker cache on local storage.

```bash
SGLANG_MLX_CACHE_LIMIT_GB=8 "$MLX_PYTHON" -m diyrl.generation.worker \
  --sglang-python "$MLX_PYTHON" --checkpoint-cache "$POLICY_CACHE" \
  --token-file "$GENERATION_TOKEN_FILE" --host "$STUDIO_IP" --port 8910 \
  --enable-prefix-cache --qwen35-prefill-block 512 --slots 64 --recurrent-slots 256 \
  --context-length 66560 --max-total-tokens auto --finish-pool-writes \
  --shared-kv-tokens 2097152 --private-kv-tokens 1055750 --kv-reserve-gib 16 \
  --timeout 1200 --trajectory-timeout 3600
```

The 16 GiB reserve and 8 GiB recycling allowance are choices for this profile. The environment variable controls reusable MLX allocation buffers. It is separate from the prefix cache. The worker defaults to 4 GiB of recycled buffers when the variable is unset.

The [planner](../diyrl/generation/mlx_capacity.py) estimates two copies of the model files for hot reload, all live recurrent states and snapshots, the recycling allowance, one shared KV pool and three private-sized allowances. The last three cover live private KV, growth and temporary copy work. Each attention position costs 32 KiB, and each recurrent state including its convolution history costs 49.125 MiB.

| Component | Example cost |
|---|---:|
| Two copies of the 8,411,557,504-byte export | 15.668 GiB |
| 64 live states and 256 snapshots | 15.352 GiB |
| MLX recycling limit | 8 GiB |
| Shared KV | 64 GiB |
| Private KV including two temporary allowances | 96.657 GiB |
| Added reserve | 16 GiB |
| Total using exact byte counts | **231,580,458,240 bytes (215.676 GiB)** |

At 218.94 GiB available and a 240 GiB Metal limit, the original private ceiling was 1,025,521 positions. The new total check admits the requested 1,055,750 private positions with about 3.26 GiB spare beyond the reserve. At one byte below the required total, preflight rejects the request before starting the native worker. Reducing the reserve does not make the process use less memory.

## Check the result

The first activation logs the combined calculation. The authenticated `/status` response exposes it under `startup_memory` when ready. Compare `required_bytes` with `usable_bytes`. Check `max_total_tokens`, `active_token_budget`, `recurrent_slots` and `pool_write_barrier` after each refresh. The startup estimate stays fixed across in-place reloads. It is not live pressure telemetry.

The private queue still reserves the full prompt plus maximum requested output, rounded up to a power of two starting at 4,096 positions. In this example, eight 65,537-position calls fit and a ninth waits. Later small calls cannot bypass that waiter. Do not infer the number of concurrent long requests from the 64-slot setting alone.

The estimate cannot bound every temporary allocation or other applications' growth. Start with browsers and other intended services resident. Check peak MLX memory, pressure, compression and swap growth through several long cold and warm waves and two policy switches. If pressure persists, lower the pools or return to automatic sizing. To restore the previous checks without changing the pool pair, remove both new GiB flags and make sure the old plan fits.
