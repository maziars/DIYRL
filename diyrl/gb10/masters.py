"""Materialize the live BF16 policy before a first forward or publication."""

import torch


@torch.no_grad()
def materialize(models, optimizer):
    for part in getattr(optimizer, "chained_optimizers", None) or (optimizer,):
        part._copy_main_params_to_model_params()
    for chunk in models:
        chunk.start_param_sync(force_sync=True)
    torch.cuda.synchronize()
