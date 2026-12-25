"""Apply the ALFWorld compact filter through Dressage's training converter."""

from copy import copy

from dressage.rollout.convert_samples import convert_samples_to_train_data


def filter_for_training(converter, args, samples):
    if limits := getattr(args, "diyrl_dp_limits", None):
        from diyrl.gb10.dp_packing import validate_segments

        # Reject outside Dressage's episode retry loop, before any forward.
        validate_segments([len(s.tokens) for s in samples if not s.remove_sample],
                          min(args.diyrl_segment_limit, limits.maximum))
    training_samples = list(samples)
    original_rewards = {}
    for index, sample in enumerate(samples):
        if not sample.metadata.get("truncated"):
            continue
        reward = sample.reward
        if isinstance(reward, dict):
            key = getattr(args, "reward_key", None)
            reward = reward[key] if key else 0.0
        original_rewards[index] = sample.metadata.get("raw_reward", 0.0 if reward is None else float(reward))
        training = training_samples[index] = copy(sample)
        # Keep the trajectory in its prompt's GRPO baseline as a zero-reward sample.
        training.reward = 0.0
        training.loss_mask = [0] * training.response_length
    data = converter(args, training_samples)
    for index, reward in original_rewards.items():
        data["raw_reward"][index] = reward
    return data


def convert(args, samples):
    return filter_for_training(convert_samples_to_train_data, args, samples)
