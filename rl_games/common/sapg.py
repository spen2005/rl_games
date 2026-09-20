import numpy as np
import torch


def shuffle_batch(batch_dict, sequence_length):
    """Shuffle flattened rollout sequences without scrambling time steps."""
    device = batch_dict["returns"].device
    num_sequences = len(batch_dict["returns"]) // sequence_length
    indices = torch.randperm(num_sequences, device=device).unsqueeze(1) * sequence_length
    indices = (indices + torch.arange(sequence_length, device=device)).reshape(-1)
    for key, value in batch_dict.items():
        if key in ("played_frames", "step_time") or value is None:
            continue
        if key == "rnn_states":
            batch_dict[key] = [state[:, indices[::sequence_length] // sequence_length] for state in value]
        else:
            batch_dict[key] = value[indices]
    return batch_dict


def filter_leader(value, original_length, repeat_indices, num_blocks):
    """Keep the full leader rollout and the selected follower block."""
    block_size = original_length // num_blocks
    if len(value) > 1:
        chunks = [
            value[i * original_length : (i + 1) * original_length]
            if index == 0
            else value[
                i * original_length + (index - 1) * block_size :
                i * original_length + index * block_size
            ]
            for i, index in enumerate(repeat_indices)
        ]
        return torch.cat(chunks)

    chunks = [
        value[:, i * original_length : (i + 1) * original_length]
        if index == 0
        else value[
            :,
            i * original_length + (index - 1) * block_size :
            i * original_length + index * block_size,
        ]
        for i, index in enumerate(repeat_indices)
    ]
    return torch.cat(chunks, dim=1)


def choose_repeat_indices(num_blocks, off_policy_ratio):
    num_repeat = min(num_blocks, int(off_policy_ratio) + 1)
    if num_repeat <= 1:
        return [0]
    return [0, *np.random.choice(range(1, num_blocks), num_repeat - 1, replace=False).tolist()]
