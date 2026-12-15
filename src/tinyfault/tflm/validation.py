"""Read the frozen validation selection without touching held-out inputs."""

import torch


def selected_batches(bundle, original_ids, selected_ids, model, batch_size):
    if bundle.manifest["splits"]["validation"] != original_ids:
        raise ValueError("Live validation IDs differ from the frozen Week 1 validation sequence")
    dataset = bundle.datasets["validation"]
    if len(dataset) != len(original_ids):
        raise ValueError("Live validation dataset size differs from its identity manifest")
    positions = {sample_id: index for index, sample_id in enumerate(original_ids)}
    if model == "M3":
        window_counts = bundle.manifest["details"]["clip_window_counts"]
        for clip_id in selected_ids:
            clip, _ = dataset[positions[clip_id]]
            if len(clip) != window_counts[clip_id]:
                raise ValueError(f"Unexpected number of ToyCar windows in {clip_id}")
            for start in range(0, len(clip), batch_size):
                window = clip[start:start + batch_size]
                yield [(clip_id, index) for index in range(start, start + len(window))], window
    else:
        for start in range(0, len(selected_ids), batch_size):
            block = selected_ids[start:start + batch_size]
            yield block, torch.stack([dataset[positions[id_]][0] for id_ in block])
