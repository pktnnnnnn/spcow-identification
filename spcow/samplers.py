from __future__ import annotations

import random
from typing import Dict, Iterator, List, Optional

from torch.utils.data import Sampler


class PKSampler(Sampler[List[int]]):
    """
    P-K sampler for metric learning.

    Each batch contains:
      - P different identities
      - K images per identity

    Total batch size = P * K

    This sampler expects the dataset to provide:
      - get_all_labels() -> List[int]
      - get_indices_by_label(label: int) -> List[int]

    Typical usage:
      sampler = PKSampler(train_dataset, p=8, k=4)
      loader = DataLoader(train_dataset, batch_sampler=sampler)

    Notes:
    - If an identity has fewer than K images, sampling is done with replacement.
    - One epoch is defined approximately by `steps_per_epoch`.
    """

    def __init__(
        self,
        dataset,
        p: int,
        k: int,
        steps_per_epoch: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        if p <= 0:
            raise ValueError(f"p must be > 0, got {p}")
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")

        self.dataset = dataset
        self.p = p
        self.k = k
        self.seed = seed

        self.labels: List[int] = list(self.dataset.get_all_labels())
        if len(self.labels) == 0:
            raise ValueError("Dataset has no labels.")

        if len(self.labels) < self.p:
            raise ValueError(
                f"Dataset has only {len(self.labels)} identities, but p={self.p}."
            )

        self.label_to_indices: Dict[int, List[int]] = {
            label: list(self.dataset.get_indices_by_label(label))
            for label in self.labels
        }

        for label, indices in self.label_to_indices.items():
            if len(indices) == 0:
                raise ValueError(f"Identity label {label} has no samples.")

        # Approximate default epoch length:
        # total_samples / batch_size
        if steps_per_epoch is None:
            total_samples = sum(len(v) for v in self.label_to_indices.values())
            batch_size = self.p * self.k
            self.steps_per_epoch = max(1, total_samples // batch_size)
        else:
            if steps_per_epoch <= 0:
                raise ValueError("steps_per_epoch must be > 0")
            self.steps_per_epoch = steps_per_epoch

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed)

        for step in range(self.steps_per_epoch):
            # Make each step different but reproducible
            step_rng = random.Random(rng.randint(0, 10**9) + step)

            selected_labels = step_rng.sample(self.labels, self.p)
            batch_indices: List[int] = []

            for label in selected_labels:
                candidate_indices = self.label_to_indices[label]

                if len(candidate_indices) >= self.k:
                    chosen = step_rng.sample(candidate_indices, self.k)
                else:
                    # sample with replacement if not enough images
                    chosen = [step_rng.choice(candidate_indices) for _ in range(self.k)]

                batch_indices.extend(chosen)

            step_rng.shuffle(batch_indices)
            yield batch_indices