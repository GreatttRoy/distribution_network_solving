"""Process pool helpers for SCOP_HC workflows."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, List, Sequence

from tqdm import tqdm


@dataclass
class TaskOutcome:
    index: int
    result: Any = None
    error: Exception | None = None


def run_process_pool(
    tasks: Sequence[Any],
    worker: Callable[[Any], Any],
    *,
    max_workers: int,
    progress_desc: str,
    unit: str,
    on_outcome: Callable[[TaskOutcome], None] | None = None,
) -> List[TaskOutcome]:
    outcomes: List[TaskOutcome] = []

    with tqdm(
        total=len(tasks),
        desc=progress_desc,
        unit=unit,
        dynamic_ncols=True,
        leave=True,
    ) as pbar:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(worker, task): idx
                for idx, task in enumerate(tasks)
            }

            for future in as_completed(future_map):
                idx = future_map[future]
                try:
                    outcome = TaskOutcome(index=idx, result=future.result())
                except Exception as exc:
                    outcome = TaskOutcome(index=idx, error=exc)

                outcomes.append(outcome)
                if on_outcome is not None:
                    on_outcome(outcome)
                pbar.update(1)

    return outcomes
