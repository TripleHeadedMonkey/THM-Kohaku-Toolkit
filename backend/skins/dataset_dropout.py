"""Source-specific caption dropout on Kohaku's existing batch planner."""
from contextlib import contextmanager
from kohakumoss_data.dataset import draw_drop
from kohakumoss_common.log import get_logger
from kohakumoss_data.resolution.scheduled import ScheduledDataset


def datasets_of(dataset):
    return list(dataset.datasets.values()) if isinstance(dataset, ScheduledDataset) else [dataset]


class DatasetDropout:
    def __init__(self, planner, source, rates, seed, world):
        self.planner, self.source, self.rates = planner, source, tuple(rates)
        self.seed, self.world = seed, world
        self.reported = set()

    def __call__(self, index, rank, slot):
        item = self.planner.plan(index, rank, self.world).items[slot]
        source = int(self.source[item.row_id])
        rate = self.rates[source]
        dropped = draw_drop(self.seed, rate, index, rank, slot)
        if source not in self.reported:
            get_logger(__name__).info(f'Caption dropout for dataset {source}: rate={rate}, first draw={dropped}')
            self.reported.add(source)
        return dropped


@contextmanager
def dataset_dropout(entry, rates):
    if not rates:
        yield
        return
    original = entry._inputs

    def inputs(k, built, device, loader, writer):
        for dataset in datasets_of(loader.dataset):
            dataset._drop = DatasetDropout(dataset.planner, dataset.catalog.source,
                                           rates, dataset.cfg.seed, loader.world)
        return original(k, built, device, loader, writer)

    entry._inputs = inputs
    try:
        yield
    finally:
        entry._inputs = original
