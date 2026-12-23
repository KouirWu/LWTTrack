from lib.test.evaluation.cmotbdataset import CMOTBDataset
from lib.test.evaluation.data import SequenceList


_SPLITS = {
    "cmotb": "test",
    "cmotb_hard": "hard",
    "cmotb_joint": "joint",
    "cmotb_train": "train",
}


def load_dataset(name: str):
    split = _SPLITS.get(name.lower())
    if split is None:
        raise ValueError(f"Unknown dataset {name!r}")
    return CMOTBDataset(split=split).get_sequence_list()


def get_dataset(*args):
    dataset = SequenceList()
    for name in args:
        dataset.extend(load_dataset(name))
    return dataset
