from training.region.train_v2 import EXPECTED, V2_BEST, V2_DATA, V2_FINAL, TRAIN_SEED
from training.region.visualize_v2 import is_extra_stem


def test_v2_checkpoints_use_v2_filenames():
    assert V2_BEST.name == "v2_best.pt"
    assert V2_FINAL.name == "v2_final.pt"
    assert V2_BEST.resolve() != V2_FINAL.resolve()


def test_v2_data_dir_is_experiment_not_v1_split():
    assert str(V2_DATA).replace("\\", "/").endswith("data/processed/region_v2_experiment")
    assert EXPECTED == {"train": 42, "val": 9, "test": 9}
    assert TRAIN_SEED == 60


def test_extra_stem_detection():
    assert is_extra_stem("extra__a3__Male__1__top_1") is True
    assert is_extra_stem("train__20_jpg.rf.PiSceikY83khplWXZWKz") is False
