import pytest

from src import ml_baseline
from src.evaluate import load_dataset

ROWS = (
    "id,stage,text,label,split,notes\n"
    "1,checkout,Booking fee: £3.50,drip_pricing,train,\n"
    "2,checkout,Service fee: £2.00,drip_pricing,train,\n"
    "3,checkout,[x] Add cover for £4.99,default_optin,train,\n"
    "4,checkout,[x] Add warranty for £9.99,default_optin,train,\n"
    "5,listing,Tickets from £20,none,train,\n"
    "6,listing,Doors open at 19:00,none,train,\n"
    "7,checkout,Handling fee: £1.50,drip_pricing,dev,\n"
    "8,checkout,[x] Add cover for £3.00,default_optin,dev,\n"
    "9,listing,Tickets from £25,none,dev,\n"
    "10,checkout,Admin fee: £2.50,drip_pricing,test,\n"
    "11,listing,Tickets from £30,none,test,\n"
)


@pytest.fixture()
def csv_path(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(ROWS, encoding="utf-8")
    return path


def test_train_split_is_accepted_by_the_loader(csv_path):
    rows, _ = load_dataset(csv_path)
    assert {r["split"] for r in rows} == {"train", "dev", "test"}


def test_trains_on_train_and_scores_dev_without_touching_test(csv_path, capsys):
    assert ml_baseline.main([str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert "trained on 6 train rows, scored on dev" in out
    assert "FINAL" not in out


def test_final_flag_scores_the_test_split(csv_path, capsys):
    assert ml_baseline.main([str(csv_path), "--final"]) == 0
    assert "FINAL: TF-IDF + LogReg" in capsys.readouterr().out


def test_old_dev_test_files_still_work(tmp_path, capsys):
    old = tmp_path / "old.csv"
    old.write_text(ROWS.replace(",train,", ",dev,"), encoding="utf-8")
    assert ml_baseline.main([str(old)]) == 0
    assert "trained on" in capsys.readouterr().out