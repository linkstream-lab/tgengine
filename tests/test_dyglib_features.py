import numpy as np
import pandas as pd
import pytest
import torch

from tgengine.core.dataset import load_dataset
from tgengine.utils import download


@pytest.mark.parametrize("id_base", [None, 0, 1])
@pytest.mark.parametrize("padded", [False, True])
def test_features_follow_event_ids_across_splits(tmp_path, id_base, padded):
    n = 80
    times = np.arange(1, n + 1)
    events = pd.DataFrame({"u": times % 10, "i": 10 + times % 10, "ts": times})
    rows = np.arange(n)
    if id_base is not None:
        rows = rows[::-1]
        events["idx"] = rows + id_base
    base = tmp_path / "toy"
    base.mkdir()
    events.to_csv(base / "ml_toy.csv", index=False)
    features = np.zeros((n + int(padded), 1), dtype=np.float32)
    features[rows + int(padded), 0] = times
    np.save(base / "ml_toy.npy", features)

    ds = load_dataset("toy", tmp_path)
    torch.testing.assert_close(ds.decoded_edge_features("cpu")[:, 0], ds.time.float())
    held = ds.inductive_edges
    assert held is not None
    torch.testing.assert_close(held["edge_feat"][:, 0].float() * held["edge_feature_scale"], held["time"].float())
    assert len(ds.time) + len(held["time"]) == n


def test_jodie_download_produces_loadable_features(tmp_path, monkeypatch):
    def write_raw(url, dest, desc):
        dest.write_text("user_id,item_id,timestamp,state_label,comma_separated_list_of_features\n"
                        + "".join(f"{t % 3},{t % 2},{t},0,{t},7\n" for t in range(1, 21)))
        return True

    monkeypatch.setattr(download, "_download_file", write_raw)
    ds = load_dataset("wikipedia", tmp_path)
    torch.testing.assert_close(ds.decoded_edge_features("cpu")[:, 0], ds.time.float())
    assert (ds.edge_feat[:, 1] == 7).all()
    assert ds.src.max() < ds.dst.min()
    assert ds.node_feat.shape[0] == ds.num_nodes
