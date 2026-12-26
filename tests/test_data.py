from promptshield.data import Vocab, collate, prepare_splits, tokenize


def test_overlap_duplicates_conflicts_removed(raw):
    dev, test = raw
    dev = dev + [dict(test[0]), {"text": dev[1]["text"].upper(), "label": dev[1]["label"]},
                 {"text": "same text", "label": 0}, {"text": "same text", "label": 1}]
    train, val, test_out, m = prepare_splits(dev, test)
    assert m["removed_dev_overlapping_test"] >= 1
    assert m["removed_exact_duplicates"] >= 1
    assert len(m["removed_label_conflicts"]) == 1
    assert len(test_out) == len(test)  # official test split unchanged
    texts = lambda rows: {r["text"].lower() for r in rows}
    assert not texts(train) & texts(val) and not texts(train) & texts(test_out)


def test_split_is_reproducible_and_has_both_classes(raw):
    a = prepare_splits(*raw, seed=7)
    b = prepare_splits(*raw, seed=7)
    assert a[3]["ids"] == b[3]["ids"]
    for part in a[:3]:
        assert {r["label"] for r in part} == {0, 1}


def test_unknown_label_rejected(raw):
    dev, test = raw
    import pytest
    with pytest.raises(ValueError):
        prepare_splits(dev + [{"text": "x", "label": 5}], test)


def test_tokenize_truncates_and_empty_maps_to_unk():
    tokens, cut = tokenize("a " * 300, max_tokens=256)
    assert len(tokens) == 256 and cut
    v = Vocab.build(["hello world"])
    assert v.encode("") == [1] and v.encode("never seen") == [1, 1]


def test_collate_contract():
    v = Vocab.build(["hello world", "bye"])
    ids, offsets, labels = collate([{"text": "hello world", "label": 1}, {"text": "", "label": 0}], v)
    assert ids.dtype == offsets.dtype == labels.dtype
    assert str(ids.dtype) == "torch.int64"
    assert offsets.tolist() == [0, 2] and labels.tolist() == [1, 0] and len(ids) == 3
