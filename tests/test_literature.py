from bulbula import indicators, literature


def test_catalogue_is_well_formed():
    df = literature.load()
    assert len(df) >= 40
    assert df["id"].is_unique
    assert df["year"].between(1900, 2021).all()
    assert set(df["kind"]) <= set(literature.KIND_WEIGHT)
    for fams in df["families"]:
        assert fams and set(fams) <= set(literature.FAMILIES)


def test_seven_indicators_come_out_of_the_analysis():
    out = literature.analyse(n_boot=400)
    assert out["n_selected"] == 7 and len(out["selected"]) == 7
    assert set(out["selected"]) == {i["family"] for i in indicators.INDICATORS}
    for f in out["families"]:
        assert f["share_lo"] <= f["share"] <= f["share_hi"]
        if f["selected"]:
            assert f["observable"]


def test_weights_discount_crowded_schools():
    df = literature.load()
    w = literature._weights(df)
    big = df["school"].value_counts().idxmax()
    same_kind = df["kind"] == df.loc[df["school"] == big, "kind"].iloc[0]
    assert w[(df["school"] == big) & same_kind].max() < w[(df["school"] != big) & same_kind].max()
