"""The README's results are generated from the metrics file and must not go stale."""
from bulbula import model, report
from conftest import needs_model


@needs_model
def test_report_states_the_stored_numbers():
    m = model.load_metrics()
    text = report.results_markdown()
    ep, o = m["episodes"], m["cv"]["overall"]
    assert f"| {ep['detected']} of {ep['n']} |" in text
    assert f"{o['roc_auc']:.2f} ({o['ci']['roc_auc'][0]:.2f} to {o['ci']['roc_auc'][1]:.2f})" in text
    assert f"{m['train_rows']:,} weekly snapshots" in text
    # every model in the comparison and every indicator has a row
    assert all(c["name"] in text for c in m["comparison"])
    assert text.count("\n| ") >= len(m["comparison"]) + 7 + 3


@needs_model
def test_readme_results_block_is_current():
    assert report.README.exists()
    assert report.readme_is_current(), "run `bulbula report --write` after retraining"


@needs_model
def test_readme_summary_matches_the_stored_numbers():
    # the summary above the generated block is written by hand
    m = model.load_metrics()
    o, ep, case = m["cv"]["overall"], m["episodes"], m["cv"]["case"]
    text = " ".join(report.README.read_text().split())
    assert f"a normal week {o['roc_auc']:.0%} of the time" in text
    assert f"flagged {ep['detected']} of {ep['n']} historical bubbles" in text
    assert f"an alarm in {case['fp'] / case['normal_cases']:.0%} of normal half-years" in text
