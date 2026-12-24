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
