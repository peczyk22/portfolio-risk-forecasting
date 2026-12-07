"""Use the offline suite unless the archived research fixtures are available."""

import pytest


_ARCHIVE_TESTS = {
    "audit/test_adversarial.py": {"test_raw_tampering_fails_before_analysis"},
    "tests/test_backtest_integrity.py": {
        "test_canonical_loader_reads_unchanged_weights_without_optimisation",
        "test_actual_input_tampering_is_rejected",
    },
    "tests/test_corrections.py": {
        "test_original_archive_integrity",
        "test_actual_m1_plot_failure_preserves_previous_bundle",
    },
    "tests/test_milestone6_completion.py": {
        "test_original_m6_seal_and_all_prior_files_unchanged",
        "test_all_five_requested_figures_render_from_verified_saved_results",
    },
    "tests/test_milestone6_integration.py": {
        "test_verified_real_saved_m5_loading_and_preservation",
        "test_real_bundle_copy_rejects_projection_tampering",
    },
    "tests/test_xgboost_v3.py": {
        "test_existing_artifacts_and_frozen_m5_source_are_preserved",
    },
}


def pytest_collection_modifyitems(config, items):
    """Keep archived checks collected and report unavailable fixtures explicitly."""
    if (config.rootpath / "audit/milestone6_completion_prior_artifacts.json").is_file():
        return
    missing_archive = pytest.mark.skip(reason="Requires the complete original research workspace")
    for item in items:
        relative = item.path.relative_to(config.rootpath).as_posix()
        uses_archived_prices = relative == "audit/test_adversarial.py" and {
            "prices", "returns"
        }.intersection(item.fixturenames)
        if uses_archived_prices or item.originalname in _ARCHIVE_TESTS.get(relative, ()):
            item.add_marker(missing_archive)
