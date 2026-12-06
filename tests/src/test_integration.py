"""Focused checks for the reviewed package, diagnostic port, and saved outputs."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_profile_generation_does_not_import_jax():
    subprocess.run(
        [sys.executable, "-c",
         "import sys; from src.generate_profile import generate_profile; "
         "generate_profile(2); assert 'jax' not in sys.modules; "
         "assert 'optimistix' not in sys.modules"],
        cwd=ROOT,
        check=True,
    )


@pytest.fixture(scope="module")
def profile(tmp_path_factory):
    pytest.importorskip("jax")
    pytest.importorskip("optimistix")
    from src.generate_profile import generate_profile

    table = generate_profile(2)
    path = tmp_path_factory.mktemp("src_profile") / "profile18.csv"
    table.to_csv(path, float_format="%.17g", na_rep="")
    return path, table


@pytest.fixture(scope="module")
def solved(profile):
    from src import Discretization, attempt_equilibrium
    from src.profiles import load_profile

    path, table = profile
    params = load_profile(path)
    space = Discretization(3, 2)
    attempt = attempt_equilibrium(params, space)
    assert attempt.converged
    assert attempt.coarse_converged

    # Evaluate analytic fields separately in each region to retain both
    # interface traces, including the constant vacuum field.
    x = np.asarray(attempt.fields.grid).reshape(len(params.mu), -1)
    exact_By, exact_Bz = np.empty_like(x), np.empty_like(x)
    for region, mu_l in enumerate(np.asarray(params.mu)[:-1]):
        C_l = table.loc["C_ary"].iloc[region]
        D_l = table.loc["D_ary"].iloc[region]
        exact_By[region] = C_l * np.sin(mu_l * x[region]) - D_l * np.cos(mu_l * x[region])
        exact_Bz[region] = C_l * np.cos(mu_l * x[region]) + D_l * np.sin(mu_l * x[region])
    exact_By[-1] = table.loc["By_vac"].iloc[-1]
    exact_Bz[-1] = table.loc["Bz_vac"].iloc[-1]
    mu = np.asarray(params.mu)[:, None]
    exact = (exact_By.ravel(), exact_Bz.ravel(),
             (mu * exact_Bz).ravel(), (-mu * exact_By).ravel())
    return params, space, attempt, exact


@pytest.fixture(scope="module")
def diagnostic_data(solved):
    from src.diagnostics import build_diagnostics

    params, space, attempt, exact = solved
    return build_diagnostics(
        params, attempt.operators, space, attempt.fields.By, attempt.fields.Bz, *exact,
        initial_By=attempt.initial_By,
        coarse_grid=attempt.coarse_grid, coarse_By=attempt.coarse_By,
    )


def test_attempt_and_diagnostics_match_ai_reference(profile, solved, diagnostic_data):
    reference = pytest.importorskip("jaxspec_ai")
    from jaxspec_ai.attempts import attempt_equilibrium as reference_attempt
    from jaxspec_ai.diagnostics import build_diagnostics as reference_diagnostics

    _, _, attempt, exact = solved
    reference_params = reference.load_profile(profile[0])
    expected = reference_attempt(reference_params, reference.Discretization(3, 2))
    assert expected.converged
    for actual_field, expected_field in (
        (attempt.fields.By, expected.fields.by),
        (attempt.fields.Bz, expected.fields.bz),
        (attempt.coarse_By, expected.low_by),
        (attempt.coarse_Bz, expected.low_bz),
    ):
        np.testing.assert_allclose(actual_field, expected_field, rtol=2e-9, atol=2e-10)

    # Supply identical nodal fields to isolate diagnostic formula parity.
    expected_data = reference_diagnostics(
        reference_params, expected.operators, reference.Discretization(3, 2),
        attempt.fields.By, attempt.fields.Bz, *exact,
        initial_by=attempt.initial_By,
        coarse_grid=attempt.coarse_grid, coarse_by=attempt.coarse_By,
    )
    renamed = {"origin_reference_by": "origin_reference_By",
               "initial_by": "initial_By", "coarse_by": "coarse_By"}
    for key, expected_value in expected_data.items():
        actual_value = diagnostic_data[renamed.get(key, key)]
        if isinstance(expected_value, str):
            assert actual_value == expected_value
        else:
            np.testing.assert_allclose(actual_value, expected_value, rtol=2e-7, atol=3e-12,
                                       err_msg=key)


def test_diagnostics_hdf5_and_plots(solved, diagnostic_data, tmp_path):
    import h5py
    from src.diagnostics import print_diagnostics, write_hdf5
    from tools.plotting.plot_jax_diagnostics import make_plots

    _, _, attempt, _ = solved
    print_diagnostics(diagnostic_data)
    output = write_hdf5(diagnostic_data, tmp_path / "diagnostics.h5")
    with h5py.File(output, "r") as archive:
        np.testing.assert_array_equal(archive["Solution/By_h"], attempt.fields.By)
        np.testing.assert_array_equal(archive["Solution/Bz_h"], attempt.fields.Bz)
        np.testing.assert_array_equal(archive["Grid/By_init"], attempt.initial_By)
        np.testing.assert_array_equal(archive["Grid/coarse_By"], attempt.coarse_By)

    plots = make_plots(diagnostic_data, tmp_path / "plots", profile_name="reviewed")
    assert len(plots) == 16
    assert all(path.is_file() for path in plots)


def test_failed_attempt_keeps_actual_coarse_grid(profile):
    from src import Discretization, attempt_equilibrium, load_profile

    requested = Discretization(3, 3)
    params = load_profile(profile[0])
    attempt = attempt_equilibrium(params, requested, max_steps=1)
    assert not attempt.converged
    assert not attempt.coarse_converged
    assert attempt.stage == "initialization"
    assert attempt.requested_space == requested
    assert attempt.space == Discretization(2, 2, requested.penalty)
    assert attempt.fields.By.shape == attempt.fields.Bz.shape == (18,)
    assert attempt.initial_By.shape == attempt.fields.grid.shape == (18,)
    np.testing.assert_array_equal(attempt.fields.By, attempt.coarse_By)
    np.testing.assert_array_equal(attempt.fields.Bz, attempt.coarse_Bz)
    np.testing.assert_array_equal(attempt.fields.grid, attempt.coarse_grid)


def test_cli_archive_and_plotting(profile, solved, tmp_path):
    from tools.plotting.plot_equilibrium import main as plot_fields

    archive = tmp_path / "fields.npz"
    result = subprocess.run(
        [sys.executable, "-m", "src", "--profile", str(profile[0]),
         "--output", str(archive)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    report = json.loads(result.stdout)
    assert report["implementation"] == "src"
    assert report["scaled_residual_norm"] < 1e-10
    assert report["relative_raw_residual"] < 1e-10
    with np.load(archive, allow_pickle=False) as data:
        assert data["By"].dtype == data["Bz"].dtype == np.float64
        np.testing.assert_allclose(data["By"], solved[2].fields.By, rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(data["Bz"], solved[2].fields.Bz, rtol=2e-9, atol=2e-10)
        # The shared reader must still accept reference archives.
        legacy_archive = tmp_path / "reference_names.npz"
        np.savez(legacy_archive, grid=data["grid"], by=data["By"], bz=data["Bz"],
                 degree=data["degree"])
    for path in (archive, legacy_archive):
        plot = path.with_suffix(".png")
        plot_fields([str(path), "--output", str(plot)])
        assert plot.is_file()
