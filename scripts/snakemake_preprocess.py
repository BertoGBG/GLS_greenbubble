# SPDX-License-Identifier: MIT
"""Snakemake wrapper: download and preprocess energy-market input data.

Runs unconditionally when the marker file is absent; Snakemake's DAG
ensures this only executes once unless --forcerun preprocess_inputs is used.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.pypsa_eur_link import check_activation, is_softlink_folder
from scripts import config as _c

year = int(snakemake.wildcards.folder[-4:])  # folder = data/{scenario}/Inputs_{year}

# soft-link settings must match the data folder before anything is downloaded
check_activation(_c.pypsa_eur_link, _c.run.get("prefix"), snakemake.wildcards.folder)

if is_softlink_folder(snakemake.wildcards.folder):
    # data extracted from PyPSA-Eur (rule extract_pypsa_eur): nothing to download
    print(f"[preprocess] {snakemake.wildcards.folder}: PyPSA-Eur soft-link data, no download")
    Path(snakemake.output.done).touch()
    sys.exit(0)

from scripts.preprocessing import preprocess_energy_data
from scripts import config as c

# Read DH peak capacity from n_config (options.DH.peak capacity).
# Falls back to parameters.DH_Skive_Capacity if the key is absent (e.g. old
# user override files that pre-date this parameter).
try:
    dh_peak_mw = float(c.n_options.at["DH", "peak capacity"])
except (KeyError, TypeError, ValueError):
    dh_peak_mw = None

preprocess_energy_data(year=year, dh_peak_capacity=dh_peak_mw)

Path(snakemake.output.done).touch()
