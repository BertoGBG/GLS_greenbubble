# SPDX-FileCopyrightText: Contributors to GreenBubble
# SPDX-License-Identifier: MIT

PEL = config.get("pypsa_eur_link") or {}


rule extract_pypsa_eur:
    """Extract inputs from the solved networks of a PyPSA-Eur project.

    Reads pypsa-eur/{project}/networks/ and resources/ and writes
    data/{project}/Inputs_{planning year}/ plus data/{project}/scenarios.yaml.
    Run on demand: snakemake --cores 1 extract_pypsa_eur
    """
    input:
        networks = lambda w: sorted(glob.glob(f"pypsa-eur/{PEL['project']}/networks/{PEL['networks']}")),
    output:
        done = touch(f"data/{PEL.get('project') or '_no_project_'}/.extracted"),
    log:
        f"logs/extract_pypsa_eur_{PEL.get('project') or '_no_project_'}.log",
    script:
        "../scripts/snakemake_extract_pypsa_eur.py"
