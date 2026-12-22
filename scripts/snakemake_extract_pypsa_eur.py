"""Snakemake wrapper: extract GreenBubble inputs from a PyPSA-Eur project (rule extract_pypsa_eur).

The rule's output marker is touched by Snakemake after this script succeeds.
"""
from scripts import config as c
from scripts.pypsa_eur_link import extract_project

extract_project(dict(c.pypsa_eur_link), c.latitude, c.longitude, c.discount_rate)
