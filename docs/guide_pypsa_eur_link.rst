.. SPDX-FileCopyrightText: Contributors to GreenBubble
.. SPDX-License-Identifier: CC-BY-4.0

.. _guide-pypsa-eur-link:

PyPSA-Eur Soft-Link
===================

GreenBubble can take its market data from solved `PyPSA-Eur
<https://pypsa-eur.readthedocs.io>`_ networks instead of historical energy
years. The prices and capacity factors then describe a future energy system,
e.g. the planning horizons 2030–2050 of a myopic PyPSA-Eur run.

The link is one-way (a *soft-link*): GreenBubble reads the results at the
PyPSA-Eur node that contains the site; it does not feed anything back.

The workflow has two steps: extract the data from the networks
(``snakemake extract_pypsa_eur``), then run GreenBubble on it
(``run.prefix: {project}``). See :ref:`pypsa-eur-link-run`.

---

Project layout
--------------

A PyPSA-Eur project is a folder under ``pypsa-eur/`` (git-ignored, so the
large network files stay local):

.. code-block:: text

   pypsa-eur/
     myopic_90n_4h_LNG/            # project name
       networks/
         solved_2025.nc            # one network per planning horizon
         ...
         solved_2050.nc
       resources/
         regions_onshore_base_s_90.geojson

The planning year of each network is the last four-digit number in its file
name. ``resources/`` holds the onshore-regions GeoJSON of the clustered
network, used to find the site's node.

---

What is extracted
-----------------

The site (``latitude``, ``longitude`` in ``config.yaml``) is matched to the
region that contains it (point in polygon; the nearest region if the site is
just outside all of them, e.g. on the coast). For each network, one folder
``data/{project}/Inputs_{planning year}/`` is written:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Content
   * - ``CF_wind.csv``, ``CF_solar.csv``
     - Capacity factors of onshore wind and solar at the node
   * - ``Elspotprices_input.csv``
     - Electricity price at the node (EUR/MWh)
   * - ``NG_price_year_input.csv``
     - Natural gas price at the node (EUR/MWh)
   * - ``H2_price_input.csv``
     - Hydrogen price at the node (EUR/MWh)
   * - ``CO2_stored_price_input.csv``
     - Price of the ``co2 stored`` bus: captured CO\ :sub:`2` (EUR/t)
   * - ``CO2_sequestered_price_input.csv``
     - Price of the ``co2 sequestered`` bus (EUR/t), if it exists at the node
   * - ``DH_price_input.csv``
     - Price of the district heating bus (EUR/MWh)
   * - ``DH_load_input.csv``
     - Every load on the district heating bus, in MW at the node (not scaled)
   * - ``Methanol_price_input.csv``, ``Oil_price_input.csv``
     - EU-wide methanol and oil prices (EUR/MWh)
   * - ``pypsa_eur_link.json``
     - System CO\ :sub:`2` price (shadow price of the CO\ :sub:`2` limit,
       EUR/t), node, network file, weather year, resolution, files not found,
       and the PyPSA-Eur provenance (see below)

Planning horizons and weights
-----------------------------

``data/{project}/scenarios.yaml`` lists the planning horizons used as
scenarios (``pypsa_eur_link.horizons``) and their weights. The plant is built
in the first horizon and evaluated over its life; each horizon stands for
``horizon_length`` years. By default (``weights: discount``) the weight of a
horizon is the share of the discounted years it stands for, at
``discount_rate``:

.. math::

   w_h = \frac{\sum_{t \in B_h} (1+r)^{-t}}{\sum_{t} (1+r)^{-t}}

With five 5-year horizons from 2030 and :math:`r = 7\,\%` the weights are
0.352, 0.251, 0.179, 0.128 and 0.091. Used as scenario weights in the
stochastic model, they make the objective the plant's net present value
divided by the annuity factor (its equivalent annual value), consistent with
the annualised capital costs at the same rate. The weights are time weights,
not probabilities: all horizons happen. Weights can also be set by hand,
``weights: {2030: 0.3, ...}``.

The rate is the run's ``discount_rate``, the plant's own rate for its
capital-cost annuities; the weights are recomputed from it at run time. It
discounts the plant's future cash flows, not the energy prices: those are
already in real EUR of one currency year, so inflation plays no role. The
rate of the investor fits a private assessment; a social rate, such as the
2 % ``social_discountrate`` of PyPSA-Eur, gives flatter weights (0.24 to 0.16
for the horizons above).

With capacity fixed from the first horizon, the weighted objective equals the
discounted multi-year problem with perfect foresight. Horizons are not
concatenated: each stands for five years, so joining the end of one to the
start of the next is not physical, and each is solved as a cyclic year, a
steady state for long-duration storage.

Several PyPSA-Eur pathways (different technology or policy settings) would
each get a probability, and each scenario the product of pathway probability
and horizon weight. Only one pathway is supported for now.

Prices are bus marginal prices, stored as published. Some can be negative:
in a network with a binding sequestration limit, the ``co2 stored`` price is
negative, so adding CO\ :sub:`2` to the store costs money and taking it out
saves money.

Time series keep the network's resolution (e.g. 4 h) with a UTC index, like
every other input file. The loader brings them to the model step. All
planning horizons of a myopic run share one weather year (e.g. 2013); it is
mapped onto the model year by position, as for historical data.

**Not extracted:** the grid CO\ :sub:`2` intensity. PyPSA-Eur has no such
quantity per node; deriving it needs flow tracing between nodes. With
soft-linked data the emission-based RFNBO rule
(``rfnbos_dict.limit: emissions``) cannot be used.

---

Configuration
-------------

See :ref:`config-pypsa-eur-link`. The key settings:

.. code-block:: yaml

   pypsa_eur_link:
     project: myopic_90n_4h_LNG
     networks: "solved_*.nc"
     buses:
       district_heating: urban central heat

Bus and carrier names depend on the PyPSA-Eur version and on its
configuration (e.g. how industrial heat is split into buses). They are set
in ``pypsa_eur_link.buses`` and ``renewables``, not in the code.

**Provenance.** If ``resources/`` contains the PyPSA-Eur config of the run
(``config_full*.yaml``), its PyPSA-Eur version, technology-data version,
default annuity discount rate, foresight and planning horizons are stored in
``pypsa_eur_link.json``. ``pypsa_eur_link.pypsa_eur_version`` overrides the
version from the file.

The defaults match the test networks in ``pypsa-eur/myopic_90n_4h_LNG/``:
PyPSA-Eur v2026.11.1, myopic 2025--2050, 90 nodes, 4 h, technology-data
``latest`` (v0.16.0 for that release).

**Currency and discount rate.** PyPSA-Eur annualises each horizon's
technology costs at 7 % (``costs.fill_values.discount rate``) with the cost
data of that horizon, in the euro year of technology-data (``eur_year``;
2025 for v0.16.0). GreenBubble's cost data use the same euro year (its
technology-data fork has ``eur_year: 2025``) and ``discount_rate: 0.07``, so
prices and costs are comparable. Check both when using networks from another
PyPSA-Eur or technology-data version.

---

Running
-------

.. code-block:: bash

   snakemake --cores 1 extract_pypsa_eur

This writes ``data/{project}/`` and the marker ``data/{project}/.extracted``.
Each network takes a few seconds to load.

---

.. _pypsa-eur-link-run:

Running GreenBubble on the extracted data
-----------------------------------------

Enable the soft-link, set the data scenario to the project and pick the
horizon:

.. code-block:: yaml

   run:
     prefix: myopic_90n_4h_LNG    # data/myopic_90n_4h_LNG/Inputs_{year}/
   En_price_year: 2030            # one horizon (deterministic)
   targets:
     driver: price
   pypsa_eur_link:
     enabled: true
     project: myopic_90n_4h_LNG

For all horizons at once, with the weights of ``scenarios.yaml``:

.. code-block:: yaml

   stochastic:
     stochastic: true
     scenarios: pypsa_eur_link    # horizons and weights from data/{prefix}/scenarios.yaml

``preprocess_inputs`` downloads nothing for soft-linked folders. The run
stops with an error if the settings do not match: ``enabled: true`` with a
``run.prefix`` other than the project, extracted data with
``enabled: false``, or ``rfnbos_dict.limit: emissions`` (there is no grid
CO\ :sub:`2` intensity).

Overrides
~~~~~~~~~

When enabled, ``pypsa_eur_link.overrides`` replaces main-config entries.
Prices take the time series from the extracted data (``pypsa_eur``) or keep
the main config entry (``null``):

.. list-table::
   :header-rows: 1
   :widths: 26 20 54

   * - Override
     - Default
     - Meaning
   * - ``CO2_cost``
     - ``system``
     - CO\ :sub:`2` price on the plant's direct emissions: the horizon's
       system CO\ :sub:`2` price (they come on top of the PyPSA-Eur total), a
       number (``0`` if they are already part of it), or ``null`` (main
       ``CO2_cost``). Charged on burned gas and, with ``co2_tax_vent``, on
       CO\ :sub:`2` vented to the atmosphere; it also prices CO\ :sub:`2`
       credits.
   * - ``CO2_cost_ref_year``
     - ``0``
     - Electricity never gets a CO\ :sub:`2` markup with soft-linked data:
       the PyPSA-Eur price already contains it, and there is no grid
       CO\ :sub:`2` intensity.
   * - ``tariffs``
     - ``false``
     - Grid tariffs and taxes on electricity and gas. ``false``: wholesale
       prices only (price taker). ``null``: keep ``tariffs_dict``.
   * - ``co2_tax_vent``
     - ``true``
     - CO\ :sub:`2` vented to the atmosphere (``CO2 sep to atm``) pays ``CO2_cost``.
   * - ``targets.price_H2``
     - ``pypsa_eur``
     - H\ :sub:`2` sale price (price mode): the node H\ :sub:`2` price series, or ``null``.
   * - ``targets.price_meoh``
     - ``pypsa_eur``
     - Methanol sale price: the EU methanol price series, or ``null``.
   * - ``DH.price``
     - ``pypsa_eur``
     - District heating sale price: the ``urban central heat`` price series
       at the node, or ``null`` (``options.DH`` price).
   * - ``DH.demand``
     - ``pypsa_eur``
     - District heating demand: the shape of the node's DH load scaled to
       ``options.DH.peak capacity``, or ``null`` (the weather-based profile).

Soft-linked prices are in the currency year of the PyPSA-Eur costs (the
``eur_year`` of its technology-data release), recorded as ``eur_year`` in
``pypsa_eur_link.json`` at extraction. They are not converted: the run stops
if this year differs from the currency year of the GreenBubble cost data (see
:ref:`economics-real-costs`). When PyPSA-Eur used technology-data ``latest``,
set ``pypsa_eur_link.eur_year`` before extracting.

The natural gas price is always the node gas price series. GreenBubble buys
gas at it (plus CO\ :sub:`2` on burning) and sells bio- and e-CH\ :sub:`4` at
it, plus the premiums. The sale price carries no avoided-CO\ :sub:`2` value:
the biomethane plant is part of the PyPSA-Eur solution, and the soft-link only
describes its operation in more detail; it does not displace other supply. Electricity prices and capacity factors always come from the extracted data.

**Methanol.** The EU methanol price excludes the CO\ :sub:`2` of burning the
methanol, which PyPSA-Eur charges where it is used. It is used as is for now.

---

Planned
-------

- A CO\ :sub:`2` markup on the methanol sale price (avoided combustion CO\ :sub:`2`).
- Extraction rules that follow the PyPSA-Eur configuration and version, e.g.
  which industrial heat bus to read.
- Grid CO\ :sub:`2` intensity by flow tracing between nodes.

See also
--------

- :ref:`config-pypsa-eur-link`
- :ref:`config-general` (``run.prefix``: data scenarios)
- :ref:`guide-stochastic`
