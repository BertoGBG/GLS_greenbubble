.. _configuration:

Configuration
=============

GreenBubble is configured via four YAML files in the ``config/`` folder.
Each file has a committed ``*.default.yaml`` base and an optional
``*.yaml`` user-override that is merged on top at runtime.
See :ref:`guide-snakemake` for the full override workflow.

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - Default file
     - Purpose
   * - ``config/config.default.yaml``
     - Main settings: demands, technology flags, economics, solver, stochastic scenarios
   * - ``config/n_config.default.yaml``
     - Per-technology capacity bounds, ramp limits, brownfield initial capacities,
       and external market options (``options:`` section)
   * - ``config/p_config.default.yaml``
     - The physical state of every stream — fluid, temperature, pressure, LHV —
       and the heat circuits. Documented separately in
       :doc:`guide_process_streams`.
   * - ``config/plots_config.default.yaml``
     - Which components to export and plot after optimisation

The split between ``n_config`` and ``p_config`` is deliberate: ``technology-data``
and ``n_config`` carry **magnitudes** (MWh/MWh, t/MWh, EUR/kW), while ``p_config``
carries **state** (fluid, T, P). A duty and the temperature it is delivered at
therefore live in different files and are linked by reference, never duplicated.

----

config.default.yaml
--------------------

.. _config-general:

General
^^^^^^^

.. code-block:: yaml

   run:
     prefix: ""              # data scenario: data/{prefix}/Inputs_{year}/
     name: H2_meth_dmd_DK    # run name: outputs/single_analysis/{name}/
   run_name: H2_meth_dmd_DK  # older key, used when run.name is empty

``run.name`` is a short label for the output folder. Keep it concise.
``run_name`` still works; ``run.name`` takes precedence when set.

``run.prefix`` selects the **data scenario**: the folder under ``data/``
that holds one input folder per year, ``data/{prefix}/Inputs_{year}/``. A
scenario is a location and a set of years with a common data source. Left
empty, it follows the location: ``DK1_historical`` for ``DK_1``,
``{zone}_historical`` for other European bidding zones and ``California``
for US sites, so different locations never share data. Set it to a PyPSA-Eur
project name to use the data extracted from that project.

.. code-block:: yaml

   CO2_cost: 100         # €/t — CO₂ price assumed for the scenario
   CO2_cost_ref_year: 0  # €/t — CO₂ price already embedded in the historical electricity price

.. _config-co2-pricing:

CO₂ pricing is applied differently per energy carrier, reflecting who is
legally liable for the tax:

- **Electricity**: the historical spot price already reflects whatever
  carbon price was prevailing in the market at the time (passed through by
  the price-setting fossil generator). Only the *delta*
  ``CO2_cost - CO2_cost_ref_year`` is added, scaled by the grid's hourly
  emission intensity, i.e. only the extra cost of the scenario's CO₂ price
  relative to the reference year.
- **Natural gas**: the historical commodity price carries no combustion
  tax: under ETS/carbon-tax rules that liability sits with the combusting
  plant (the boiler), not the gas supplier. The **full** ``CO2_cost`` is therefore added to the NG purchase price for the
  boilers, and to the bioCH4 sale price. The latter is modelled as the NG spot
  price plus the CO₂ tax a buyer avoids by using biomethane; see
  ``price_bioCH4: 'NG_based'`` below. ``CO2_cost_ref_year`` is not netted out
  for gas.

.. code-block:: yaml

   En_price_year: 2023   # year used to download electricity/NG prices and CO₂ intensities

.. code-block:: yaml

   latitude:  56.566     # Skive, Denmark (used for renewable CF retrieval)
   longitude:  9.033
   bidding_zone: auto    # ENTSO-E bidding zone, e.g. DK_1

``bidding_zone`` sets the electricity market area used when downloading market
data. With ``auto``, the zone is derived from ``latitude``, ``longitude`` and
``En_price_year``. The lookup uses the bidding-zone shapes shipped with
``entsoe-py``. It takes the nearest zone, so coastal sites just outside the
simplified shapes are still assigned. Zone boundaries change over time: for
years before 2021 the Italian zones follow the old borders, and ``IT_CALA`` does
not exist.

``entsoe-py`` has no shapes for single-zone countries such as GB, Ireland or
Malta. If no zone lies within 20 km, the country of the nearest place is used
instead: GB gives ``GB``, Ireland and Northern Ireland give ``IE_SEM``. If that
also fails, e.g. far offshore or in the US, the lookup returns nothing. Set the
zone code by hand in that case.

Finding the zone does not guarantee that ENTSO-E has data for it. GB day-ahead
prices stop at the end of 2020 (Brexit), and Malta has none.

The zone decides the data source and the input folder:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Zone
     - Electricity price
     - Grid CO₂ intensity
   * - ``DK_1``, ``DK_2``
     - Energi Data Service, hourly, EUR
     - Energi Data Service
   * - ``GB``
     - Elexon BMRS Market Index (MID), half-hourly averaged to hourly,
       GBP converted to EUR with the daily ECB rate. No API key.
     - NESO Carbon Intensity API (national, Great Britain), half-hourly
       averaged to hourly. No API key. Available from 2018.
   * - other zones
     - none yet
     - none yet

All series cover the local calendar year of the zone, from 1 January 00:00 to
31 December 24:00 local time. The first and last hours of the year are
therefore included. DST shows only in the time labels. ``DK_1`` data are stored
in ``data/DK1_historical/Inputs_{year}/``. Other zones use
``data/{zone}_historical/Inputs_{year}/``, so they never reuse the Danish
files (see ``run.prefix`` in :ref:`config-general`). Natural gas prices are the Danish / THE hub
series for every zone.

.. code-block:: yaml

   max_RE_to_grid: 0.1   # max share of renewable output that can be exported to grid

.. code-block:: yaml

   outputs_folder: outputs/single_analysis

.. _config-targets:

targets
^^^^^^^

Controls whether the model is **demand-driven** or **price-driven**.

.. code-block:: yaml

   targets:
     driver: 'demand'       # 'demand' | 'price'
     demand_H2:   0         # MWh_H2/y  — annual H₂ demand (demand mode)
     demand_CH4:  300000    # MWh_CH4/y — annual biomethane demand
     demand_meoh: 4000      # MWh_MeOH/y — annual methanol demand
     price_H2:    90        # €/MWh — H₂ price target (price mode)
     price_bioCH4: 95       # €/MWh — 'NG_based' derives from NG price + full CO₂ tax (see :ref:`config-co2-pricing`)
     price_meoh:  110       # €/MWh — methanol price target

In **demand mode** (``driver: 'demand'``), annual production targets are fixed constraints.
In **price mode** (``driver: 'price'``), demands become upper bounds and the model
maximises revenue at the given prices.

In price mode, incentives can be added on top of the market price, to cover
the gap between the market price and the production cost:

.. code-block:: yaml

   targets:
     premium_bioCH4: 40    # €/MWh on top of the CH₄ price, for biomethane
     premium_eCH4:   120   # €/MWh on top of the CH₄ price, for e-methane
     premium_eMeOH:  0     # €/MWh on top of price_meoh, for methanol

Each product is sold from its own collection bus (``bioCH4 collection``,
``eCH4 collection``, ``Methanol collection``) through a sale link priced at
market price plus premium. All methanol routes use electrolytic hydrogen, so
all methanol counts as e-methanol and gets ``premium_eMeOH``.

Each product also has a demand **shape** and optional **flexibility store**:

.. code-block:: yaml

   targets:
     CH4_demand_mode: flat          # flat | profile | bins_flat | bins_profile
     CH4_bins:         1            # number of equal bins (bins_* modes only)
     CH4_flexibility:  0.00         # fraction of annual demand used as store e_nom_max
     CH4_profile:      null         # path to CSV seasonal profile; null = built-in NG_DK
     H2_demand_mode:   profile
     H2_bins:          12
     H2_flexibility:   0.1
     H2_profile:       data/common/NG_demand_DK_profile.csv
     MeOH_demand_mode: bins_profile
     MeOH_bins:        2
     MeOH_flexibility: 0.0
     MeOH_profile:     data/common/NG_demand_DK_profile.csv
     demand_store_buffer: 0.5       # extra headroom for bins_profile stores
     load_shedding_cost: 10000      # €/MWh of undelivered demand; null = off

See :ref:`guide-demands` for a full explanation of demand modes, flexibility stores,
and seasonal profiles.

``load_shedding_cost`` adds an ``unmet delivery`` generator to each demand bus
in demand mode. It supplies any demand the plant cannot make at this cost,
so an unreachable demand gives a reported shortfall instead of an infeasible
solve. See :ref:`demand-load-shedding`.

.. _config-nflags:

n_flags — technology activation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Boolean switches that include or exclude technology groups from the network.
Setting a flag to ``false`` removes the corresponding components entirely.

.. code-block:: yaml

   n_flags:
     biogas:       true   # biogas plant and all downstream biogas routes
     central_heat: true   # central heat supply and district heating connection
     renewables:   true   # onshore wind + solar PV with capacity expansion
     electrolysis: true   # alkaline electrolysis
     meoh:         true   # methanol synthesis (CO₂ hydrogenation)
     methanation:  true   # catalytic and biological methanation
     symbiosis:    true   # all internal energy/material exchange links
     storage:      true   # all storage technologies (from n_config.default.yaml)
     print:        true   # save SVG of pre-optimisation network
     export:       false  # export pre-optimisation network to .nc

.. note::
   The ``n_flags`` combination is encoded into the output folder name,
   making each run uniquely identifiable.

.. _config-nflags-opt:

n_flags_opt — output control
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Controls which post-solve artefacts are generated.

.. code-block:: yaml

   n_flags_opt:
     print:  true    # save SVG of the optimal network topology
     export: true    # export the solved network to a .nc file
     plot:   true    # run the full post-processing plot suite

.. _config-stochastic:

stochastic
^^^^^^^^^^

Enables multi-scenario stochastic optimisation.

.. code-block:: yaml

   stochastic:
     stochastic: false    # true → stochastic LP across all scenario years
     scenarios:
       '2022': 0.05       # year: probability (must sum to 1)
       '2023': 0.25
       '2024': 0.35
       '2025': 0.35
     CO2_cost_s:          # per-scenario CO₂ cost (€/t)
       '2022': 100
       ...
     CO2_cost_ref_year_s: # per-scenario CO₂ cost already embedded in the
                           # historical electricity price; see :ref:`config-co2-pricing`
       '2022': 0
       ...
     EVPI: true           # compute Expected Value of Perfect Information
     VSS: false           # compute the Value of the Stochastic Solution

``scenarios: pypsa_eur_link`` takes the scenarios from the soft-linked
PyPSA-Eur project in ``run.prefix``: its planning horizons with the weights
of ``data/{prefix}/scenarios.yaml``. ``CO2_cost_s`` and
``CO2_cost_ref_year_s`` are then not used; each horizon's CO\ :sub:`2` cost
comes from its data (see :ref:`pypsa-eur-link-run`).

When ``stochastic: true``, input data is downloaded for **all scenario years**
in parallel (one Snakemake job per year) before building the coupled network.
``EVPI: true`` adds one deterministic solve per scenario; ``VSS: true`` adds
one expected-value solve and one evaluation per scenario. Both are disabled
when ``stochastic: false``; see :ref:`guide-stochastic`.

.. important::
   ``scenarios``, ``CO2_cost_s`` and ``CO2_cost_ref_year_s`` are replaced
   **wholesale** when overridden in ``config.yaml``, not deep-merged
   key-by-key like the rest of the config (see ``_REPLACE_WHOLESALE_KEYS``
   in ``scripts/config.py``). If you override any of them, give the
   **complete** set of years you want (probabilities summing to 1); leftover
   years from ``config.default.yaml`` will not be merged in. All three dicts
   must share the same year keys.

See also :ref:`guide-stochastic` for required n_config settings (ramp limits,
unit commitment) and limitations.

.. _config-clustering:

clustering
^^^^^^^^^^

Reduces the number of snapshots by resampling hourly input data to a coarser
time interval before the network is built.

.. code-block:: yaml

   clustering:
     temporal:
       resolution: false   # false | "4h" | "8h" | "24h" | ...

``false`` (default) keeps native 1-hour resolution.
Any pandas offset string that represents an interval ≥ 1 hour is accepted
(``"4h"``, ``"8h"``, ``"24h"`` are the most common choices).
Sub-hourly strings raise ``NotImplementedError``.

Effect on snapshot count:

.. list-table::
   :widths: 25 25 50
   :header-rows: 1

   * - resolution
     - snapshots
     - typical speed-up
   * - ``false`` (1 h)
     - 8 760
     - baseline
   * - ``"4h"``
     - 2 190
     - ~4×
   * - ``"8h"``
     - 1 095
     - ~8×
   * - ``"24h"``
     - 365
     - ~20×

**Resampling rules**

- Prices, capacity factors, and demands → ``mean()`` over the interval.
- Store upper bounds (``e_max_pu``) → ``min()`` over the interval (conservative).
- Store lower bounds (``e_min_pu``) → ``max()`` over the interval (conservative).
- Snapshot weightings → ``sum()`` so annual energy totals are preserved.

**Incompatibilities**

- ``rolling_horizon.enabled: true`` — resampling is skipped with a warning;
  the RH solver operates on the full hourly network provided via ``network_path``.
- ``stochastic.stochastic: true`` — allowed but issues a warning; each scenario
  is resampled independently, so inter-scenario sub-period correlations are lost.

See :ref:`guide-temporal-resolution` for worked examples and advice on choosing
a resolution.

.. _config-rolling-horizon:

rolling_horizon
^^^^^^^^^^^^^^^

Dispatch-only solve on a pre-existing fixed-capacity network.
When enabled, the capacity-expansion ``solve_network`` rule is bypassed entirely.

.. code-block:: yaml

   rolling_horizon:
     enabled:      false
     horizon:      168    # window size in hours (e.g. 168 = 1 week)
     overlap:       72    # overlap in hours between consecutive windows
     network_path: ''     # REQUIRED — path to a solved .nc network
     rh_year:      null   # null = same as En_price_year; or an integer year
     delivery_target: pro_rata   # e_min | pro_rata | none

``network_path`` is required when ``enabled: true``.
Setting ``rh_year`` to a different year than ``En_price_year`` replaces all
time-varying inputs (prices, capacity factors) with data from that year.
``delivery_target`` sets the stock target that lets windows meet binned
deliveries they cannot see; see :ref:`rh-deliveries`. Deliveries a window
cannot make go to the ``unmet delivery`` generator at
``targets.load_shedding_cost`` (10 000 €/MWh when that is ``null``).

See :ref:`guide-rolling-horizon` for the full workflow, cross-year analysis,
committable dispatch, and cost comparison outputs.

.. _config-pypsa-eur-link:

pypsa_eur_link
^^^^^^^^^^^^^^

.. code-block:: yaml

   pypsa_eur_link:
     project: ""                 # pypsa-eur/{project}/ with networks/ and resources/
     networks: "solved_*.nc"     # networks to extract; planning year = last 4 digits
     regions: ""                 # "" = the only regions_onshore*.geojson in resources/
     pypsa_eur_version: ""       # "" = from the PyPSA-Eur config in resources/
     buses:                      # bus carriers read at the node
       electricity:      AC
       gas:              gas
       H2:               H2
       co2_stored:       co2 stored
       co2_sequestered:  co2 sequestered
       district_heating: urban central heat
     eu_location: EU
     eu_buses: {methanol: methanol, oil: oil}
     renewables: {wind: onwind, solar: solar}
     co2_constraint: CO2Limit-upper
     horizons: [2030, 2035, 2040, 2045, 2050]   # scenarios; the first is the build year
     horizon_length: 5
     weights: discount                          # or {year: weight}
     enabled: false               # true = run on the extracted data (run.prefix = project)
     overrides:                   # main-config entries replaced when enabled
       CO2_cost: system           # system | number | null
       CO2_cost_ref_year: 0
       tariffs: false             # null = keep tariffs_dict
       co2_tax_vent: true
       NG_price: pypsa_eur        # pypsa_eur | number
       targets: {price_H2: pypsa_eur, price_meoh: pypsa_eur, price_CH4: NG_based}
       DH: {price: pypsa_eur, demand: pypsa_eur}

Settings for ``snakemake extract_pypsa_eur``, which writes
``data/{project}/Inputs_{planning year}/`` from solved PyPSA-Eur networks.
Buses are found by their ``location`` (the node, or ``eu_location`` for
EU-wide buses) and ``carrier``; the names depend on the PyPSA-Eur version and
configuration. ``horizons`` are the planning years used as scenarios;
``weights: discount`` gives each the share of discounted years it stands for
at ``discount_rate``. With ``enabled: true`` a run uses the extracted data,
and ``overrides`` replaces the listed main-config entries: ``pypsa_eur``
takes the value from the data, a number fixes it, ``null`` keeps the main
entry (see :ref:`pypsa-eur-link-run`).

.. _config-shared-capacity:

shared_capacity
^^^^^^^^^^^^^^^

.. code-block:: yaml

   shared_capacity:
     biomethanation:        [biomethanation, biomethanation CO2]
     catalytic methanation: [methanation biogas, methanation CO2]

Some technologies are modelled as several links that are operating modes of
one physical reactor. Biomethanation fed with biogas and biomethanation fed
with pure CO\ :sub:`2` are the two ends of the gas composition the same
reactor can see. Each group lists the ``n_config`` technologies of one
reactor.

The modes of a group share one capacity, which is paid once. A mode's
reactor use per MW at ``bus0`` (H\ :sub:`2` input) is the ratio of the
modes' capital costs: ``k = cost(mode) / cost(reference)``. The reference
is the mode with the highest cost per MW, so it has ``k = 1``. The costs
already scale with the reactor inlet gas flow: biomethanation from
technology data (``k = 1216/1552 = 0.784`` for the CO\ :sub:`2` mode),
catalytic methanation from ``vol_ratio`` in
``add_cat_methanation_CO2_cap_exp`` (``k = 0.774``). So a mode run alone
costs the same as with separate reactors. A group can set ``k`` explicitly
as a dict with ``modes`` and ``k``.

In every snapshot the modes together use at most the reactor capacity. Run
alternately, the reactor is sized for the larger mode. Run at the same time,
it is sized for the sum. See :ref:`cc-shared-reactor` for the constraints.

Existing capacity (``initial capacity`` of each mode, ``EXI_`` links) counts
as separate existing reactors that the modes can also share.

A user ``config.yaml`` replaces the whole block. ``shared_capacity: {}``
models every mode as its own reactor, as before this option existed.

.. _config-optimization:

optimization
^^^^^^^^^^^^

.. code-block:: yaml

   optimization:
     solver: 'gurobi'                  # 'gurobi' | 'highs'
     solver_profile: 'gurobi-barrier-fast'  # preset from scripts/solver_profiles.py
     collect_all_duals: true           # all duals to the network (mu_*) and to duals/ (see outputs)
     return_model: true                # return Linopy model object after solving
     overrides: null                   # optional raw solver parameters (dict)
     mip_gap: 0.005                    # MILP only: stop at this relative gap
     mip_time_limit: 3600              # s, MILP only: stop and keep the best solution
     zero_threshold_MW: 0.01           # MW — components built below this are zeroed out

Solver profiles are defined in ``scripts/solver_profiles.py``.
Common Gurobi profiles: ``gurobi-barrier-fast``, ``gurobi-simplex``.
``zero_threshold_MW`` removes solver-noise artefacts: any extendable component
whose ``p_nom_opt`` (or ``e_nom_opt``) is strictly below this value is treated
as "not built" — its optimal capacity and result time series are zeroed before
export.

``mip_gap`` and ``mip_time_limit`` apply only when the model has integer
variables, that is when a technology is ``committable``. An LP ignores both and
solves to optimality. The defaults stop a MILP at a 0.5 % gap or after one hour,
whichever comes first. At the time limit the network keeps the best solution
found, and the run warns that it may not be optimal. Set either to ``null`` for
the solver default. A value in ``overrides`` (``MIPGap``, ``TimeLimit``) takes
precedence. In rolling horizon both apply to each window.

.. _config-economics:

Economics
^^^^^^^^^

.. code-block:: yaml

   year_investment:    2030   # target year for new-capacity technology costs
   amortization_period: null  # null = use each technology's technical lifetime
   discount_rate:      0.07   # real discount rate (constant EUR, excludes inflation)
   EUR_to_DKK:         7.46   # EUR → DKK exchange rate
   USD_to_EUR:         0.85   # USD → EUR exchange rate

See :ref:`economics` for a full explanation of how these parameters interact with
technology costs, brownfield initial conditions, and the annuity formula.

.. _config-tariffs:

tariffs_dict
^^^^^^^^^^^^

Danish electricity grid tariffs (€/MWh). Applied to all grid imports/exports.
Source figures are published in DKK; convert to €/MWh using ``EUR_to_DKK``
before entering them here, since these values are added directly to
``Elspotprices`` (EUR/MWh).

.. code-block:: yaml

   tariffs_dict:
     el_transmission_tariff: 1.3298   # TSO tariff (Energinet)
     el_system_tariff:       0.9169
     el_afgift:               0       # state electricity tax
     el_net_tariff_low:      0.2681   # DSO tariff — off-peak
     el_net_tariff_high:     0.8043   # DSO tariff — shoulder
     el_net_tariff_peak:     1.6086   # DSO tariff — peak
     el_tariff_sell:         0.1877   # tariff on electricity export
     NG_dso_tariff:          0.2413   # natural gas DSO tariff
     NG_tso_tariff:           0.00134 # natural gas TSO tariff

.. _config-rfnbos:

rfnbos_dict
^^^^^^^^^^^

Controls RFNBO (Renewable Fuels of Non-Biological Origin) compliance constraints.

.. code-block:: yaml

   rfnbos_dict:
     limit: 'price'              # 'price' | 'emissions' | 'unlimited' | 'disconnected'
     price_threshold:    20      # €/MWh — max electricity price for RFNBO compliance
     emission_threshold: 0.0648  # tCO₂/MWh — max grid intensity for RFNBO compliance

----

n_config.default.yaml
----------------------

Per-technology configuration for greenfield/brownfield optimisation.
Each entry sets the initial installed capacity, expansion allowance, cost factor,
and operational constraints (ramp limits, minimum load) for one technology group.

Key investment parameters: ``initial capacity``, ``expansion``, ``cost factor``,
``construction_year``, ``remaining_investment_fraction``, ``max capacity``.

The ``options:`` section at the bottom of this file controls external market
connections: biomass purchase markets, district heating sales, biochar and CO₂
sequestration credits, and electrical transformer sizing.

See :ref:`economics-brownfield` for a full explanation of how brownfield
parameters are combined to compute residual annual capital charges.

.. _brownfield-greenfield:

Greenfield and Brownfield configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Three parameters jointly determine the investment mode for each technology:

.. list-table::
   :header-rows: 1
   :widths: 18 12 28 42

   * - ``initial capacity``
     - ``expansion``
     - ``remaining_investment_fraction``
     - Result
   * - ``0``
     - ``false``
     - any
     - **Technology absent.** Not added to the model.
   * - ``0``
     - ``true``
     - ``0``
     - **Pure greenfield.** Only a new expandable component is built.
   * - ``> 0``
     - ``false``
     - ``0``
     - **Pure brownfield (sunk cost).** Existing capacity is fixed; no CAPEX charged.
   * - ``> 0``
     - ``false``
     - ``> 0``
     - **Brownfield with residual CAPEX.** Existing capacity is fixed; annual charge = ``rif × investment(construction_year) × annuity(r, amortization_period)``.
   * - ``> 0``
     - ``true``
     - ``0``
     - **Mixed — existing free, expandable.** Existing capacity at zero capital cost; additional capacity can be built at full cost.
   * - ``> 0``
     - ``true``
     - ``> 0``
     - **Mixed — existing with residual CAPEX, expandable.**

**Parameter meanings**

``cost factor``
   Multiplier applied to the capital cost of **new** capacity (``expansion=true`` component).
   Used for cost sensitivity analysis: ``1.0`` = tech-data value, ``0.5`` = 50% cost reduction scenario.

``construction_year``
   Year the existing plant was built.  Used to look up the investment cost at the actual
   build year (technology costs differ between years due to learning curves).
   ``null`` defaults to ``year_investment - 10``, capped at 2020.

``remaining_investment_fraction``
   Fraction of ``investment(construction_year)`` still to be financially recovered.
   ``0`` = fully amortised / sunk cost (default); ``1`` = the full original investment
   is still outstanding.

**PyPSA implementation**

Internally, an ``EXI_<tech>`` component with ``remaining_investment_fraction > 0`` is built as
``p_nom_extendable=True`` with ``p_nom_min = p_nom_max = initial_capacity``.
This forces the LP variable to its fixed value, moving the capital cost into
``n.objective_constant``.  ``n.statistics.capex()`` correctly accounts for the
residual charge in LCOP and TSC outputs.

**Example** — existing biogas plant, 40 % of original investment still outstanding,
built in 2022, no new capacity allowed:

.. code-block:: yaml

   # config/n_config.yaml  (user override)
   biogas:
     initial capacity: 5.0          # MW CH4
     expansion: false
     construction_year: 2022
     remaining_investment_fraction: 0.4

.. _config-options:

options — markets and optional features
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``options:`` block sits alongside the technology entries in
``n_config.yaml``.  It does not change the network topology (that is what
``n_flags`` does) — it opens or closes external markets and switches optional
features on.  Loaded as ``c.n_options``.

.. list-table::
   :header-rows: 1
   :widths: 28 18 54

   * - Option
     - Default
     - Meaning
   * - ``meoh split``
     - ``enable: false``
     - Split ``methanolisation`` into ``methanol synthesis`` + ``methanol
       distillation`` with a crude-methanol tank between them, so reactor and
       column can run at different times.  See :doc:`meoh_split`.
   * - ``pellets market``
     - ``enable: true``, ``price: 60``
     - Purchase of wood pellets for the biomass boiler or the dryer.
       ``max capacity`` caps the annual volume.
   * - ``moist biomass market``
     - ``enable: false``, ``price: 40``, ``max capacity: 20000``
     - Purchase of wet biomass (e.g. wood chips).
   * - ``Dig biomass``
     - ``price: 0``, ``max capacity: .inf``
     - Digestible biomass (manure + co-substrates) fed to the biogas plant.
       Priced at zero by default, i.e. own supply.
   * - ``DH``
     - ``enable: false``, ``price: 70``, ``peak capacity: 60``
     - Sale of surplus heat to the district heating grid.  ``load multiplier``
       scales the demand profile; ``price profile`` can replace the flat price
       with a time series.  Off by default — several heat results change when
       it is enabled.
   * - ``biochar credits``
     - ``enable: false``
     - Revenue from CO₂ sequestration via biochar.
   * - ``CO2 Liq credits``
     - ``enable: false``, ``efficiency: 0.95``
     - Revenue from liquefied CO₂ sequestration. ``efficiency`` is the share
       of the liquid CO₂ stream that counts as sequestered and earns the credit.
   * - ``symbiosis El transformer``
     - ``expansion: true``
     - Lets the optimiser size the transformer joining the internal and
       external grids.

.. code-block:: yaml

   # config/n_config.yaml  (user override)
   options:
     DH:
       enable: true
       price: 85
     meoh split:
       enable: true

.. _config-committable:

Committable components
^^^^^^^^^^^^^^^^^^^^^^^

The ``committable`` column in ``n_config`` enables **unit commitment** (on/off
binary dispatch) for a technology.

.. code-block:: yaml

   biogas engine:
     committable: true   # activate unit commitment
     min load: 0.4       # minimum load fraction while on (p_min_pu)

**Capacity expansion**

``committable: true`` applies to fixed and to extendable technologies. For an
extendable one PyPSA sizes the plant and decides its on/off state together,
with a big-M MILP formulation (see the
`PyPSA committable-extendable example <https://docs.pypsa.org/latest/examples/committable-extendable/>`_).
The problem becomes a MILP: solves take longer, and Gurobi is the better
choice.

**Minimum load**

``min load`` applies only to committable technologies: while on, the plant
runs at or above it, and it may switch off. For a technology with
``committable: false``, ``p_min_pu`` stays 0. Otherwise the LP would force it
to run at ``min load`` in every snapshot.

**Why not linearized unit commitment**

PyPSA also offers a linear relaxation, ``linearized_unit_commitment=True``.
It keeps the problem an LP, but GreenBubble does not use it, because it does
not enforce ``min load`` here:

* The on/off status becomes a continuous share of the plant that is online.
  The solver sets this share to the current output, so ``min load`` never
  binds. Without start-up costs, which GreenBubble does not set, the result
  equals a run without unit commitment.
* For an extendable plant the big-M constraints lose their effect once the
  status is continuous. The result equals a run without unit commitment even
  with start-up costs.

A small test with Gurobi confirmed both cases, deterministic and stochastic.
To make ``min load`` bind, set ``committable: true`` and solve the MILP.

**Committable in rolling horizon**

After ``fix_capacities()`` fixes all ``p_nom``, ``enable_committable_for_rh``
re-activates ``committable=True`` for any technology that has it set in
``n_config``, so the dispatch-only RH solve can include unit commitment.

**Stochastic mode**

Unit commitment works in stochastic mode from PyPSA 1.4. Capacities are shared
across scenarios; on/off decisions are made per scenario. The MILP grows with
the number of scenarios. For EVPI, set a MIP gap well below the EVPI you
expect, for example ``optimization.mip_gap: 1e-4``. See
:ref:`guide-stochastic`.

----

p_config.default.yaml
----------------------

Declares the thermodynamic state of every stream and the pressurised heat
circuits. It is what makes the compressor duties and the heat-circuit
assignment physical rather than hardcoded — see
:ref:`technologies-compression` for how the two connect.

It is documented in full, with the one-bus-one-state rule and the recipe for
adding a stream, in :doc:`guide_process_streams`. Overrides go in
``config/p_config.yaml``.

``p_config`` is captured in ``config_run.yaml`` under its own section, as the
resolved stream frame, so a run that changes a pressure or a temperature is
distinguishable from one that does not. See :doc:`guide_outputs`.

----

plots_config.default.yaml
--------------------------

Controls what the plotting step extracts and draws.  It has two top-level
blocks, ``carrier_colors`` and ``plotting``.

``carrier_colors``
^^^^^^^^^^^^^^^^^^

One colour per carrier name, used across all plots so a carrier keeps the same
colour everywhere.  Add an entry when you add a carrier, or it falls back to a
default colour.

``plotting``
^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Meaning
   * - ``capacity_threshold_default``
     - Capacities below this (MW) are treated as not built and dropped from
       plots and tables.  Default ``0.1``.
   * - ``capacity_items``
     - The list of panels in the capacity and dispatch plots (see below).
   * - ``bus_list_mp``
     - Buses whose shadow (marginal) prices are reported.

Each entry of ``capacity_items`` describes one plotted component:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Description
   * - ``label``
     - Display name used in plots and tables.
   * - ``kind``
     - PyPSA component type: ``Generator``, ``Link``, ``Store`` or
       ``StorageUnit``.
   * - ``field``
     - Variable to extract: ``p`` / ``p0`` (power), ``e`` (energy or mass in a
       store), ``state_of_charge`` (for a ``StorageUnit``).
   * - ``selector``
     - The component's **exact** name, or a list of exact names.  The matching
       ``EXI_`` brownfield component is picked up automatically, so
       ``selector: biogas`` also collects ``EXI_biogas``.
   * - ``signed``
     - Optional.  ``true`` keeps the sign of a bidirectional link (used by the
       TES heat exchangers) instead of taking the magnitude.

.. code-block:: yaml

   plotting:
     capacity_threshold_default: 0.1
     capacity_items:
       - label: SOEC
         kind: Link
         field: p0
         selector: SOEC
       - label: TES DH HX
         kind: Link
         field: p0
         selector: TES DH HX
         signed: true

.. warning::

   Because the match is exact, a technology whose name is not listed in
   ``capacity_items`` is simply absent from the plots.  Nothing warns you —
   the run succeeds and the panel is just missing.  Add an entry whenever you
   add a technology.
