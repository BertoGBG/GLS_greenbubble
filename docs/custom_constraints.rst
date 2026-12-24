.. _custom-constraints:

Custom Constraints
==================

PyPSA builds most of the GreenBubble optimisation problem from the network
components. A few rules cannot be expressed with components alone. These are
added to the linopy model as custom constraints after the model is created.

This page lists every custom constraint, what it enforces, and when it is
applied. Keep it up to date: a test (``tests/test_custom_constraints_doc.py``)
fails if a function that adds a linopy constraint is not listed here.

---

Where custom constraints are added
----------------------------------

All custom constraints are added in ``build_model_solve_network``
(``scripts/helpers.py``), between ``n.optimize.create_model()`` and
``n.optimize.solve_model()``.

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Solve path
     - Applied
     - Notes
   * - Deterministic (``solve_network``)
     - yes
     - Through ``snakemake_solve.py``.
   * - Stochastic, EVPI, VSS (``solve_network``)
     - yes
     - Same function. Per-snapshot terms are built per scenario.
       Capacity variables are first-stage and shared.
   * - Rolling horizon (``rolling_horizon``)
     - shared reactor only
     - Capacities come fixed from the planning solve, and the rolling
       horizon is a dispatch-only run, so capacity constraints are not
       added. The one exception is the per-snapshot shared reactor rule
       (:ref:`cc-shared-reactor`): it limits hourly operation across
       several links, which fixing the capacities does not do. It is passed
       to ``optimize_with_rolling_horizon`` as ``extra_functionality``.
   * - Near-optimal / MGA (other branches)
     - only if re-applied
     - PyPSA's ``optimize_mga*`` does not call ``extra_functionality``.
       Each custom constraint must be re-applied in the MGA solve.

With ``optimization.collect_all_duals: true``, the dual and right-hand side
of every constraint, custom ones included, are written to
``duals/duals_<name>.nc`` by ``export_all_duals``. Read them with
``load_duals``.

---

Summary
-------

.. list-table::
   :header-rows: 1
   :widths: 28 30 14 28

   * - Function
     - Rule
     - Type
     - Config
   * - ``add_max_RE_sales_constraint``
     - Renewable electricity sold to the grid is limited relative to the
       renewable electricity used on site.
     - annual energy
     - ``max_RE_to_grid`` (``config.yaml``)
   * - ``add_grid_connection_shared_capacity_constraint``
     - Import and export links share one grid connection.
     - capacity
     - automatic, when both links exist
   * - ``add_custom_constraints_stores``
     - Storage power capacity is limited relative to its energy capacity.
     - capacity
     - ``min_max_hours*``, ``ramp limit *`` (``n_config.yaml``)
   * - ``add_shared_capacity_constraints``
     - Operating modes of one reactor share its capacity, paid once.
     - dispatch (per snapshot) + capacity
     - ``shared_capacity`` (``config.yaml``)
   * - ``add_bidirectional_sync``
     - A pipe has one capacity in both flow directions.
     - capacity
     - automatic, for site network pipes
   * - ``add_corridor_build_binaries``
     - A pipe is used only if built; building it costs a fixed amount per
       km (step 1 of the two-step network design, MILP).
     - capacity (binary)
     - site network ``fixed_cost_per_km``

---

.. _cc-max-re-sales:

Maximum renewable electricity sold to the grid
----------------------------------------------

**Function:** ``add_max_RE_sales_constraint`` (``scripts/helpers.py``)

**Rule.** Over the year, renewable electricity exported from bus ``El3`` to
the grid is at most a share :math:`\alpha` of the renewable electricity drawn
from ``El3`` by the site's own agents:

.. math::

   \sum_t w_t \, p^{\mathrm{export}}_t \;\le\; \alpha \sum_t \sum_{l \in L} w_t \, p_{l,t}

where :math:`w_t` is the snapshot weighting, :math:`p^{\mathrm{export}}_t`
is the flow on the ``El3_to`` export link, and :math:`L` are the links that
draw from ``El3`` towards the included agents (biogas, electrolysis,
methanation, methanol). Central heat is excluded.

**Config.** :math:`\alpha` is ``max_RE_to_grid`` in ``config.yaml``
(default 0.3).

**Stochastic.** One constraint per scenario, named
``El3_export_fraction_of_total_RE__scen_<s>``.

**Skipped** when the bus, the export link or the drawing links are missing.

.. note::

   The docstring states the limit as :math:`\alpha/(1-\alpha)`. The code
   uses :math:`\alpha`, as written above.

---

.. _cc-grid-connection:

Shared grid connection capacity
-------------------------------

**Function:** ``add_grid_connection_shared_capacity_constraint``
(``scripts/helpers.py``)

**Rule.** The import link ``DK1_to_ElDK1_buy`` and the export link
``El3_to_DK1`` represent one physical grid connection. Their capacities are
set equal:

.. math::

   P^{\mathrm{import}} = P^{\mathrm{export}}

The import link pays the capital cost. The export link's capital cost is set
to zero in ``build_network``. Each link's own bound
:math:`p_t \le P` then limits its hourly flow.

**Applied** when ``n.meta["consolidated_grid_connection"]`` is set and both
links exist. One constraint, shared across scenarios.

**Reporting.** ``snakemake_plot.py`` splits the shared cost back onto the two
links.

---

.. _cc-stores:

Storage power-to-energy limits
------------------------------

**Function:** ``add_custom_constraints_stores`` (``scripts/helpers.py``)

**Rule.** For a storage built as a Store plus charging/discharging links, the
link power capacity is limited by the store energy capacity:

.. math::

   P^{\mathrm{link}} \;\le\; f \cdot E^{\mathrm{store}}

.. list-table::
   :header-rows: 1
   :widths: 30 25 20 25

   * - Link
     - Store
     - :math:`f`
     - ``n_config`` key
   * - ``TES DH HX``
     - ``TES DH storage``
     - 1 / ``min_max_hours``
     - ``TES DH``
   * - ``TES concrete HX``
     - ``TES concrete storage``
     - 1 / ``min_max_hours``
     - ``TES concrete``
   * - ``TES concrete El charger``
     - ``TES concrete El storage``
     - 1 / ``min_max_hours_charge``
     - ``TES concrete El``
   * - ``TES concrete El discharger``
     - ``TES concrete El storage``
     - 1 / ``min_max_hours_discharge``
     - ``TES concrete El``
   * - TES HX, charger, discharger
     - matching TES store
     - ``ramp limit up`` / ``down``
     - ``TES DH``, ``TES concrete``, ``TES concrete El``
   * - ``battery charger``
     - ``battery``
     - ``ramp limit up``
     - ``battery``
   * - ``battery discharger``
     - ``battery``
     - ``ramp limit down``
     - ``battery``

A bound is skipped when :math:`f` is blank, zero, or the link or store is
missing. One constraint per bound, shared across scenarios.

.. warning::

   The battery and TES bounds use ``ramp limit up`` / ``ramp limit down``
   directly as :math:`f`. Since the 15-minute update, ramp limits in
   ``n_config`` are given in hours to ramp from 0 to 100 %. These keys are
   blank by default, so the bounds are inactive. If they are set, the value
   is read as a power-to-energy ratio, not as hours.

---

.. _cc-shared-reactor:

Shared reactor capacity
-----------------------

**Function:** ``add_shared_capacity_constraints`` (``scripts/helpers.py``).
The groups are set up at build time by ``consolidate_shared_capacity``
(``scripts/prepare_network.py``) and stored in ``n.meta["shared_capacity"]``.

**Why.** Some reactors are modelled as one link per operating mode.
Biomethanation fed with biogas and fed with pure CO\ :sub:`2` are two ends
of the gas composition one reactor can see. As separate links, each mode
would be sized and paid on its own, so modes run alternately would pay for
two reactors.

**Reactor use.** Each mode link :math:`l` uses :math:`k_l` units of reactor
per MW at ``bus0`` (H\ :sub:`2` input):

.. math::

   k_l = \frac{\text{capital cost}(l)}{\text{capital cost}(\text{reference})}

The reference is the mode with the highest capital cost per MW
(:math:`k = 1`). The costs already scale with the inlet gas flow, so
:math:`k` is the ratio of inlet flows, and a mode run alone costs the same
as with separate reactors. For biomethanation, :math:`k = 1216/1552 = 0.784`
for the CO\ :sub:`2` mode: in biogas mode the CH\ :sub:`4` in the biogas
also flows through the reactor.

**Payer.** The extendable mode with the highest :math:`k` pays the reactor.
The other extendable modes get ``capital_cost = 0``.

**Rule 1, reactor use** (``shared_capacity__<group>``), one row per snapshot
and scenario:

.. math::

   \sum_{l} k_l \, p_{l,t} \;\le\; \sum_{c} k_c \, P_c \qquad \forall t

where :math:`l` are all mode links and :math:`c` are the paying link and the
``EXI_`` links (existing capacity). Run alternately, the reactor is sized for
the larger mode; run together, for the sum.

**Rule 2, tied sizes** (``shared_capacity_tie__<group>__<link>``), one row
per other extendable mode:

.. math::

   k_l \, P_l = k_{\mathrm{payer}} \, P_{\mathrm{payer}}

Each mode's capacity then shows what the reactor can do in that mode, in
the results and when the rolling horizon fixes capacities.

**Rolling horizon.** Only rule 1 is added, with the fixed capacities as
constants. Without it, each mode could run at its own full capacity in the
same hour, using the reactor more than once.

**Reporting.** ``reallocate_shared_capacity_capex`` (called in
``snakemake_plot.py``) splits the paying link's reactor cost over the
extendable modes by reactor use over the year,
:math:`\sum_t w_t k_l p_{l,t}`. The levelised cost per mode (LCOP) then
includes its share of the reactor. This changes reporting only.

**Config.** ``shared_capacity`` in ``config.yaml``
(:ref:`config-shared-capacity`). ``shared_capacity: {}`` switches it off.

---

.. _cc-site-pipes:

Site network pipes
------------------

**Functions:** ``add_bidirectional_sync`` and ``add_corridor_build_binaries``
(``scripts/site_networks.py``)

Each pipe of a site network (H2, CO2, heat) is a forward link and a
``-reversed`` link, as in PyPSA-Eur, so that losses and pumping apply in
the direction of flow.

**Rule 1, one capacity** (``pipe__bidirectional_sync``), one row per pipe:

.. math::

   P_{\mathrm{reversed}} = P_{\mathrm{forward}}

The reversed link carries no capital cost.

**Rule 2, build decision** (``pipe__build_if_used``), step 1 only. A binary
:math:`b` per pipe with a fixed cost :math:`F` per km:

.. math::

   P_{\mathrm{forward}} \le M \, b, \qquad
   \text{objective} \mathrel{+}= F \, L \, b

:math:`M` is an upper bound on the pipe capacity and :math:`L` the route
length. Step 1 is a MILP that chooses the corridors. Step 2 removes the
pipes not built and solves the LP with the cost per MW per km only, so
duals are available.

**Rolling horizon.** Neither rule: capacities are fixed.

---

Adding a new custom constraint
------------------------------

1. Write the function in ``scripts/helpers.py``. Skip with a warning when
   components are missing; do not raise.
2. Call it in ``build_model_solve_network``.
3. Use ``"__"`` in the constraint name, so its dual is exported.
4. Add a section on this page and a row in the summary table.
5. Rolling horizon runs add no custom constraints, except per-snapshot rules
   that couple several components (currently only the shared reactor). For
   MGA, re-apply it in the MGA solve.
