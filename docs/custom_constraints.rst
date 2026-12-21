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
     - no, by design
     - ``optimize_with_rolling_horizon`` is called without
       ``extra_functionality``. Capacities come fixed from the planning
       solve, and the rolling horizon is a dispatch-only run. A rule that
       must also hold in dispatch has to be built from network components,
       not added here.
   * - Near-optimal / MGA (other branches)
     - only if re-applied
     - PyPSA's ``optimize_mga*`` does not call ``extra_functionality``.
       Each custom constraint must be re-applied in the MGA solve.

Constraint names that contain ``"__"`` are exported with their duals by
``export_constraint_duals``.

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

Planned
-------

.. _cc-shared-reactor:

Shared reactor capacity (methanation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Not implemented yet.*

**Rule.** The biogas and CO\ :sub:`2` modes of biomethanation run in one
reactor. In every snapshot, the reactor use of both modes together is limited
by one reactor capacity, which is paid once:

.. math::

   p^{\mathrm{CO_2}}_t + k \, p^{\mathrm{biogas}}_t \;\le\; P
   \qquad \forall t

with :math:`k = 1552/1216 = 1.276` on the e-CH\ :sub:`4` basis, from the
technology-data investment ratio (reactor size follows inlet gas flow).

This is a per-snapshot dispatch rule, so it must also hold in rolling horizon
runs, which add no custom constraints. It is therefore planned as network
components rather than a linopy constraint: each mode gets a port on a
reactor bus, and one generator on that bus carries :math:`P` and the capital
cost.

---

Adding a new custom constraint
------------------------------

1. Write the function in ``scripts/helpers.py``. Skip with a warning when
   components are missing; do not raise.
2. Call it in ``build_model_solve_network``.
3. Use ``"__"`` in the constraint name, so its dual is exported.
4. Add a section on this page and a row in the summary table.
5. Rolling horizon runs do not apply it. If the rule must hold in dispatch,
   build it from network components instead. For MGA, re-apply it in the
   MGA solve.
