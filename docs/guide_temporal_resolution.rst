.. SPDX-FileCopyrightText: Contributors to GreenBubble
.. SPDX-License-Identifier: CC-BY-4.0

.. _guide-temporal-resolution:

Temporal Resolution
===================

GreenBubble models a full year at a configurable time step, from 15 minutes
(35 040 snapshots) to a day (365). The default configuration uses the step
set in ``config/config.default.yaml``. For exploratory runs, sensitivity
studies, or when using the open-source HiGHS solver, a coarser step can cut
solve times significantly with acceptable accuracy trade-offs.

---

How it works
------------

``clustering.temporal.resolution`` sets the model time step. It must be a
multiple of 15 minutes that divides a day (``"15min"``, ``"30min"``, ``"1h"``,
``"4h"``, ``"8h"``, ``"24h"``, ...); ``false`` means ``"1h"``. The network is
built directly at that step:

- **Input data** (prices, capacity factors, CO\ :sub:`2` intensity, demands)
  are stored at their native resolution (15 min, hourly, daily or monthly,
  UTC index) and brought to the model step when loaded
  (:func:`scripts.preprocessing.to_resolution`): held on a 15-minute grid,
  then averaged over each step.
- **Snapshot weightings** → the step length in hours, so annual energy and
  cost totals add up to 8 760 h at any resolution.
- **Ramp limits** (``ramp limit up`` / ``ramp limit down`` in ``n_config``)
  → given as the time in hours to ramp from 0 to 100 % of capacity, and
  converted per snapshot as ``step / ramp time``
  (:func:`scripts.helpers.scale_ramp_limits`). A ramp time of 12.5 h gives
  0.02 per 15-min step, 0.08 per hour and 0.64 per 8-h step. A ramp time
  shorter than the step cannot bind and is dropped.
- **Thresholds** (RFNBO price or emission limit) are applied at the data's
  native resolution and then averaged, so the allowed share is the same at
  any step.

PyPSA automatically scales investment and operational costs by snapshot
weightings, so the LP objective remains consistent regardless of resolution.

---

Quick start
-----------

Add to ``config/config.yaml``::

   clustering:
     temporal:
       resolution: "4h"

Then run as normal::

   snakemake -n          # verify 2 190 snapshots appear in the plan
   snakemake --cores 4

Outputs land in the same folder as a full-resolution run, the folder name does
not encode the resolution, so use a distinct ``run_name`` if you want to keep
both results::

   clustering:
     temporal:
       resolution: "4h"
   run_name: "4h_test"

---

Choosing a resolution
---------------------

.. list-table::
   :widths: 15 15 70
   :header-rows: 1

   * - resolution
     - snapshots
     - guidance
   * - ``"15min"``
     - 35 040
     - Sub-hourly dynamics (e.g. 15-min prices from 2025, fast ramping).
       Longest solves.
   * - ``"1h"`` / ``false``
     - 8 760
     - Hourly accuracy.  Required for final results and publication runs.
   * - ``"4h"``
     - 2 190
     - Good balance — captures most diurnal variability; ~4× faster.
       Recommended for iterative scenario development.
   * - ``"8h"``
     - 1 095
     - Suitable for large parameter sweeps.  Some peak-shaving behaviour
       is smoothed out.
   * - ``"24h"``
     - 365
     - Fast screening only.  Daily averaging loses all intra-day dynamics;
       storage dispatch results are not reliable at this resolution.

.. note::
   Sub-hourly steps (``"15min"``, ``"30min"``) are supported. A 15-minute
   year has 35 040 snapshots, so solves take longer than at 1 hour.

---

Limitations
-----------

**Stochastic mode**

Any resolution works with stochastic optimisation. Each scenario year is
brought to the model step on its own, so variability within a step is
averaged out in every scenario.

**Rolling horizon mode**

A rolling horizon run loads the solved network at ``network_path`` and keeps
its time resolution: ``horizon`` and ``overlap`` count snapshots of that
network. To dispatch at a finer step than the planning run, solve the
planning run at that step first.

---

Future work
-----------

Time-series aggregation via `tsam <https://tsam.readthedocs.io/>`_ (typical
periods or contiguous segments) is planned as a second phase.  tsam can
preserve chronological order (required for cyclic store constraints) through
contiguous segmentation, and typically gives better accuracy than uniform
resampling at the same number of segments.  When implemented it will be
available through the same ``clustering.temporal`` config block.

See also
--------

- :ref:`config-clustering` — full config reference
- :ref:`guide-rolling-horizon` — dispatch-only runs on a fixed network
- :func:`scripts.preprocessing.to_resolution`, :func:`scripts.helpers.scale_ramp_limits` — API reference
