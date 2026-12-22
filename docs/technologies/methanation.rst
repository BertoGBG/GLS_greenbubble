.. SPDX-FileCopyrightText: Contributors to GreenBubble
.. SPDX-License-Identifier: CC-BY-4.0

.. _tech-methanation:

Methanation
===========

Agent: ``n_flags.methanation``. Consumes hydrogen, CO₂ and biogas from the shared buses and sells methane to the gas grid. Requires ``electrolysis``, ``biogas`` and ``symbiosis``.

.. figure:: /_static/model/tech_methanation.svg
   :width: 100%
   :alt: methanation links and bus connections

   The four methanation routes and their bus connections. All four compete for ``eCH4 collection``. Each port shows the bus number and the efficiency per unit of ``bus0``; negative
   values are inputs. Notes on a bus list its connectors, compressors, stores and generators.
   Drawn from the network with every technology enabled.


Two technology pathways are available.  Both convert H₂ + CO₂ (or H₂ +
biogas) into synthetic methane:

**Catalytic methanation** (``methanation CO2``, ``methanation biogas``)
  — Sabatier reaction.  A long ramp time and a minimum load (applied only
  when ``committable: true``) reflect the thermal inertia of the catalyst bed.

**Biomethanation** (``biomethanation CO2``, ``biomethanation``)
  — Biological hydrogenotrophic process (trickle-bed reactor).
  Much shorter ramp time than catalytic methanation; no minimum load
  constraint in the default configuration.

Ramp limits are set in ``n_config`` as the time in hours to ramp from 0 to
100 % of capacity (values in ``config/n_config.default.yaml``). They are
converted to the model time step at build time, so they hold at any
resolution (see :ref:`guide-temporal-resolution`).

Both are modelled as ``Link`` components.  The feed can be CO₂ (from the
CO₂ distribution bus) or raw biogas (from the biogas bus).

Shared reactor capacity
-----------------------

The CO₂ and biogas links of one pathway are two operating modes of the same
reactor: pure CO₂ and raw biogas are the two ends of the gas composition the
reactor can see. Both modes share one reactor capacity, which is paid once
(``shared_capacity`` in ``config.yaml``).

The reactor is sized by its inlet gas flow. In biogas mode the CH₄ in the
biogas also flows through the reactor, so one MW of H₂ uses more reactor than
in CO₂ mode. Each mode's reactor use per MW of H₂, :math:`k`, is the ratio of
the two modes' capital costs, which already scale with the inlet gas flow. The
biogas mode has :math:`k = 1` and pays the reactor; the CO₂ mode has
:math:`k < 1` and no capital cost of its own.

In every snapshot the two modes together use at most the reactor capacity:

.. math::

   p^{\mathrm{biogas}}_t + k \, p^{\mathrm{CO_2}}_t \;\le\; P^{\mathrm{reactor}}

So a reactor run alternately in the two modes is sized for the larger use,
not paid twice, and a mode run alone costs the same as before. The
constraint also holds in rolling horizon runs. See :ref:`cc-shared-reactor`
for the full definition and :ref:`config-shared-capacity` for the setting.
