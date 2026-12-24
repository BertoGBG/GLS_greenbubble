.. _site-networks:

Site Layout and Internal Networks
=================================

GreenBubble places the plants (agents) of an industrial cluster at given
positions on the site and connects them with internal carrier networks:
hydrogen, CO\ :sub:`2`, three heat circuits and electricity. Positions are
inputs; there is no siting optimisation. The capacities of the pipes and
cables are optimised together with the plants. The method follows the
network approach of PyPSA-Eur.

Code: ``scripts/site_layout.py``, ``scripts/site_networks.py`` and
``scripts/site_plot.py``. Configuration: the ``site`` section of
``config.yaml`` (:ref:`config-site`).

---

Site layout
-----------

Positions are offsets in km from the site location (``latitude``,
``longitude``). The default layout is a square grid of ``n_side`` ×
``n_side`` positions with spacing ``spacing_km``, named ``P00``, ``P01``, …
row by row from the south-west. A CSV file with columns ``name, dx_km,
dy_km`` can replace the grid (``layout: file``).

Two edge positions lie outside the grid: ``POC``, the point of connection to
the electricity grid, and ``RE``, the renewable park. ``site.agents`` assigns
each agent to a position. Several agents can share a position.

The offsets are converted to longitude ``x`` and latitude ``y``, the bus
coordinates of PyPSA. The route length between two positions is the
great-circle distance times ``detour_factor`` (default 1.5), which accounts
for roads and existing installations. At site scale the great-circle and
planar distances agree to within 0.1 m.

---

From hubs to positions
----------------------

The single-site model connects all plants through one hub bus per carrier
(``H2 distribution``, ``CO2 distribution``, ``Heat MT``, ``Heat DH``,
``Heat LT``). The network is first built in this form. Then each hub listed
in ``site.networks`` is replaced by one bus per position, ``"{position}
{carrier}"`` (for example ``P05 H2``), with the position's coordinates.

Each component connected to a hub moves according to these rules:

1. A component owned by an agent moves to that agent's position. Ownership
   comes from the record of which agent function created which component.
2. A site-level component (``symbiosis`` or ``external_grids``) with another
   bus owned by an agent moves to that agent's position. If it is the hub
   pipe of the single-site model, its capital cost is set to zero, because
   the site network now carries that cost.
3. A site-level link that joins only hubs and shared sinks (``Heat amb``) is
   copied to every position that has all the hubs it joins. These are the
   heat cascades (MT → DH → LT) and the heat rejection to ambient, so heat
   cascades locally at each plant.
4. Any other site-level component (district heating export, the shared heat
   pump) is placed at the position of ``site.agents.symbiosis``.

The plant buses themselves (``El_meoh``, ``biogas``, …) keep their names.

---

Pipe networks: H2, CO2 and heat
-------------------------------

Each pipe network connects the positions that use the carrier.

**Candidate corridors.** As in PyPSA-Eur, the positions are triangulated
(Delaunay). The base set is the Gabriel graph: an edge is kept if the circle
with the edge as diameter contains no other position. The shortest remaining
Delaunay edges are then added until each position has ``min_degree`` edges.
``corridors: delaunay`` keeps all Delaunay edges, ``complete`` all pairs.

**Pipes.** Each corridor is one pipe, modelled as a forward link and a
``-reversed`` link, so that losses act in the direction of flow. The reversed
link has no capital cost, and its capacity equals the forward one
(:ref:`cc-site-pipes`). The efficiency is

.. math::

   \eta = (1 - \lambda)^{L}

with :math:`\lambda` the loss per km and :math:`L` the route length. A
pumping or compression term draws electricity at the sending position,
``el_per_MWh_km`` × :math:`L` per MWh transported.

**Costs.** The pipe cost comes from a technology row of the cost data:

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Network
     - Cost row
     - Notes
   * - H2
     - ``H2 pipe``
     - Electrolyser outlet pressure; no compression by default. SOEC
       hydrogen is compressed at the SOEC position.
   * - CO2
     - ``CO2 gas pipe``
     - Low-pressure gas (about 1 bar from upgrading). Capacities in t/h.
   * - Heat MT, DH, LT
     - ``PWH pipe``
     - One network per circuit. ``loss_per_km: cost`` takes the row's
       heat loss over its reference distance (2 % over 5 km).

By default the cost is linear in capacity, cost per MW per km × length, and
the problem stays an LP, as in PyPSA-Eur.

**Fixed cost per km (optional).** Real pipe costs have a large part per km
(trench, installation) that does not scale with capacity. With a linear cost
alone, a direct pipe to each consumer is as cheap as a shared main; the
Gabriel corridors restrict the routes so that trees form anyway. With
``fixed_share > 0``, a share of the cost at ``reference_capacity_MW`` becomes
a fixed cost per km, and the network is designed in two steps:

1. A MILP with one binary build decision per pipe chooses the corridors.
2. The pipes not built are removed, and the LP is solved with the cost per
   MW per km only, so duals are available. The fixed cost of the built pipes
   is added to the objective as a constant.

The split keeps the linear cost exact at ``reference_capacity_MW``. It is
meant for size-dependent cost data and for heat integration.

---

Electricity: radial cables
--------------------------

The electricity network is a radial distribution grid, not a meshed
transmission grid, so it needs no power flow. Each agent's electricity bus
is fed by one link from the grid side at ``POC`` and one from the renewable
bus at ``RE``. Both already exist in the single-site model. On the site, each
gets a route length, a cable cost per MW per km (``site.electricity.cable``)
and an efficiency :math:`(1 - \lambda)^{L}`. The export link from ``RE`` to
``POC`` is treated the same way.

---

Pinned buses
------------

After the networks are built, every bus gets the ``location``, ``x`` and
``y`` of a position: agent buses that of their agent, all buses of the
external grids (electricity, natural gas, district heating grid, ambient
heat sink) that of the grid connection ``POC``, and other site-level buses
that of ``site.agents.symbiosis``. PyPSA tools then work on the site directly:

- ``n.plot(geomap=False)`` draws one node per position, because all buses of
  a position share its coordinates; links inside a plant have zero length.
- ``n.statistics.optimal_capacity(groupby=["location", "carrier"])`` gives
  the capacities by position.

Plots
-----

The plot step writes two maps in the run's ``plots`` folder:

- ``*_site_map.png``: one map in the style of the PyPSA-Eur network maps.
  Each position has a pie of the capacity built there by technology (area
  proportional to MW). Each built corridor shows one line per carrier, side
  by side, with width scaled per carrier. Electricity cables from the grid
  connection and the renewable park are dashed lines. Drawn in km with a
  scale bar.
- ``*_site_networks.png``: one panel per pipe network with built pipes, and
  one for the electricity cables, with the capacity on each line (MW; t/h
  for CO2).

---

Current limits
--------------

- Pipe and cable costs are linear placeholders: ``HVAC underground`` is a
  transmission-level cable cost, and the fixed/variable split needs
  size-dependent data.
- Heat pumping, CO2 blower and cable losses are set to zero until
  coefficients are available.
- The number of heat circuits is fixed at three, but the network code takes
  the circuits from configuration, so a later heat-integration method can
  change them.
