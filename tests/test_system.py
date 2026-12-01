"""Pruebas automáticas del sistema (pytest).  Ejecutar:  python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SimConfig, DEMO_CONFIG  # noqa: E402
from src.environment.simulation import Simulation  # noqa: E402
from src.environment.urban_map import UrbanMap  # noqa: E402
from src.algorithms.value_iteration import value_iteration, policy_iteration, greedy_path  # noqa: E402
from src.algorithms.belief_state import BeliefState, bayes_binary, likelihoods  # noqa: E402
from src.algorithms.planning import bfs_distances  # noqa: E402
from src.communication import messages as M  # noqa: E402


def small_cfg(**kw):
    base = dict(seed=3, horizon=40, log_events=True)
    base.update(kw)
    return SimConfig(**base)


# ------------------------------------------------------------------ entorno
def test_map_topology():
    m = UrbanMap(25, 4)
    assert m.traversable[0, 0] and m.building[1, 1]
    assert all(m.traversable[h] for h in m.hospitals) and all(m.traversable[d] for d in m.depots)
    assert set(np.unique(m.sector_map)) == {0, 1, 2, 3}
    assert all(len(m.access[b]) > 0 for b in map(tuple, np.argwhere(m.edge_building)))


def test_environment_initialization():
    sim = Simulation(small_cfg())
    w, cfg = sim.world, sim.cfg
    assert len(w.civilians) == cfg.n_civilians
    assert all(sim.map.edge_building[c.pos] for c in w.civilians)
    assert (w.fire > 0).sum() == cfg.n_init_fires
    n_street = int(sim.map.street.sum())
    assert abs((w.rubble > 0).sum() - round(cfg.init_block_frac * n_street)) <= 1
    for p in list(sim.map.hospitals) + list(sim.map.depots):
        assert w.rubble[p] == 0


def test_agents_created_with_roles():
    sim = Simulation(small_cfg())
    roles = [a.role for a in sim.agents]
    assert roles.count("rubble") == 3 and roles.count("ambulance") == 4 and roles.count("fire") == 3
    assert len(sim.coordinators) == 4
    assert len({a.id for a in sim.agents}) == len(sim.agents)
    for a in sim.agents:
        assert sim.map.traversable[a.pos] and a.fuel == sim.cfg.fuel_max


def test_reproducibility_same_seed():
    m1 = Simulation(small_cfg(seed=11, horizon=60)).run()
    m2 = Simulation(small_cfg(seed=11, horizon=60)).run()
    for k in ("rescued", "dead", "cells_burned", "roads_cleared", "cumulative_reward", "messages_sent"):
        assert m1[k] == m2[k]


def test_fire_spreads_and_burns_out():
    cfg = small_cfg(fire_p_spread=0.5, fire_p_grow=1.0, building_fuel=6.0, n_init_fires=1)
    sim = Simulation(cfg)
    w = sim.world
    for _ in range(15):
        w.step_fire()
    assert w.ever_burned.sum() > 1          # propagación
    assert w.burnt.sum() >= 1               # consumo del combustible


def test_aftershock_blocks_roads_and_affects_world():
    sim = Simulation(small_cfg(aftershock_block_p=1.0))
    w = sim.world
    before = int((w.rubble > 0).sum())
    nb, _ = w.aftershock(1, (12, 12), 4, sim.agents, np.random.default_rng(0))
    assert nb > 0 and (w.rubble > 0).sum() > before
    assert w.dusty and w.comm_disrupted and w.danger[12, 12] > 0
    occupied = {a.pos for a in sim.agents}
    assert all(w.rubble[p] == 0 or p not in occupied for p in occupied)


def test_scripted_aftershock_in_demo():
    cfg = DEMO_CONFIG.with_(record_frames=False, horizon=35)
    sim = Simulation(cfg)
    sim.run()
    assert any(e["event"] == "aftershock" and e["t"] == 30 for e in sim.events)


def test_civilian_health_decays_and_dies():
    sim = Simulation(small_cfg())
    c = sim.world.civilians[0]
    c.hp, c.decay = 1.0, 2.0
    sim.world.step_civilians(1)
    assert c.state == "dead"


# ---------------------------------------------------------- acciones válidas
def test_move_into_rubble_fails_and_is_reported():
    sim = Simulation(small_cfg())
    a = sim.agents[0]
    a.pos = (0, 1)
    sim.world.rubble[0, 2] = 2
    sim._execute({x.id: (("move", (0, 1)) if x is a else ("stay",)) for x in sim.agents})
    assert a.pos == (0, 1) and a.move_failed == (0, 2)


def test_clear_action_reduces_rubble():
    sim = Simulation(small_cfg())
    r = next(a for a in sim.agents if a.role == "rubble")
    r.pos = (0, 1)
    sim.world.rubble[0, 2] = 2
    for _ in range(2):
        sim._execute({x.id: (("clear", (0, 2)) if x is r else ("stay",)) for x in sim.agents})
    assert sim.world.rubble[0, 2] == 0 and sim.counters["cleared"] >= 1
    assert r.fuel < sim.cfg.fuel_max


def test_rescue_and_unload_cycle():
    sim = Simulation(small_cfg())
    amb = next(a for a in sim.agents if a.role == "ambulance")
    civ = sim.world.civilians[0]
    civ.buried = 1
    sim.world.fire[civ.pos] = 0
    amb.pos = sim.map.access[civ.pos][0]
    sim._execute({x.id: (("rescue", civ.pos) if x is amb else ("stay",)) for x in sim.agents})
    assert civ.state == "carried" and amb.load == [civ]
    amb.pos = sim.map.hospitals[0]
    sim._execute({x.id: (("unload",) if x is amb else ("stay",)) for x in sim.agents})
    assert civ.state == "rescued" and sim.counters["rescued"] == 1 and amb.load == []


def test_extinguish_consumes_water():
    sim = Simulation(small_cfg(extinguish_p=1.0))
    f = next(a for a in sim.agents if a.role == "fire")
    cell = (1, 1)
    sim.world.fire[cell] = 2
    f.pos = (0, 1)
    w0 = f.water
    for _ in range(2):
        sim._execute({x.id: (("extinguish", cell) if x is f else ("stay",)) for x in sim.agents})
    assert sim.world.fire[cell] == 0 and f.water == w0 - 2 and sim.counters["extinguished"] == 1


def test_refuel_restores_resources():
    sim = Simulation(small_cfg())
    f = next(a for a in sim.agents if a.role == "fire")
    f.pos, f.fuel, f.water, f.refuel_mode = sim.map.depots[0], 3.0, 0, True
    sim._execute({x.id: (("refuel",) if x is f else ("stay",)) for x in sim.agents})
    assert f.fuel == sim.cfg.fuel_max and f.water == sim.cfg.water_max and not f.refuel_mode


def test_cell_capacity_conflict():
    sim = Simulation(small_cfg(cell_capacity=1))
    a, b = sim.agents[0], sim.agents[1]
    a.pos, b.pos = (0, 1), (0, 3)
    sim.world.rubble[0, 2] = 0
    acts = {x.id: ("stay",) for x in sim.agents}
    acts[a.id], acts[b.id] = ("move", (0, 1)), ("move", (0, -1))
    sim.rng_act = np.random.default_rng(1)
    sim.cfg.slip = 0.0
    sim._execute(acts)
    assert sim.counters["conflicts"] >= 1


# ------------------------------------------------------------- creencias
def test_bayes_update_matches_closed_form():
    prior = np.array([0.15])
    l1, l0 = likelihoods("blk", np.array([0.1]))
    post = bayes_binary(prior, np.array([True]), l1, l0)
    expected = 0.9 * 0.15 / (0.9 * 0.15 + 0.1 * 0.85)
    assert np.isclose(post[0], expected)


def test_belief_converges_with_repeated_observations():
    m = UrbanMap()
    b = BeliefState(m, SimConfig())
    cell = (0, 2)
    for _ in range(5):
        obs = {"rr": np.array([0]), "cc": np.array([2]), "eps": np.array([0.2]), "blk": np.array([True]),
               "civ": np.array([False]), "fire": np.array([False]), "hp": np.array([np.nan]),
               "fint": np.array([0.0])}
        b.update(obs, 1)
    assert b.p_blk[cell] > 0.99
    h0 = BeliefState(m, SimConfig()).entropy()
    assert b.entropy() < h0


def test_noise_increases_belief_entropy():
    h = []
    for e in (0.0, 0.3):
        sim = Simulation(small_cfg(noise=e, horizon=40, policy="nocoord"))
        sim.run()
        h.append(np.mean(sim.series["entropy"][-10:]))
    assert h[1] > h[0]


# ------------------------------------------------------------- planificación
def test_value_iteration_converges_and_reaches_goal():
    pp = np.ones((7, 7))
    pp[3, 1:6] = 0.0
    gm = np.zeros((7, 7), bool)
    gm[6, 3] = True
    res = value_iteration(pp, gm, np.zeros((7, 7)), 0.95, eps=1e-3)
    assert res.converged
    path = greedy_path(res.V, (0, 3), pp, gm)
    assert path[-1] == (6, 3)
    assert all(pp[c] > 0 for c in path)


def test_vi_and_pi_agree():
    pp = np.ones((6, 6))
    pp[2, :4] = 0
    gm = np.zeros((6, 6), bool)
    gm[5, 0] = True
    hz = np.zeros((6, 6))
    res = value_iteration(pp, gm, hz, 0.9, eps=1e-6)
    V, pi, it = policy_iteration(pp, gm, hz, 0.9)
    assert np.max(np.abs(V - res.V)[pp > 0]) < 1e-3


def test_gamma_controls_iterations_and_horizon():
    pp = np.ones((1, 40))
    gm = np.zeros((1, 40), bool)
    gm[0, 0] = True
    z = np.zeros((1, 40))
    r5 = value_iteration(pp, gm, z, 0.5)
    r99 = value_iteration(pp, gm, z, 0.99)
    assert r99.iterations > r5.iterations
    assert np.isclose(r5.V[0, 39], -2.0, atol=1e-3)           # sin gradiente lejos del objetivo
    assert r99.V[0, 39] > r99.V[0, 38] - 5 and r99.V[0, 38] > r99.V[0, 39]


def test_bfs_distances():
    pp = np.ones((3, 3), bool)
    pp[1, 1] = False
    d = bfs_distances(pp, [(0, 0)])
    assert d[2, 2] == 4 and d[1, 1] == -1


# ---------------------------------------------------- comunicación y CNP
def test_message_bus_delay_and_loss():
    bus = M.MessageBus(np.random.default_rng(0))
    bus.send(M.Message(M.INFORM, "a", "b", {}, 0))
    assert bus.inbox("b") == []
    bus.deliver()
    assert len(bus.inbox("b")) == 1
    bus.p_loss = 1.0
    bus.send(M.Message(M.INFORM, "a", "b", {}, 1))
    bus.deliver()
    assert bus.inbox("b") == [] and bus.stats["lost"] == 1


def test_contract_net_assigns_tasks_and_completes():
    sim = Simulation(small_cfg(horizon=80, policy="hybrid"))
    sim.run()
    ev = [e["event"] for e in sim.events]
    assert "cfp" in ev and "task_awarded" in ev and "agent_commit" in ev and "task_done" in ev
    assert sim.bus.stats["sent_propose"] > 0 and sim.bus.stats["sent_accept-proposal"] > 0


def test_unique_assignment_per_task():
    sim = Simulation(small_cfg(horizon=60, policy="hybrid"))
    for _ in range(60):
        sim.step()
        committed = [a.task["tid"] for a in sim.agents if a.task and not a.task.get("tentative")
                     and a.task.get("manager")]
        assert len(committed) == len(set(committed))


def test_coordinator_is_not_omniscient():
    sim = Simulation(small_cfg(horizon=1, policy="hybrid"))
    sim.step()
    c = sim.coordinators[0]
    true_blk = sim.world.rubble > 0
    assert np.mean((c.belief.p_blk > 0.5) == true_blk) < 1.0


def test_reactive_override_on_aftershock():
    cfg = small_cfg(scripted_aftershocks=((3, 4, 4, 5),), horizon=8, policy="hybrid")
    sim = Simulation(cfg)
    sim.run()
    assert sum(a.stats["reactive_overrides"] for a in sim.agents) > 0


def test_fuel_management():
    sim = Simulation(small_cfg(horizon=60, fuel_max=40.0))
    sim.run()
    assert any(e["event"] == "refuel_mode" for e in sim.events)


@pytest.mark.parametrize("policy", ["reactive", "oracle", "hybrid", "nocoord"])
def test_full_episode_runs(policy):
    m = Simulation(SimConfig(seed=5, policy=policy, horizon=120, log_events=False)).run()
    assert m["steps"] > 0
    assert m["rescued"] + m["dead"] <= m["civilians"]
    assert 0.0 <= m["survival_rate"] <= 1.0


# -------------------------------------------- arquitectura estilo JADE y 3D
def test_host_agent_and_df_service():
    sim = Simulation(small_cfg())
    assert sim.host.id == "Host"
    assert len(sim.df.search_by_role("rubble")) == sim.cfg.n_rubble
    assert len(sim.df.search_by_role("ambulance")) == sim.cfg.n_ambulance
    assert len(sim.df.search_by_role("fire")) == sim.cfg.n_fire
    assert len(sim.df.search_by_role("coordinator")) == 4
    assert sim.df.get_agent("Host") is sim.host
    assert sim.df.get_agent("C0") is sim.coordinators[0]


def test_jade_behaviours_registered():
    from src.agents.behaviours import ParallelBehaviour, TickerBehaviour, OneShotBehaviour
    sim = Simulation(small_cfg())
    for a in sim.agents:
        assert a.aid.local_name == a.id
        assert len(a.behaviours) == 3
    for c in sim.coordinators:
        assert c.aid.local_name == c.id
        assert len(c.behaviours) == 1
    # verificar comportamientos compuestos (Ticker / OneShot / Parallel)
    hits = []

    class _Once(OneShotBehaviour):
        def on_execute(self, s=None):
            hits.append("once")

    class _Tick(TickerBehaviour):
        def on_tick(self, s=None):
            hits.append("tick")

    pb = ParallelBehaviour(sim.host)
    pb.add_sub_behaviour(_Once(sim.host))
    pb.add_sub_behaviour(_Tick(sim.host, period_steps=2))
    pb.action(sim)
    pb.action(sim)
    assert hits == ["once", "tick"]


def test_visual_acl_beams_and_manual_aftershock():
    sim = Simulation(small_cfg(horizon=15, policy="hybrid"))
    sim.bus.record_visuals = True
    for _ in range(10):
        sim.step()
    assert len(sim.bus.acl_logs) > 0
    sim.bus.decay_beams(2.0)
    assert sim.bus.radio_beams == []
    before = sim.counters["aftershocks"]
    sim.trigger_manual_aftershock((12, 12), radius=3)
    assert sim.counters["aftershocks"] == before + 1


def test_camera_3d_projection():
    from src.visualization.engine3d import Camera3D
    cam = Camera3D()
    p2, depth = cam.project((0.0, 0.0, 0.0), (400, 300))
    assert isinstance(p2[0], int) and isinstance(p2[1], int) and depth > 0
    cam.set_mode(2)
    assert cam.mode_index == 2
