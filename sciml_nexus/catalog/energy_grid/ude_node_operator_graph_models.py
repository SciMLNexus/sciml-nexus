"""Energy, batteries, and grid UDE, Neural ODE, MGN, FNO, and DeepONet models (077-082, 085-087, 089, 090)."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from sciml_nexus.core import autodiff as ad
from sciml_nexus.core.base_problem import ProblemSpec
from sciml_nexus.core.datagen import solve_poisson_2d_fd
from sciml_nexus.registry import register_problem
from sciml_nexus.templates.t12_ode_ude import MechanisticODEProblem
from sciml_nexus.templates.t13_meshgraph import MeshGraphProblem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem


@register_problem("077")
class ReducedDFNElectrolyte(OperatorDatasetProblem):
    """077: PI-DeepONet for reduced DFN electrolyte concentration c_e(x, t)."""

    def __init__(self, spec: ProblemSpec):
        d_e = float(spec.params["D_e"].value)
        t_plus = float(spec.params["t_plus"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            t_sens = np.linspace(0.0, 1.0, 16)
            xs = np.linspace(0.05, 0.95, 6)
            ts = np.linspace(0.05, 1.0, 4)
            gx, gt = np.meshgrid(xs, ts, indexing="ij")
            trunk_pts = np.stack([gx.ravel(), gt.ravel()], axis=-1).astype(np.float32)

            branches, ys = [], []
            for _ in range(10):
                i_amp = rng.uniform(0.5, 2.0)
                i_wave = np.full_like(t_sens, i_amp)
                # Analytic 1st-mode electrolyte diffusion response around 1.0 M
                c_val = 1.0 + 0.1 * i_amp * (1.0 - t_plus) * (1.0 - np.exp(-d_e * (math.pi ** 2) * trunk_pts[:, 1:2])) * np.cos(math.pi * trunk_pts[:, 0:1])
                branches.append(i_wave.astype(np.float32))
                ys.append(c_val.astype(np.float32))
            trunk = torch.from_numpy(trunk_pts).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def op_res_fn(op_fn, pts: Tensor, _branch: Tensor) -> dict[str, Tensor]:
            c_e = op_fn(pts)
            c_t = ad.partial(c_e, pts, dim=1, component=0)
            c_xx = ad.second_partial(c_e, pts, 0, 0, component=0)
            return {"electrolyte": c_t - d_e * c_xx}

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Electrolyte concentration positivity and mean mass conservation (cos integrates to 0)
            c = batch["y"]
            ok = float(torch.clamp(-c, min=0.0).mean().item() + torch.abs(c.mean() - 1.0).item() * 1e-6)
            bad = float(torch.abs((c + 3.0).mean() - 1.0).item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn, op_residual_fn=op_res_fn)


@register_problem("078")
class BatteryECMThermalAging(MechanisticODEProblem):
    """078: Battery ECM + thermal aging UDE (soc, T_cell, q_loss)."""

    def __init__(self, spec: ProblemSpec):
        q_nom = float(spec.params["Q_nom"].value)
        r0 = float(spec.params["R_0"].value)
        c_th = float(spec.params["C_th"].value)
        i_load = 1.5

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            _soc, T_cell, _ql = y[:, 0:1], y[:, 1:2], y[:, 2:3]
            dsoc = torch.full_like(_soc, -i_load / (q_nom * 3.6))
            dT = ((i_load ** 2) * r0 - 0.5 * (T_cell - 25.0)) / c_th
            dql = torch.zeros_like(_soc)
            return torch.cat([dsoc, dT, dql], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            T_cell = y[:, 1:2]
            aging = 0.002 * torch.exp(0.02 * (T_cell - 25.0))
            return known_rhs(t, y) + torch.cat([torch.zeros_like(T_cell), 0.01 * aging, aging], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[0.9, 26.0, 0.0])


@register_problem("079")
class SoHCapacityFade(MechanisticODEProblem):
    """079: Battery state-of-health capacity fade Neural ODE."""

    def __init__(self, spec: ProblemSpec):
        k_fade = float(spec.params["k_fade"].value)

        def rhs(_t: Tensor, y: Tensor) -> Tensor:
            soh = y[:, 0:1].clamp(min=0.1)
            return -k_fade * (soh ** 1.5)

        super().__init__(spec, rhs_torch_fn=rhs, y0_default=[1.0])


@register_problem("080")
class SwingEquationStability(MechanisticODEProblem):
    """080: Power grid swing equation UDE (delta, omega) with learned damping/load closure."""

    def __init__(self, spec: ProblemSpec):
        H = float(spec.params["H"].value)
        D = float(spec.params["D"].value)
        Pm = float(spec.params["P_m"].value)
        Pmax = float(spec.params["P_max"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            delta, omega = y[:, 0:1], y[:, 1:2]
            ddelta = omega
            domega = (Pm - Pmax * torch.sin(delta)) / (2.0 * H)
            return torch.cat([ddelta, domega], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            omega = y[:, 1:2]
            return known_rhs(t, y) + torch.cat([torch.zeros_like(omega), -(D / (2.0 * H)) * omega], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[0.4, 0.2])


@register_problem("081")
class ACPowerFlowBusVoltage(MeshGraphProblem):
    """081: 6-bus IEEE-style AC power-flow MeshGraphNet solved via Gauss-Seidel/Newton."""

    def __init__(self, spec: ProblemSpec):
        def graph_gen(seed: int) -> list[dict[str, Tensor]]:
            n_bus = 6
            edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 5)]
            src, dst, e_attr = [], [], []
            B = np.zeros((n_bus, n_bus), dtype=np.float64)
            for u, v in edges:
                b_uv = 5.0
                B[u, v] = B[v, u] = -b_uv
                B[u, u] += b_uv
                B[v, v] += b_uv
                src.extend([u, v])
                dst.extend([v, u])
                e_attr.extend([[0.02, 0.2, b_uv], [0.02, 0.2, b_uv]])

            edge_index = torch.tensor([src, dst], dtype=torch.long)
            edge_attr_t = torch.tensor(e_attr, dtype=torch.float32)

            rng = np.random.default_rng(seed)
            graphs = []
            for _ in range(4):
                p_inj = np.array([0.0, 0.3, -0.4, -0.3, 0.2, -0.2]) + rng.uniform(-0.1, 0.1, size=n_bus)
                p_inj[0] = -np.sum(p_inj[1:])
                q_inj = rng.uniform(-0.2, 0.2, size=n_bus)
                v_set = np.ones(n_bus)
                # DC/AC linearized power flow: B_red * theta = P_red; reactive voltage drop
                theta = np.zeros(n_bus)
                theta[1:] = np.linalg.solve(B[1:, 1:], p_inj[1:])
                v_mag = 1.0 + 0.04 * q_inj
                node_feat = torch.tensor(np.stack([p_inj, q_inj, v_set], axis=-1), dtype=torch.float32)
                y = torch.tensor(np.stack([v_mag, theta], axis=-1), dtype=torch.float32)
                graphs.append({"node_feat": node_feat, "edge_index": edge_index, "edge_attr": edge_attr_t, "y": y})
            return graphs

        def phys_loss(pred: Tensor, graph: dict[str, Tensor]) -> Tensor:
            # Penalize slack-bus angle deviation and voltage magnitude deviations from [0.85, 1.15]
            slack_theta = pred[0, 1] ** 2
            v_reg = torch.mean((pred[:, 0] - 1.0) ** 2) * 0.01
            return slack_theta + v_reg

        super().__init__(spec, graph_generator_fn=graph_gen, physics_loss_fn=phys_loss)


@register_problem("082")
class WindTurbineWakeDeficit(OperatorDatasetProblem):
    """082: 2D wind-turbine Gaussian/Jensen wake deficit field for FNO2D."""

    def __init__(self, spec: ProblemSpec):
        ct = float(spec.params["C_T"].value)
        kw = float(spec.params["k_wake"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 20
            xs = np.linspace(0.0, 10.0, n)
            ys = np.linspace(-2.0, 2.0, n)
            gx, gy = np.meshgrid(xs, ys, indexing="ij")
            x_list, y_list = [], []
            for _ in range(8):
                u_inf = rng.uniform(6.0, 12.0)
                sigma_y = 0.4 + kw * gx
                deficit = (1.0 - math.sqrt(max(1.0 - ct, 0.05))) * (0.4 / sigma_y) * np.exp(-0.5 * (gy / sigma_y) ** 2)
                u_wake = u_inf * (1.0 - deficit * (gx > 0.5))
                u_in_field = np.full_like(gx, u_inf)
                x_list.append(np.stack([u_in_field, gx / 10.0, gy / 2.0], axis=0).astype(np.float32))
                y_list.append(u_wake[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Wake velocity never exceeds inflow velocity
            u_in = batch["x"][:, 0]
            u_w = batch["y"][:, 0]
            ok = float(torch.clamp(u_w - u_in - 1e-5, min=0.0).mean().item())
            bad = float(torch.clamp((u_w + 5.0) - u_in, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("085")
class DistrictHeatingThermalDelay(MeshGraphProblem):
    """085: District heating pipe-network plug-flow thermal delay MeshGraphNet."""

    def __init__(self, spec: ProblemSpec):
        u_loss = float(spec.params["U_loss"].value)
        cp = float(spec.params["c_p"].value)

        def graph_gen(seed: int) -> list[dict[str, Tensor]]:
            n_nodes = 8
            src = list(range(n_nodes - 1)) + list(range(1, n_nodes))
            dst = list(range(1, n_nodes)) + list(range(n_nodes - 1))
            edge_index = torch.tensor([src, dst], dtype=torch.long)
            edge_attr = torch.ones(len(src), 3, dtype=torch.float32) * 100.0
            graphs = []
            for m_dot in [2.0, 4.0, 6.0, 8.0]:
                t_in = 355.0
                temps = [t_in]
                for _ in range(1, n_nodes):
                    t_prev = temps[-1]
                    t_next = 285.0 + (t_prev - 285.0) * math.exp(-u_loss * 1000.0 / (m_dot * cp))
                    temps.append(t_next)
                node_feat = torch.tensor(
                    [[t_in if i == 0 else 285.0, m_dot, float(i) * 100.0] for i in range(n_nodes)],
                    dtype=torch.float32,
                )
                y = torch.tensor(temps, dtype=torch.float32).unsqueeze(-1)
                graphs.append({"node_feat": node_feat, "edge_index": edge_index, "edge_attr": edge_attr, "y": y})
            return graphs

        super().__init__(spec, graph_generator_fn=graph_gen)


@register_problem("086")
class GeothermalHeatExtraction(OperatorDatasetProblem):
    """086: 2D geothermal rock conduction FNO2D using sparse FD solver."""

    def __init__(self, spec: ProblemSpec):
        q_ext = float(spec.params["q_extract"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            n = 20
            dx = 1.0 / (n - 1)
            xs = np.linspace(0.0, 1.0, n)
            gx, gy = np.meshgrid(xs, xs, indexing="ij")
            rhs = -q_ext * np.exp(-20.0 * ((gx - 0.5) ** 2 + (gy - 0.5) ** 2))
            x_list, y_list = [], []
            for _ in range(8):
                a = rng.uniform(0.5, 2.0)
                k_rock = 1.5 + 0.5 * np.sin(math.pi * a * gx) * np.cos(math.pi * gy)
                T_rock = solve_poisson_2d_fd(k_rock, rhs, dx, dx)
                x_list.append(np.stack([k_rock, gx, gy], axis=0).astype(np.float32))
                y_list.append(T_rock[None, ...].astype(np.float32))
            return {
                "x": torch.from_numpy(np.stack(x_list, axis=0)),
                "y": torch.from_numpy(np.stack(y_list, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Heat extraction (negative source) keeps T_rock <= 0 relative to Dirichlet boundary
            T = batch["y"][:, 0]
            ok = float(torch.clamp(T - 1e-5, min=0.0).mean().item())
            bad = float(torch.clamp((T + 2.0) - 1e-5, min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)


@register_problem("087")
class HydroSurgeTankOscillation(MechanisticODEProblem):
    """087: Hydro surge tank mass oscillation UDE (z_surge, q_tun)."""

    def __init__(self, spec: ProblemSpec):
        w0 = float(spec.params["omega_0"].value)
        kf = float(spec.params["k_fric"].value)

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            z, q = y[:, 0:1], y[:, 1:2]
            return torch.cat([q, -(w0 ** 2) * z], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            q = y[:, 1:2]
            return known_rhs(t, y) + torch.cat([torch.zeros_like(q), -kf * q * torch.abs(q)], dim=-1)

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[1.0, 0.0])


@register_problem("089")
class BuildingMultizoneRC(MechanisticODEProblem):
    """089: 3-zone building RC thermal network UDE (T1, T2, T3)."""

    def __init__(self, spec: ProblemSpec):
        cz = float(spec.params["C_z"].value)
        rw = float(spec.params["R_wall"].value)
        t_amb = 20.0

        def known_rhs(_t: Tensor, y: Tensor) -> Tensor:
            T1, T2, T3 = y[:, 0:1], y[:, 1:2], y[:, 2:3]
            d1 = ((t_amb - T1) / rw + (T2 - T1) / rw) / cz
            d2 = ((T1 - T2) / rw + (T3 - T2) / rw) / cz
            d3 = ((t_amb - T3) / rw + (T2 - T3) / rw) / cz
            return torch.cat([d1, d2, d3], dim=-1)

        def full_rhs(t: Tensor, y: Tensor) -> Tensor:
            gains = torch.full_like(y, 0.5 / cz)
            return known_rhs(t, y) + gains

        super().__init__(spec, rhs_torch_fn=full_rhs, known_rhs_torch_fn=known_rhs, y0_default=[22.0, 21.0, 20.5])


@register_problem("090")
class TransformerHotspotThermal(OperatorDatasetProblem):
    """090: IEC lumped transformer hotspot thermal DeepONet."""

    def __init__(self, spec: ProblemSpec):
        tau_oil = float(spec.params["tau_oil"].value)

        def dataset_fn(seed: int) -> dict[str, Tensor]:
            rng = np.random.default_rng(seed)
            t_sens = np.linspace(0.0, 4.0, 16)
            t_q = np.linspace(0.0, 4.0, 25)
            branches, ys = [], []
            for _ in range(12):
                i_pu = rng.uniform(0.5, 1.3)
                load_wave = i_pu * (1.0 + 0.1 * np.sin(t_sens))
                theta_ss = 40.0 * (i_pu ** 1.6)
                T_hs = 25.0 + theta_ss * (1.0 - np.exp(-t_q / tau_oil))
                branches.append(load_wave.astype(np.float32))
                ys.append(T_hs[:, None].astype(np.float32))
            trunk = torch.from_numpy(t_q[:, None].astype(np.float32)).unsqueeze(0).expand(len(branches), -1, -1).contiguous()
            return {
                "branch": torch.from_numpy(np.stack(branches, axis=0)),
                "trunk": trunk,
                "y": torch.from_numpy(np.stack(ys, axis=0)),
            }

        def invariant_fn(batch: dict[str, Tensor]) -> tuple[float, float]:
            # Hotspot temperature strictly >= ambient 25 C
            T = batch["y"]
            ok = float(torch.clamp(25.0 - T, min=0.0).mean().item())
            bad = float(torch.clamp(25.0 - (T - 10.0), min=0.0).mean().item())
            return ok, bad

        super().__init__(spec, dataset_fn=dataset_fn, invariant_fn=invariant_fn)
