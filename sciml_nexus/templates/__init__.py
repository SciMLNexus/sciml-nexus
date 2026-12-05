"""14 reusable SciML equation templates (T1-T14)."""

from sciml_nexus.templates.t01_conservation import ConservationADRProblem
from sciml_nexus.templates.t02_navier_stokes import IncompressibleNS2DProblem
from sciml_nexus.templates.t03_euler import CompressibleEuler1DProblem
from sciml_nexus.templates.t04_heat import HeatDiffusionProblem
from sciml_nexus.templates.t05_poisson_helmholtz import PoissonHelmholtzProblem
from sciml_nexus.templates.t06_wave_maxwell import WaveTelegraphProblem
from sciml_nexus.templates.t07_elasticity_beams import ElasticityBeamProblem
from sciml_nexus.templates.t08_schrodinger import SchrodingerProblem
from sciml_nexus.templates.t09_black_scholes import BlackScholesTemplateProblem
from sciml_nexus.templates.t10_hjb import HJBControlProblem
from sciml_nexus.templates.t11_fokker_planck import FokkerPlanckProblem
from sciml_nexus.templates.t12_ode_ude import MechanisticODEProblem
from sciml_nexus.templates.t13_meshgraph import MeshGraphProblem
from sciml_nexus.templates.t14_operator import OperatorDatasetProblem

__all__ = [
    "ConservationADRProblem",
    "IncompressibleNS2DProblem",
    "CompressibleEuler1DProblem",
    "HeatDiffusionProblem",
    "PoissonHelmholtzProblem",
    "WaveTelegraphProblem",
    "ElasticityBeamProblem",
    "SchrodingerProblem",
    "BlackScholesTemplateProblem",
    "HJBControlProblem",
    "FokkerPlanckProblem",
    "MechanisticODEProblem",
    "MeshGraphProblem",
    "OperatorDatasetProblem",
]
