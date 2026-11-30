# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproducible evolving-temperature scalar/batch material-history comparison."""

import numpy as np
from agentfem import constitutive
from agentfem.constitutive.creep import ImplicitCreepState


def main():
    rng = np.random.default_rng(51823)
    maxima = {"stress":0., "creep":0., "tangent":0.}
    count = 0
    for exponent in (1., 3., .7):
        for activation in (0.,.3):
            for alpha in (0.,1.e-5):
                elastic = constitutive.thermoelastic(young=2.e11, poisson=.3, density=4000.,
                    thermal_expansion=alpha, conductivity=10., specific_heat=1000.,
                    reference_temperature=400.)
                material = constitutive.isotropic_arrhenius_power_law(elastic=elastic,
                    coefficient=1.e-3, reference_stress=1.e8, stress_exponent=exponent,
                    time_exponent=.2, reference_temperature=400., activation_energy=60000.,
                    activation_time=activation)
                scalar = [ImplicitCreepState() for _ in range(17)]
                ce = np.zeros((17,3,3))
                ceeq = np.zeros(17)
                for index in range(12):
                    strain = rng.normal(size=(17,3,3))*1.e-3
                    strain = .5*(strain+strain.swapaxes(1,2))
                    temperatures = rng.uniform(330.,470.,17)
                    start, end = index*.1, (index+1)*.1
                    reference = [material.update(value, time_start=start, time_end=end,
                        state=state, temperature=float(temp))
                        for value,state,temp in zip(strain,scalar,temperatures,strict=True)]
                    batch = material.update_many(strain, time_start=start, time_end=end,
                        creep_strain=ce, equivalent_creep_strain=ceeq,
                        temperature_values=temperatures)
                    tangent_reference = np.array([r.algorithmic_tangent for r in reference])
                    if exponent == 1.:
                        identity = np.eye(3)
                        volumetric = np.einsum("ij,kl->ijkl",identity,identity)
                        symmetric = .5*(np.einsum("ik,jl->ijkl",identity,identity)+
                                         np.einsum("il,jk->ijkl",identity,identity))
                        slope = np.array([material.temperature_dependence.at_temperature(t).coefficient
                                          for t in temperatures])/1.e8*end**.2
                        active_dt = max(0.,end-max(start,activation))
                        reduction = 1./(1.+3.*material.shear_modulus*active_dt*slope)
                        tangent_reference = (material.bulk_modulus*volumetric+
                            2.*material.shear_modulus*reduction[:,None,None,None,None]*
                            (symmetric-volumetric/3.))
                    for name, actual, expected, rtol, atol in (
                        ("stress",batch.stress,np.array([r.stress for r in reference]),1.e-9,2.e-8),
                        ("creep",batch.creep_strain,np.array([r.state.creep_strain for r in reference]),1.e-9,1.e-12),
                        ("tangent",batch.algorithmic_tangent,tangent_reference,1.e-8,1.e-6)):
                        np.testing.assert_allclose(actual,expected,rtol=rtol,atol=atol,
                            err_msg=f"{name}: n={exponent} activation={activation} alpha={alpha} increment={index}")
                        maxima[name] = max(maxima[name],float(np.max(abs(actual-expected))))
                    scalar = [r.state for r in reference]
                    ce,ceeq = batch.creep_strain,batch.equivalent_creep_strain
                    np.testing.assert_allclose(ceeq,[r.equivalent_creep_strain for r in scalar],
                                               rtol=1.e-9,atol=1.e-12)
                    count += len(strain)
    return {"accepted_point_updates":count,"maximum_absolute_differences":maxima}


if __name__ == "__main__":
    print(main())
