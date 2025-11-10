#!/usr/bin/env python3
"""
HOOMD-blue simulation script for Kremer-Grest polymer model.
Converted from LAMMPS data format.
"""

import hoomd
import time
import numpy as np

# Set up device (CPU or GPU)
current_device = hoomd.device.CPU()

# File paths
OUT_INIT_PATH = "/gpfs/work/che/zhenghaowu/PreSQ_film/example_hoomdblue/example_traj/init.gsd"
OUT_TRAJ_PATH = "polymer1_trajectory.gsd"

# The second key step of setting up a simulation is to define the forces that act on the particles (i.e. a Hamiltonian).

sim = hoomd.Simulation(device=current_device, seed=1)

sim.create_state_from_gsd(filename=OUT_INIT_PATH)

# Set up thermodynamic properties computation
thermodynamic_properties = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
sim.operations.computes.append(thermodynamic_properties)

# first, add bonded forces. 
# For Kremer-Grest model, we use FENE bonds
bonded_forces = hoomd.md.bond.FENEWCA()
bonded_forces.params['polymer'] = dict(
    k=30.0, r0=1.5, epsilon=1.0, sigma=1.0, delta=0.0
)

# Add angle forces for polymer stiffness
angle_forces = hoomd.md.angle.Harmonic()
angle_forces.params['polymer'] = dict(k=1.5, t0=np.pi)  # Flexible polymer

# add nonbonded forces.
# nonbonded forces are defined by a neighbor list, which is a data structure that computes and stores 
# the list of particles that are within a certain distance of each other.
nlist = hoomd.md.nlist.Cell(buffer=0.4, exclusions=("bond",))

# For Kremer-Grest model, use standard LJ potential with cutoff at 2^(1/6) sigma
nonbonded_forces = hoomd.md.pair.LJ(nlist=nlist, default_r_cut=2.5)
nonbonded_forces.params[("A", "A")] = {"epsilon": 1.0, "sigma": 1.0}

# setup LANGEVIN dynamics

# langevin integrator parameters
NUM_BLOCKS = 100
BLOCK_SIZE = 10000
LANGEVIN_TIMESTEP = 0.0001
N_FIRE_BLOCKS = NUM_BLOCKS  # Fix the variable name mismatch

# Initialize integrators and Langevin thermostat
langevin = hoomd.md.methods.Langevin(filter=hoomd.filter.All(), kT=1.0)

run_integrator = hoomd.md.Integrator(
    dt=LANGEVIN_TIMESTEP, 
    methods=[langevin], 
    forces=[bonded_forces, angle_forces, nonbonded_forces])
sim.operations.integrator = run_integrator

gsd_writer = hoomd.write.GSD(
    filename=OUT_TRAJ_PATH,
    trigger=hoomd.trigger.Periodic(BLOCK_SIZE),
    dynamic=['property','momentum'],
    mode='wb')

sim.operations.writers.append(gsd_writer)

# run langevin dynamics

print("Starting Kremer-Grest polymer simulation...")
print(f"Total blocks: {NUM_BLOCKS}")
print(f"Steps per block: {BLOCK_SIZE}")
print(f"Timestep: {LANGEVIN_TIMESTEP}")
print("-" * 50)

for i in range(0, NUM_BLOCKS):
    start = time.time()
    sim.run(BLOCK_SIZE)
    end = time.time()
    
    # Get thermodynamic properties
    kinetic_temp = thermodynamic_properties.kinetic_temperature
    potential_energy = thermodynamic_properties.potential_energy
    
    print(f'Block #{i+1:3d} / {N_FIRE_BLOCKS}, '
          f'Time: {end-start:6.2f}s, '
          f'kT = {kinetic_temp:.3f}, '
          f'E_P/N = {potential_energy :.3f}')

print("-" * 50)
print("Simulation completed successfully!")
print(f"Trajectory saved to: {OUT_TRAJ_PATH}")
