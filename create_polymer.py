import time
import os
import pathlib

import numpy as np
import matplotlib.pyplot as plt

import hoomd
import hoomd.md
import hoomd.md.integrate

import gsd
import gsd.hoomd

import polykit.generators.initial_conformations 

# setup the output folder with separate trajectory files for 
# the initial configuration, the optimized configuration, and the trajectory

OUT_ROOT_FOLDER = pathlib.Path('./example_traj/')
os.makedirs(OUT_ROOT_FOLDER, exist_ok=True)    

OUT_INIT_PATH = 'polymer3.gsd'
OUT_OPTIMIZED_PATH = OUT_ROOT_FOLDER/'optimized.gsd'
OUT_TRAJ_PATH = OUT_ROOT_FOLDER/'traj.gsd'


# The first key step of the simulation is to define its configuration, namely:
# (a) the number, types and initial positions of the particles,
# (b) the topological information, i.e. bonds, angles, dihedral angles,
# (c) the box size for the periodic boundary conditions.

L_CHAIN = 100
N_CHAINS = 9600
N_PARTICLES = L_CHAIN * N_CHAINS
DENSITY = 0.2

# The gsd.hoomd.Frame() object represents a snapshot or frame of a simulation in the HOOMD-blue package. 
# It contains information about the state of the system at a specific point in time. 
# This includes the positions, types, and other properties of the particles in the simulation, 
# as well as bonds, angles, and dihedrals, and the box size and other simulation parameters.
init_snapshot = gsd.hoomd.Frame()

# Initialize particles
init_snapshot.particles.N = N_PARTICLES
init_snapshot.particles.types = ["A"]
typeids = np.zeros(N_PARTICLES, dtype=np.int32)
init_snapshot.particles.typeid = typeids

# Periodic boundary conditions set by density
BOX_SIZE = (N_PARTICLES / DENSITY) ** (1 / 3.0)
init_snapshot.configuration.box = [BOX_SIZE, BOX_SIZE, BOX_SIZE, 0, 0, 0]

# Create initial conformation. Note that initial particles positions cannot lie outside the box.
init_positions = polykit.generators.initial_conformations.grow_cubic(N=N_PARTICLES, boxSize=int(BOX_SIZE - 1)).astype(float)
# center in the box
init_positions -= init_positions.mean(axis=0, keepdims=True)

# Alternatively, we can use to initialize particle positions with a random walk constrained to the box.
# init_positions = polykit.generators.initial_conformations.create_constrained_random_walk(
#     N_PARTICLES,
#     constraint_f=lambda x: all(np.abs(x[i]) < BOX_SIZE // 2 for i in range(3)),
# )


# Set the initial positions of the particles.
init_snapshot.particles.position = init_positions


# Initialize bonds
def get_polymer_bonds(lo, hi, ring=False):
    bonds = np.vstack([np.arange(lo, hi-1), np.arange(lo+1, hi)]).T
    return bonds


polymer_bonds = np.zeros((0,2)).astype(int)
for i in range(N_CHAINS):
    lo = int(i * L_CHAIN)
    hi = int((i+1) * L_CHAIN)
    polymer_bonds = np.vstack((polymer_bonds, get_polymer_bonds(lo, hi, ring=False)))

init_snapshot.bonds.N = polymer_bonds.shape[0] 
init_snapshot.bonds.types = ['polymer']
init_snapshot.bonds.typeid = np.zeros(polymer_bonds.shape[0])
init_snapshot.bonds.group = polymer_bonds
init_snapshot.bonds.validate()


# Initialize bonds
def get_polymer_angles(lo, hi, ring=False):
    angles = np.vstack([np.arange(lo, hi-2), np.arange(lo+1, hi-1), np.arange(lo+2, hi)]).T
    return angles


polymer_angles = np.zeros((0,3)).astype(int)
for i in range(N_CHAINS):
    lo = int(i * L_CHAIN)
    hi = int((i+1) * L_CHAIN)
    polymer_angles = np.vstack((polymer_angles, get_polymer_angles(lo, hi, ring=False)))

init_snapshot.angles.N = polymer_angles.shape[0] 
init_snapshot.angles.types = ['polymer']
init_snapshot.angles.typeid = np.zeros(polymer_angles.shape[0])
init_snapshot.angles.group = polymer_angles
init_snapshot.angles.validate()

# Once we configure particles, box and topological information, we save the system state into a file.
with gsd.hoomd.open(name=OUT_INIT_PATH, mode='w') as f:
    f.append(init_snapshot)