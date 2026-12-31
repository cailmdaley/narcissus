#!/bin/bash
#SBATCH --job-name=narcissus_fnl_treepm
#SBATCH --account=def-mjhudson
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=64
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#
# Production TreePM plan for spin-2 f_NL halo shape (R_P, b_K, Psi) and
# mixed count (R_c) responses on Nibi (do NOT submit before Nibi reopens ~5 Jan).
#
# Why a real run needs TreePM instead of Narcissus's pure-PM small box:
# - Pure-PM comoving grids suffer an anisotropic physical softening artifact under
#   a tidal stretch eps, inflating |b_K| by 2-8x and breaking coarse/fine convergence
#   (see Pando: theory/how-galaxies-respond-to-spin-2-fnl).
# - Production budget (from theory/how-galaxies-respond-to-spin-2-fnl):
#     * Gravity-only TreePM (Gadget-4 / SWIFT + Rockstar/SO200m):
#       L = 500 Mpc/h, N = 1024^3, 8 matched seeds x 5 runs (0, +alpha, -alpha,
#       +eps, -eps) + 4-corner (+-alpha, +-eps) for R_c^mix: ~30-98k core-hr.
#     * Disc response R_P^disc: requires hydrodynamical runs (SWIFT/AREPO,
#       2.2-6.8M core-hr), gated on first reproducing tangential large-disc alignment.
#
# Usage on Nibi (after 5 Jan):
#   mkdir -p /project/6000225/cmurray/fnl_treepm/logs
#   sbatch nibi_treepm_fnl_plan.sh

set -euo pipefail
echo "Template Nibi TreePM job for spin-2 f_NL R_P and R_c (N=1024^3, L=500 Mpc/h)."
echo "1. Generate matched-seed IC pairs with narcissus.fields.nbody.anisotropic_linear_field"
echo "   (alpha = 0, +0.20, -0.20; isotropic FLRW background; zero solver changes for R_P)."
echo "2. Evolve with Gadget-4 / SWIFT TreePM (isotropic softening eps_grav = 15 kpc/h) to z = 0.0, 0.5, 0.8."
echo "3. Run spherical-overdensity R_200m halo finder + 4-corner (+-alpha, +-eps_tide) for R_c^mix."
