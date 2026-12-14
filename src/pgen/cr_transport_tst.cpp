//======================================================================================
/* Athena++ astrophysical MHD code
 * Copyright (C) 2014 James M. Stone  <jmstone@princeton.edu>
 *
 * This program is free software: you can redistribute and/or modify it under
 * the terms of the GNU General Public License (GPL) as published by the Free
 * Software Foundation, either version 3 of the License, or (at your option) any
 * later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 * FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
 * details.
 *
 * You should have received a copy of GNU GPL in the file LICENSE included in
 * the code distribution.  If not see <http://www.gnu.org/licenses/>.
 *====================================================================================*/

// C++ headers
#include <algorithm>  // min
#include <cfloat>
#include <cmath>  // sqrt
#include <fstream>
#include <iostream>   // endl
#include <sstream>    // stringstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../cr/cr.hpp"
#include "../cr/integrators/cr_integrators.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../hydro/srcterms/hydro_srcterms.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

//======================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//  \brief cosmic ray diffusion test
//======================================================================================

static Real sigma;
static Real f_i;
static Real decouple;

void Opacity(MeshBlock *pmb, AthenaArray<Real> &u_cr, AthenaArray<Real> &prim,
             AthenaArray<Real> &bcc);

void Streaming(MeshBlock *pmb, AthenaArray<Real> &u_cr, AthenaArray<Real> &prim,
               AthenaArray<Real> &bcc, AthenaArray<Real> &grad_pc, int k, int j,
               int is, int ie);

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  if (CR_ENABLED) {
    pcr->EnrollOpacityFunction(Opacity);
    pcr->EnrollStreamingFunction(Streaming);
  }
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  // read in the mean velocity, diffusion coefficient
  Real vmax = pcr->vmax;
  Real kappa = pin->GetOrAddReal("cr", "kappa", 1);
  sigma = vmax / (3 * kappa);
  Real beta = pin->GetOrAddReal("problem", "beta", 1);
  Real beta_cr = pin->GetOrAddReal("problem", "beta_cr", 1);
  Real d0 = pin->GetOrAddReal("problem", "d0", 1);
  Real p0 = pin->GetOrAddReal("problem", "p0", 1);
  Real dev = pin->GetOrAddReal("problem", "width", 1);
  f_i = pin->GetOrAddReal("problem", "f_i", 1);
  decouple = pin->GetOrAddReal("problem", "A", 1);

  Real gamma = peos->GetGamma();
  // Initialize hydro variable
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        Real x1 = pcoord->x1v(i);
        Real x2 = pcoord->x2v(j);
        Real x3 = pcoord->x3v(k);

        Real dist_sq = SQR(x1) + SQR(x2) + SQR(x3);

        phydro->u(IDN, k, j, i) = d0;
        phydro->u(IM1, k, j, i) = 0;
        phydro->u(IM2, k, j, i) = 0;
        phydro->u(IM3, k, j, i) = 0;
        if (NON_BAROTROPIC_EOS) {
          phydro->u(IEN, k, j, i) = p0 / (gamma - 1.0);
        }

        if (CR_ENABLED) {
          pcr->u_cr(CRE, k, j, i) =
              p0 / beta_cr * std::exp(-1 * (dist_sq) / (2 * dev));
          pcr->u_cr(CRF1, k, j, i) = 0.0;
          pcr->u_cr(CRF2, k, j, i) = 0.0;
          pcr->u_cr(CRF3, k, j, i) = 0.0;
        }
      }
    }
  }
  // Need to set opactiy sigma in the ghost zones
  if (CR_ENABLED) {
    // Default values are 1/3
    int nz1 = block_size.nx1 + 2 * (NGHOST);
    int nz2 = block_size.nx2;
    if (nz2 > 1) nz2 += 2 * (NGHOST);
    int nz3 = block_size.nx3;
    if (nz3 > 1) nz3 += 2 * (NGHOST);
    for (int k = 0; k < nz3; ++k) {
      for (int j = 0; j < nz2; ++j) {
        for (int i = 0; i < nz1; ++i) {
          pcr->sigma_diff(0, k, j, i) = sigma;
          pcr->sigma_diff(1, k, j, i) = FLT_MAX;
          pcr->sigma_diff(2, k, j, i) = FLT_MAX;
        }
      }
    }
  }
  // Add horizontal magnetic field lines, to show streaming and diffusion
  // along magnetic field ines
  if (MAGNETIC_FIELDS_ENABLED) {
    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
        for (int i = is; i <= ie + 1; ++i) {
          pfield->b.x1f(k, j, i) = p0 / beta;
        }
      }
    }
    if (block_size.nx2 > 1) {
      for (int k = ks; k <= ke; ++k) {
        for (int j = js; j <= je + 1; ++j) {
          for (int i = is; i <= ie; ++i) {
            pfield->b.x2f(k, j, i) = 0.0;
          }
        }
      }
    }
    if (block_size.nx3 > 1) {
      for (int k = ks; k <= ke + 1; ++k) {
        for (int j = js; j <= je; ++j) {
          for (int i = is; i <= ie; ++i) {
            pfield->b.x3f(k, j, i) = 0.0;
          }
        }
      }
    }

    // set cell centerd magnetic field
    // Add magnetic energy density to the total energy
    pfield->CalculateCellCenteredField(pfield->b, pfield->bcc, pcoord, is, ie,
                                       js, je, ks, ke);

    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
        for (int i = is; i <= ie; ++i) {
          phydro->u(IEN, k, j, i) += 0.5 * (SQR((pfield->bcc(IB1, k, j, i))) +
                                            SQR((pfield->bcc(IB2, k, j, i))) +
                                            SQR((pfield->bcc(IB3, k, j, i))));
        }
      }
    }
  }
  return;
}

void Opacity(MeshBlock *pmb, AthenaArray<Real> &u_cr, AthenaArray<Real> &prim,
             AthenaArray<Real> &bcc) {
  // set the default opacity to be a large value in the default hydro case
  CosmicRay *pcr = pmb->pcr;
  int kl = pmb->ks, ku = pmb->ke;
  int jl = pmb->js, ju = pmb->je;
  int il = pmb->is - 1, iu = pmb->ie + 1;
  if (pmb->block_size.nx2 > 1) {
    jl -= 1;
    ju += 1;
  }
  if (pmb->block_size.nx3 > 1) {
    kl -= 1;
    ku += 1;
  }

  for (int k = kl; k <= ku; ++k) {
    for (int j = jl; j <= ju; ++j) {
#pragma omp simd
      for (int i = il; i <= iu; ++i) {
        pcr->sigma_diff(0, k, j, i) = sigma;
        pcr->sigma_diff(1, k, j, i) = FLT_MAX;
        pcr->sigma_diff(2, k, j, i) = FLT_MAX;
      }
    }
  }

  Real invlim = 1.0 / pcr->vmax;

  // The information stored in the array
  // b_angle is
  // b_angle[0]=sin_theta_b
  // b_angle[1]=cos_theta_b
  // b_angle[2]=sin_phi_b
  // b_angle[3]=cos_phi_b

  if (MAGNETIC_FIELDS_ENABLED) {
    // First, calculate B_dot_grad_Pc
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
        // x component
        pmb->pcoord->CenterWidth1(k, j, il - 1, iu + 1, pcr->cwidth);
        for (int i = il; i <= iu; ++i) {
          Real distance =
              0.5 * (pcr->cwidth(i - 1) + pcr->cwidth(i + 1)) + pcr->cwidth(i);
          Real dprdx = (u_cr(CRE, k, j, i + 1) - u_cr(CRE, k, j, i - 1)) / 3.0;
          dprdx /= distance;
          pcr->b_grad_pc(k, j, i) = bcc(IB1, k, j, i) * dprdx;
        }
        // y component
        pmb->pcoord->CenterWidth2(k, j - 1, il, iu, pcr->cwidth1);
        pmb->pcoord->CenterWidth2(k, j, il, iu, pcr->cwidth);
        pmb->pcoord->CenterWidth2(k, j + 1, il, iu, pcr->cwidth2);
        for (int i = il; i <= iu; ++i) {
          Real distance =
              0.5 * (pcr->cwidth1(i) + pcr->cwidth2(i)) + pcr->cwidth(i);
          Real dprdy = (u_cr(CRE, k, j + 1, i) - u_cr(CRE, k, j - 1, i)) / 3.0;
          dprdy /= distance;
          pcr->b_grad_pc(k, j, i) += bcc(IB2, k, j, i) * dprdy;
        }
        // z component
        pmb->pcoord->CenterWidth3(k - 1, j, il, iu, pcr->cwidth1);
        pmb->pcoord->CenterWidth3(k, j, il, iu, pcr->cwidth);
        pmb->pcoord->CenterWidth3(k + 1, j, il, iu, pcr->cwidth2);

        for (int i = il; i <= iu; ++i) {
          Real distance =
              0.5 * (pcr->cwidth1(i) + pcr->cwidth2(i)) + pcr->cwidth(i);
          Real dprdz = (u_cr(CRE, k + 1, j, i) - u_cr(CRE, k - 1, j, i)) / 3.0;
          dprdz /= distance;
          pcr->b_grad_pc(k, j, i) += bcc(IB3, k, j, i) * dprdz;

          // now only get the sign
          //  if (pcr->b_grad_pc(k,j,i) > TINY_NUMBER) pcr->b_grad_pc(k,j,i)
          //  = 1.0; else if (-pcr->b_grad_pc(k,j,i) > TINY_NUMBER)
          //  pcr->b_grad_pc(k,j,i)
          //    = -1.0;
          //  else pcr->b_grad_pc(k,j,i) = 0.0;
        }

        // now calculate the streaming velocity
        // streaming velocity is calculated with respect to the current
        // coordinate
        //  system
        // diffusion coefficient is calculated with respect to B direction
        for (int i = il; i <= iu; ++i) {
          Real pb = bcc(IB1, k, j, i) * bcc(IB1, k, j, i) +
                    bcc(IB2, k, j, i) * bcc(IB2, k, j, i) +
                    bcc(IB3, k, j, i) * bcc(IB3, k, j, i);
          Real inv_sqrt_rho = 1.0 / std::sqrt(prim(IDN, k, j, i) * f_i);
          Real va1 = bcc(IB1, k, j, i) * inv_sqrt_rho;
          Real va2 = bcc(IB2, k, j, i) * inv_sqrt_rho;
          Real va3 = bcc(IB3, k, j, i) * inv_sqrt_rho;

          Real va = std::sqrt(SQR(va1) + SQR(va2) + SQR(va3));

          Real dpc_sign = 0.0;
          if (pcr->b_grad_pc(k, j, i) > TINY_NUMBER)
            dpc_sign = 1.0;
          else if (-pcr->b_grad_pc(k, j, i) > TINY_NUMBER)
            dpc_sign = -1.0;

          pcr->v_adv(0, k, j, i) = -va1 * dpc_sign;
          pcr->v_adv(1, k, j, i) = -va2 * dpc_sign;
          pcr->v_adv(2, k, j, i) = -va3 * dpc_sign;

          // now the diffusion coefficient

          if (va < TINY_NUMBER) {
            pcr->sigma_adv(0, k, j, i) = pcr->max_opacity;
          } else {
            pcr->sigma_adv(0, k, j, i) =
                std::abs(pcr->b_grad_pc(k, j, i)) /
                (std::sqrt(pb) * va * decouple * (1.0 + 1.0 / 3.0) * invlim *
                 u_cr(CRE, k, j, i));
          }

          pcr->sigma_adv(1, k, j, i) = pcr->max_opacity;
          pcr->sigma_adv(2, k, j, i) = pcr->max_opacity;

          // Now calculate the angles of B
          Real bxby = std::sqrt(bcc(IB1, k, j, i) * bcc(IB1, k, j, i) +
                                bcc(IB2, k, j, i) * bcc(IB2, k, j, i));
          Real btot = std::sqrt(pb);
          if (btot > TINY_NUMBER) {
            pcr->b_angle(0, k, j, i) = bxby / btot;
            pcr->b_angle(1, k, j, i) = bcc(IB3, k, j, i) / btot;
          } else {
            pcr->b_angle(0, k, j, i) = 1.0;
            pcr->b_angle(1, k, j, i) = 0.0;
          }
          if (bxby > TINY_NUMBER) {
            pcr->b_angle(2, k, j, i) = bcc(IB2, k, j, i) / bxby;
            pcr->b_angle(3, k, j, i) = bcc(IB1, k, j, i) / bxby;
          } else {
            pcr->b_angle(2, k, j, i) = 0.0;
            pcr->b_angle(3, k, j, i) = 1.0;
          }
        }
      }
    }
  } else {
    for (int k = kl; k <= ku; ++k) {
      for (int j = jl; j <= ju; ++j) {
        // x component
        pmb->pcoord->CenterWidth1(k, j, il - 1, iu + 1, pcr->cwidth);
        for (int i = il; i <= iu; ++i) {
          Real distance =
              0.5 * (pcr->cwidth(i - 1) + pcr->cwidth(i + 1)) + pcr->cwidth(i);
          Real grad_pr =
              (u_cr(CRE, k, j, i + 1) - u_cr(CRE, k, j, i - 1)) / 3.0;
          grad_pr /= distance;
          Real va = 0.0;
          if (va < TINY_NUMBER) {
            pcr->sigma_adv(0, k, j, i) = pcr->max_opacity;
            pcr->v_adv(0, k, j, i) = 0.0;
          } else {
            Real sigma2 = std::abs(grad_pr) / (va * (1.0 + 1.0 / 3.0) * invlim *
                                               u_cr(CRE, k, j, i));
            if (std::abs(grad_pr) < TINY_NUMBER) {
              pcr->sigma_adv(0, k, j, i) = 0.0;
              pcr->v_adv(0, k, j, i) = 0.0;
            } else {
              pcr->sigma_adv(0, k, j, i) = sigma2;
              pcr->v_adv(0, k, j, i) = -va * grad_pr / std::abs(grad_pr);
            }
          }
          pcr->sigma_adv(1, k, j, i) = pcr->max_opacity;
          pcr->sigma_adv(2, k, j, i) = pcr->max_opacity;

          pcr->v_adv(1, k, j, i) = 0.0;
          pcr->v_adv(2, k, j, i) = 0.0;
        }
      }
    }
  }
}

void Streaming(MeshBlock *pmb, AthenaArray<Real> &u_cr, AthenaArray<Real> &prim,
               AthenaArray<Real> &bcc, AthenaArray<Real> &grad_pc, int k, int j,
               int is, int ie) {
  CosmicRay *pcr = pmb->pcr;
  Real invlim = 1.0 / pcr->vmax;

  for (int i = is; i <= ie; ++i) {
    Real inv_sqrt_rho = 1.0 / std::sqrt(prim(IDN, k, j, i) * f_i);
    Real bsq = bcc(IB1, k, j, i) * bcc(IB1, k, j, i) +
               bcc(IB2, k, j, i) * bcc(IB2, k, j, i) +
               bcc(IB3, k, j, i) * bcc(IB3, k, j, i);

    Real b_grad_pc = bcc(IB1, k, j, i) * grad_pc(0, k, j, i) +
                     bcc(IB2, k, j, i) * grad_pc(1, k, j, i) +
                     bcc(IB3, k, j, i) * grad_pc(2, k, j, i);

    Real va1 = bcc(IB1, k, j, i) * inv_sqrt_rho;
    Real va2 = bcc(IB2, k, j, i) * inv_sqrt_rho;
    Real va3 = bcc(IB3, k, j, i) * inv_sqrt_rho;

    Real va = std::sqrt(bsq) * inv_sqrt_rho;
    Real dpc_sign = 0.0;

    if (b_grad_pc > TINY_NUMBER)
      dpc_sign = 1.0;
    else if (-b_grad_pc > TINY_NUMBER)
      dpc_sign = -1.0;

    if (pcr->stream_flag > 0) {
      pcr->v_adv(0, k, j, i) = -va1 * dpc_sign;
      pcr->v_adv(1, k, j, i) = -va2 * dpc_sign;
      pcr->v_adv(2, k, j, i) = -va3 * dpc_sign;
      if (va > TINY_NUMBER) {
        pcr->sigma_adv(0, k, j, i) =
            std::abs(b_grad_pc) / (std::sqrt(bsq) * va * decouple *
                                   (4.0 / 3.0) * invlim * u_cr(CRE, k, j, i));
        pcr->sigma_adv(1, k, j, i) = pcr->max_opacity;
        pcr->sigma_adv(2, k, j, i) = pcr->max_opacity;
      }
    } else {
      pcr->v_adv(0, k, j, i) = 0.0;
      pcr->v_adv(1, k, j, i) = 0.0;
      pcr->v_adv(2, k, j, i) = 0.0;
      pcr->sigma_adv(0, k, j, i) = pcr->max_opacity;
      pcr->sigma_adv(1, k, j, i) = pcr->max_opacity;
      pcr->sigma_adv(2, k, j, i) = pcr->max_opacity;
    }
  }
}
