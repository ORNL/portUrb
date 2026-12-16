#pragma once

#include "coupler.h"

namespace modules {

  template <class Array>
  inline void populate_immersed_boundary_halos(core::Coupler const &coupler, Array const &halos,
                                                int hs, bool frictioned_walls_only = false) {
    using ImmersedMask = core::Coupler::ImmersedMask;
    using yakl::SimpleBounds;
    auto const nx = coupler.get_nx();
    auto const ny = coupler.get_ny();
    auto const nz = coupler.get_nz();
    auto const px = coupler.get_px();
    auto const py = coupler.get_py();
    auto const nproc_x = coupler.get_nproc_x();
    auto const nproc_y = coupler.get_nproc_y();
    auto const bc_x1 = coupler.get_option<std::string>("bc_x1");
    auto const bc_x2 = coupler.get_option<std::string>("bc_x2");
    auto const bc_y1 = coupler.get_option<std::string>("bc_y1");
    auto const bc_y2 = coupler.get_option<std::string>("bc_y2");
    auto const bc_z1 = coupler.get_option<std::string>("bc_z1");
    auto const bc_z2 = coupler.get_option<std::string>("bc_z2");
    bool const periodic_z1 = bc_z1 == "periodic";
    bool const periodic_z2 = bc_z2 == "periodic";
    auto is_wall = [=](std::string const &bc) {
      return frictioned_walls_only ? core::Coupler::is_frictioned_wall(bc) : core::Coupler::is_wall_boundary(bc);
    };
    bool const wall_x1 = is_wall(bc_x1);
    bool const wall_x2 = is_wall(bc_x2);
    bool const wall_y1 = is_wall(bc_y1);
    bool const wall_y2 = is_wall(bc_y2);
    bool const wall_z1 = is_wall(bc_z1);
    bool const wall_z2 = is_wall(bc_z2);
    auto const immersed_val = ImmersedMask::MASK;
    auto const reset_val = ImmersedMask::reset_val;

    yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(2*hs,ny+2*hs,nx+2*hs),
                       KOKKOS_LAMBDA(int kk,int j,int i) {
      int const k = kk < hs ? kk : nz + kk;
      halos(k,j,i) = reset_val;
    });

    if (px == 0 && bc_x1 != "periodic") {
      yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz,ny+2*hs,hs),
                         KOKKOS_LAMBDA(int k,int j,int ii) {
        halos(hs+k,j,hs-1-ii) = wall_x1 ? immersed_val : reset_val;
      });
    }
    if (px == nproc_x-1 && bc_x2 != "periodic") {
      yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz,ny+2*hs,hs),
                         KOKKOS_LAMBDA(int k,int j,int ii) {
        halos(hs+k,j,hs+nx+ii) = wall_x2 ? immersed_val : reset_val;
      });
    }
    if (py == 0 && bc_y1 != "periodic") {
      yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz,hs,nx+2*hs),
                         KOKKOS_LAMBDA(int k,int jj,int i) {
        bool const x_wall = (i < hs && px == 0 && wall_x1) ||
                            (i >= hs+nx && px == nproc_x-1 && wall_x2);
        halos(hs+k,hs-1-jj,i) = wall_y1 || x_wall ? immersed_val : reset_val;
      });
    }
    if (py == nproc_y-1 && bc_y2 != "periodic") {
      yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz,hs,nx+2*hs),
                         KOKKOS_LAMBDA(int k,int jj,int i) {
        bool const x_wall = (i < hs && px == 0 && wall_x1) ||
                            (i >= hs+nx && px == nproc_x-1 && wall_x2);
        halos(hs+k,hs+ny+jj,i) = wall_y2 || x_wall ? immersed_val : reset_val;
      });
    }

    yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(hs,ny+2*hs,nx+2*hs),
                       KOKKOS_LAMBDA(int kk,int j,int i) {
      bool const y_wall = (j < hs && py == 0 && wall_y1) ||
                          (j >= hs+ny && py == nproc_y-1 && wall_y2);
      bool const x_wall = (i < hs && px == 0 && wall_x1) ||
                          (i >= hs+nx && px == nproc_x-1 && wall_x2);
      if (periodic_z1) {
        halos(kk,j,i) = halos(hs+nz-hs+kk,j,i);
      } else {
        halos(kk,j,i) = wall_z1 || y_wall || x_wall ? immersed_val : reset_val;
      }
      if (periodic_z2) {
        halos(hs+nz+kk,j,i) = halos(hs+kk,j,i);
      } else {
        halos(hs+nz+kk,j,i) = wall_z2 || y_wall || x_wall ? immersed_val : reset_val;
      }
    });
  }

  inline void register_immersed_fraction_output(core::Coupler &coupler) {
    using ImmersedMask = core::Coupler::ImmersedMask;
    using ImmersedMaskType = core::Coupler::ImmersedMaskType;
    coupler.register_write_output_module([](core::Coupler &coupler, core::FileIO &nc) {
      auto const &dm = coupler.get_data_manager_readonly();
      auto const mask = dm.get<ImmersedMaskType const,3>("immersed_mask");
      int const nz = coupler.get_nz();
      int const ny = coupler.get_ny();
      int const nx = coupler.get_nx();
      float3d fraction("immersed_fraction",nz,ny,nx);

      yakl::parallel_for(YAKL_AUTO_LABEL(),yakl::SimpleBounds<3>(nz,ny,nx),
                         KOKKOS_LAMBDA(int k,int j,int i) {
        ImmersedMask const bits(mask(k,j,i));
        fraction(k,j,i) = bits.fraction<float>();
      });

      nc.redef();
      if (!nc.var_exists("immersed_fraction")) {
        nc.create_var<float>("immersed_fraction",{"z","y","x"});
        nc.writeVariableAttribute(std::string("1"),"immersed_fraction","units");
      }
      nc.enddef();
      std::vector<MPI_Offset> start = {0,static_cast<MPI_Offset>(coupler.get_j_beg()),
                                         static_cast<MPI_Offset>(coupler.get_i_beg())};
      nc.write_all(fraction,"immersed_fraction",start);
    });
  }

}
