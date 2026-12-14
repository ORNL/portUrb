
#pragma once

#include "coupler.h"

namespace modules {


  struct SurfaceFlux {

    int  static constexpr idR = 0;
    int  static constexpr idU = 1;
    int  static constexpr idV = 2;
    int  static constexpr idW = 3;
    int  static constexpr idT = 4;
    int  static constexpr num_state = 5;
    int  static constexpr hs = 1;
    real static constexpr neut_thresh = 0.05;

    static void apply_wall_theta_halos(core::Coupler const &coupler, real3d const &imm_theta) {
      using yakl::SimpleBounds;
      auto const nx = coupler.get_nx();
      auto const ny = coupler.get_ny();
      auto const nz = coupler.get_nz();
      if (coupler.get_px() == 0 &&
          core::is_wall_boundary(coupler.get_option<std::string>("bc_x1"))) {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz+2*hs,ny,hs),
                           KOKKOS_LAMBDA(int k,int j,int ii) {
          imm_theta(k,hs+j,hs-1-ii) = imm_theta(k,hs+j,hs);
        });
      }
      if (coupler.get_px() == coupler.get_nproc_x()-1 &&
          core::is_wall_boundary(coupler.get_option<std::string>("bc_x2"))) {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz+2*hs,ny,hs),
                           KOKKOS_LAMBDA(int k,int j,int ii) {
          imm_theta(k,hs+j,hs+nx+ii) = imm_theta(k,hs+j,hs+nx-1);
        });
      }
      if (coupler.get_py() == 0 &&
          core::is_wall_boundary(coupler.get_option<std::string>("bc_y1"))) {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz+2*hs,hs,nx),
                           KOKKOS_LAMBDA(int k,int jj,int i) {
          imm_theta(k,hs-1-jj,hs+i) = imm_theta(k,hs,hs+i);
        });
      }
      if (coupler.get_py() == coupler.get_nproc_y()-1 &&
          core::is_wall_boundary(coupler.get_option<std::string>("bc_y2"))) {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz+2*hs,hs,nx),
                           KOKKOS_LAMBDA(int k,int jj,int i) {
          imm_theta(k,hs+ny+jj,hs+i) = imm_theta(k,hs+ny-1,hs+i);
        });
      }
    }



    void init( core::Coupler & coupler ) {
      using yakl::SimpleBounds;
      auto nx           = coupler.get_nx();  // Get local number of grid points in x-direction
      auto ny           = coupler.get_ny();  // Get local number of grid points in y-direction
      auto nz           = coupler.get_nz();  // Get number of grid points in z-direction
      auto num_tracers  = coupler.get_num_tracers();
      auto tracer_names = coupler.get_tracer_names();
      auto &dm          = coupler.get_data_manager_readwrite(); // Get reference to the data manager (read/write)
      int  idTKE = -1;
      for (int tr=0; tr < tracer_names.size(); tr++) { if (tracer_names.at(tr) == "TKE") { idTKE = tr; break; } }
      coupler.set_option<int>("surface_flux_idTKE",idTKE);
      real4d state("state",num_state,nz,ny,nx);
      real4d tracers;
      if (num_tracers > 0) tracers = real4d("tracers",num_tracers,nz,ny,nx);
      convert_coupler_to_dynamics( coupler , state , tracers );
      dm.register_and_allocate<real>("surface_flux_sfc_ustar",{ny,nx});
      coupler.register_output_variable<real>("surface_flux_sfc_ustar",core::Coupler::DIMS_SURFACE);
      dm.register_and_allocate<real>("surface_flux_sfc_thstar",{ny,nx});
      coupler.register_output_variable<real>("surface_flux_sfc_thstar",core::Coupler::DIMS_SURFACE);
      dm.register_and_allocate<real>("surface_flux_sfc_buoy_flux",{ny,nx});
      coupler.register_output_variable<real>("surface_flux_sfc_buoy_flux",core::Coupler::DIMS_SURFACE);
      dm.get<real,2>("surface_flux_sfc_ustar") = 0;
      dm.get<real,2>("surface_flux_sfc_thstar") = 0;
      dm.get<real,2>("surface_flux_sfc_buoy_flux") = 0;
      dm.register_and_allocate<real>("surface_flux_imm_theta",{nz+2*hs,ny+2*hs,nx+2*hs});
      auto imm_theta = dm.get<real,3>("surface_flux_imm_theta");
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        imm_theta(hs+k,hs+j,hs+i) = state(idT,k,j,i);
      });
      core::MultiField<real,3> fields;
      fields.add_field(imm_theta);
      coupler.halo_exchange( fields , hs );
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<2>(ny+2*hs,nx+2*hs) , KOKKOS_LAMBDA (int j, int i) {
        imm_theta(0    ,j,i) = imm_theta(1      ,j,i);
        imm_theta(hs+nz,j,i) = imm_theta(hs+nz-1,j,i);
      });
      apply_wall_theta_halos(coupler,imm_theta);
      coupler.register_write_output_module( [=] (core::Coupler &coupler , core::FileIO &nc) {
        using yakl::SimpleBounds;
        auto nz        = coupler.get_nz();
        auto ny        = coupler.get_ny();
        auto nx        = coupler.get_nx();
        auto i_beg     = coupler.get_i_beg();
        auto j_beg     = coupler.get_j_beg();
        auto &dm       = coupler.get_data_manager_readonly(); // Get reference to the data manager (read/write)
        auto imm_theta = dm.get<real const,3>("surface_flux_imm_theta");
        nc.redef();
        if (! nc.dim_exists("zp2")) nc.create_dim( "zp2" , nz+2 );
        nc.create_var<real >( "zp2"                   , {"zp2"} );
        nc.create_var<float>( "surface_flux_imm_theta" , {"zp2","y","x"} );
        nc.writeVariableAttribute(std::string("m")      ,"zp2"                  ,"units");
        nc.writeVariableAttribute(std::string("zp2 y x"),"surface_flux_imm_theta","coordinates");
        nc.writeVariableAttribute(std::string("K")      ,"surface_flux_imm_theta","units");
        nc.enddef();
        auto const zmid = coupler.get_zmid();
        auto const dz   = coupler.get_dz();
        real1d zp2("zp2_output",nz+2);
        yakl::parallel_for(YAKL_AUTO_LABEL(),nz+2,KOKKOS_LAMBDA (int k) {
          if      (k == 0   ) zp2(k) = zmid(0   )-dz(0   );
          else if (k == nz+1) zp2(k) = zmid(nz-1)+dz(nz-1);
          else                zp2(k) = zmid(k-1);
        });
        float3d imm_theta_loc("imm_theta_loc",nz+2,ny,nx);
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz+2,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
          imm_theta_loc(k,j,i) = imm_theta(k,hs+j,hs+i);
        });
        nc.begin_indep_data();
        if (coupler.is_mainproc()) nc.write(zp2,"zp2");
        nc.end_indep_data();
        std::vector<MPI_Offset> start = {(MPI_Offset)0,(MPI_Offset)j_beg,(MPI_Offset)i_beg};
        nc.write_all( imm_theta_loc , "surface_flux_imm_theta" , start );
      });
      coupler.register_overwrite_with_restart_module( [=] (core::Coupler &coupler , core::FileIO &nc) {
        auto nz        = coupler.get_nz();
        auto ny        = coupler.get_ny();
        auto nx        = coupler.get_nx();
        auto i_beg     = coupler.get_i_beg();
        auto j_beg     = coupler.get_j_beg();
        auto &dm       = coupler.get_data_manager_readwrite(); // Get reference to the data manager (read/write)
        auto imm_theta = dm.get<real,3>("surface_flux_imm_theta");
        float3d imm_theta_file("imm_theta_file",nz+2,ny,nx);
        std::vector<MPI_Offset> start = {(MPI_Offset)0,(MPI_Offset)j_beg,(MPI_Offset)i_beg};
        nc.read_all( imm_theta_file , "surface_flux_imm_theta" , start );
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz+2,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
          imm_theta(k,hs+j,hs+i) = imm_theta_file(k,j,i);
        });
        core::MultiField<real,3> fields;
        fields.add_field(imm_theta);
        coupler.halo_exchange( fields , hs );
        // The 3-D exchange intentionally skips vertical halos, so exchange their horizontal perimeters separately.
        core::MultiField<real,2> vertical_halos;
        vertical_halos.add_field(imm_theta.slice<2>(0    ,0,0));
        vertical_halos.add_field(imm_theta.slice<2>(hs+nz,0,0));
        coupler.halo_exchange( vertical_halos , hs );
        apply_wall_theta_halos(coupler,imm_theta);
      });
    }
    


    // Applies surface fluxes of momenta and temperature from the model surface as well as
    //   immersed boundaries using Monin-Obukhov similarity theory
    // coupler : Coupler object containing the data manager and options
    // dt      : Timestep size in seconds
    void apply( core::Coupler &coupler   ,
                real dt                  ) {
      using yakl::SimpleBounds;
      auto nx          = coupler.get_nx();  // Get local number of grid points in x-direction
      auto ny          = coupler.get_ny();  // Get local number of grid points in y-direction
      auto nz          = coupler.get_nz();  // Get number of grid points in z-direction
      auto dx          = coupler.get_dx();  // Get grid spacing in x-direction
      auto dy          = coupler.get_dy();  // Get grid spacing in y-direction
      auto dz          = coupler.get_dz();  // Get grid spacing in z-direction
      auto num_tracers = coupler.get_num_tracers();
      auto p0          = coupler.get_option<real>("p0");       // Reference pressure in Pa
      auto R_d         = coupler.get_option<real>("R_d");      // Gas constant for dry air in J/(kg·K)
      auto cp_d        = coupler.get_option<real>("cp_d");     // Specific heat at constant pressure for dry air in J/(kg·K)
      auto grav        = coupler.get_option<real>("grav");
      auto idTKE       = coupler.get_option<int >("surface_flux_idTKE");
      auto &dm         = coupler.get_data_manager_readwrite(); // Get reference to the data manager (read/write)
      auto imm_prop_physical  = dm.get<real const,3>("immersed_proportion");
      auto imm_rough_physical = dm.get<real const,3>("immersed_roughness");
      core::MultiField<real const,3> immersed_fields;
      immersed_fields.add_field(imm_prop_physical);
      immersed_fields.add_field(imm_rough_physical);
      auto immersed_fields_halos = coupler.create_and_exchange_halos(immersed_fields,hs);
      auto imm_prop = immersed_fields_halos.get_field(0);
      auto imm_rough = immersed_fields_halos.get_field(1);
      auto px = coupler.get_px();
      auto py = coupler.get_py();
      auto nproc_x = coupler.get_nproc_x();
      auto nproc_y = coupler.get_nproc_y();
      auto bc_x1 = coupler.get_option<std::string>("bc_x1");
      auto bc_x2 = coupler.get_option<std::string>("bc_x2");
      auto bc_y1 = coupler.get_option<std::string>("bc_y1");
      auto bc_y2 = coupler.get_option<std::string>("bc_y2");
      auto bc_z1 = coupler.get_option<std::string>("bc_z1");
      auto bc_z2 = coupler.get_option<std::string>("bc_z2");
      bool const frictioned_x1 = core::is_frictioned_wall(bc_x1);
      bool const frictioned_x2 = core::is_frictioned_wall(bc_x2);
      bool const frictioned_y1 = core::is_frictioned_wall(bc_y1);
      bool const frictioned_y2 = core::is_frictioned_wall(bc_y2);
      bool const frictioned_z1 = core::is_frictioned_wall(bc_z1);
      bool const frictioned_z2 = core::is_frictioned_wall(bc_z2);
      if (px == 0 && bc_x1 != "periodic") {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz,ny,hs),KOKKOS_LAMBDA(int k,int j,int ii) {
          imm_prop(hs+k,hs+j,hs-1-ii) = frictioned_x1 ? 1 : 0;
          imm_rough(hs+k,hs+j,hs-1-ii) = imm_rough_physical(k,j,0);
        });
      }
      if (px == nproc_x-1 && bc_x2 != "periodic") {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz,ny,hs),KOKKOS_LAMBDA(int k,int j,int ii) {
          imm_prop(hs+k,hs+j,hs+nx+ii) = frictioned_x2 ? 1 : 0;
          imm_rough(hs+k,hs+j,hs+nx+ii) = imm_rough_physical(k,j,nx-1);
        });
      }
      if (py == 0 && bc_y1 != "periodic") {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz,hs,nx),KOKKOS_LAMBDA(int k,int jj,int i) {
          imm_prop(hs+k,hs-1-jj,hs+i) = frictioned_y1 ? 1 : 0;
          imm_rough(hs+k,hs-1-jj,hs+i) = imm_rough_physical(k,0,i);
        });
      }
      if (py == nproc_y-1 && bc_y2 != "periodic") {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(nz,hs,nx),KOKKOS_LAMBDA(int k,int jj,int i) {
          imm_prop(hs+k,hs+ny+jj,hs+i) = frictioned_y2 ? 1 : 0;
          imm_rough(hs+k,hs+ny+jj,hs+i) = imm_rough_physical(k,ny-1,i);
        });
      }
      if (bc_z1 == "periodic") {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(hs,ny,nx),KOKKOS_LAMBDA(int kk,int j,int i) {
          imm_prop(kk,hs+j,hs+i) = imm_prop(hs+nz-hs+kk,hs+j,hs+i);
          imm_rough(kk,hs+j,hs+i) = imm_rough(hs+nz-hs+kk,hs+j,hs+i);
        });
      } else {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(hs,ny,nx),KOKKOS_LAMBDA(int kk,int j,int i) {
          imm_prop(kk,hs+j,hs+i) = frictioned_z1 ? 1 : 0;
          imm_rough(kk,hs+j,hs+i) = imm_rough_physical(0,j,i);
        });
      }
      if (bc_z2 == "periodic") {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(hs,ny,nx),KOKKOS_LAMBDA(int kk,int j,int i) {
          imm_prop(hs+nz+kk,hs+j,hs+i) = imm_prop(hs+kk,hs+j,hs+i);
          imm_rough(hs+nz+kk,hs+j,hs+i) = imm_rough(hs+kk,hs+j,hs+i);
        });
      } else {
        yakl::parallel_for(YAKL_AUTO_LABEL(),SimpleBounds<3>(hs,ny,nx),KOKKOS_LAMBDA(int kk,int j,int i) {
          imm_prop(hs+nz+kk,hs+j,hs+i) = frictioned_z2 ? 1 : 0;
          imm_rough(hs+nz+kk,hs+j,hs+i) = imm_rough_physical(nz-1,j,i);
        });
      }
      auto imm_theta   = dm.get<real const,3>("surface_flux_imm_theta"   );
      auto sfc_ustar   = dm.get<real      ,2>("surface_flux_sfc_ustar");
      auto sfc_thstar  = dm.get<real      ,2>("surface_flux_sfc_thstar");
      auto sfc_bflux   = dm.get<real      ,2>("surface_flux_sfc_buoy_flux");
      auto force_theta = coupler.get_option<bool>("surface_flux_force_theta"          ,false );
      auto stab_corr   = coupler.get_option<bool>("surface_flux_stability_corrections",false );
      auto nu          = coupler.get_option<real>("surface_flux_kinematic_viscosity"  ,1.5e-5);
      auto use_z0h     = coupler.get_option<bool>("surface_flux_predict_z0h"          ,true  );
      auto presc_wpthp = coupler.get_option<bool>("surface_flux_prescribe_wpthetap"   ,false );
      auto sfc_wpthp   = coupler.get_option<real>("surface_flux_sfc_wpthetap"         ,0     );
      auto presc_ustar = coupler.get_option<bool>("surface_flux_use_fixed_ustar"      ,false );
      auto ustar_val   = coupler.get_option<real>("surface_flux_fixed_ustar"          ,0.01  );
      auto imm_th      = coupler.get_option<real>("immersed_threshold"                ,0.5   );
      real4d state("state",num_state,nz,ny,nx);
      real4d tracers;
      if (num_tracers > 0) tracers = real4d("tracers",num_tracers,nz,ny,nx);
      convert_coupler_to_dynamics( coupler , state , tracers );

      real vk   = 0.40;   // von karman constant
      real Czil = 0.1;
      real Ctke = 0; // 0.25;

      // Allocate arrays to hold surface flux tendencies
      real3d tend_u  ("tend_u"  ,nz,ny,nx);
      real3d tend_v  ("tend_v"  ,nz,ny,nx);
      real3d tend_w  ("tend_w"  ,nz,ny,nx);
      real3d tend_th ("tend_th" ,nz,ny,nx);
      real3d tend_tke("tend_tke",nz,ny,nx);

      // Compute surface flux tendencies using Monin-Obukhov similarity theory
      // This applies surface friction to neighboring cells if they are the surface or if they are
      //   immersed. 
      // Keep each face in a separate launch to limit kernel size. The device queue preserves launch order, so the
      // west kernel can initialize the tendency arrays before the remaining kernels accumulate into them.
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        // Initialize tendencies to zero prior to accumulation
        tend_u  (k,j,i) = 0;
        tend_v  (k,j,i) = 0;
        tend_w  (k,j,i) = 0;
        tend_th (k,j,i) = 0;
        tend_tke(k,j,i) = 0;
        if (imm_prop(hs+k,hs+j,hs+i) > imm_th) return;

        // West neighbor
        int const indk = hs+k;
        int const indj = hs+j;
        int const indi = hs+i-1;
        if (imm_prop(indk,indj,indi) > imm_th) {
          // Compute roughness length, log of height ratio, drag coefficient, immersed temperature,
          //   and adjacent transverse velocity magnitude
          real const v      = state(idV,k,j,i);
          real const w      = state(idW,k,j,i);
          real const th     = state(idT,k,j,i);
          real const z0     = imm_rough(indk,indj,indi);
          real const mag    = std::max( std::sqrt(v*v+w*w) , 1.e-10 );
          real const ustar  = presc_ustar ? ustar_val : vk*mag/std::log((dx/2+z0)/z0);
          tend_v(k,j,i) += -ustar*ustar*(v-0)/mag/dx;
          tend_w(k,j,i) += -ustar*ustar*(w-0)/mag/dx;
          if (idTKE >= 0) tend_tke(k,j,i) += Ctke*std::abs(ustar)*std::abs(ustar)*mag/dx;
          if (force_theta) {
            real const th0    = imm_theta(indk,indj,indi);
            real const z0h    = use_z0h ? z0*std::exp(-vk*Czil*std::sqrt(ustar*z0/nu)) : z0;
            real const thstar = vk*(th-th0)/std::log((dx/2+z0h)/z0h);
            tend_th(k,j,i) += -ustar*thstar/dx;
          }
        }
      });

      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        if (imm_prop(hs+k,hs+j,hs+i) > imm_th) return;

        // East neighbor
        int const indk = hs+k;
        int const indj = hs+j;
        int const indi = hs+i+1;
        if (imm_prop(indk,indj,indi) > imm_th) {
          // Compute roughness length, log of height ratio, drag coefficient, immersed temperature,
          //   and adjacent transverse velocity magnitude
          real const v      = state(idV,k,j,i);
          real const w      = state(idW,k,j,i);
          real const th     = state(idT,k,j,i);
          real const z0     = imm_rough(indk,indj,indi);
          real const mag    = std::max( std::sqrt(v*v+w*w) , 1.e-10 );
          real const ustar  = presc_ustar ? ustar_val : vk*mag/std::log((dx/2+z0)/z0);
          tend_v(k,j,i) += -ustar*ustar*(v-0)/mag/dx;
          tend_w(k,j,i) += -ustar*ustar*(w-0)/mag/dx;
          if (idTKE >= 0) tend_tke(k,j,i) += Ctke*std::abs(ustar)*std::abs(ustar)*mag/dx;
          if (force_theta) {
            real const th0    = imm_theta(indk,indj,indi);
            real const z0h    = use_z0h ? z0*std::exp(-vk*Czil*std::sqrt(ustar*z0/nu)) : z0;
            real const thstar = vk*(th-th0)/std::log((dx/2+z0h)/z0h);
            tend_th(k,j,i) += -ustar*thstar/dx;
          }
        }
      });

      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        if (imm_prop(hs+k,hs+j,hs+i) > imm_th) return;

        // South neighbor
        int const indk = hs+k;
        int const indj = hs+j-1;
        int const indi = hs+i;
        if (imm_prop(indk,indj,indi) > imm_th) {
          // Compute roughness length, log of height ratio, drag coefficient, immersed temperature,
          //   and adjacent transverse velocity magnitude
          real const u      = state(idU,k,j,i);
          real const w      = state(idW,k,j,i);
          real const th     = state(idT,k,j,i);
          real const z0     = imm_rough(indk,indj,indi);
          real const mag    = std::max( std::sqrt(u*u+w*w) , 1.e-10 );
          real const ustar  = presc_ustar ? ustar_val : vk*mag/std::log((dy/2+z0)/z0);
          tend_u(k,j,i) += -ustar*ustar*(u-0)/mag/dy;
          tend_w(k,j,i) += -ustar*ustar*(w-0)/mag/dy;
          if (idTKE >= 0) tend_tke(k,j,i) += Ctke*std::abs(ustar)*std::abs(ustar)*mag/dy;
          if (force_theta) {
            real const th0    = imm_theta(indk,indj,indi);
            real const z0h    = use_z0h ? z0*std::exp(-vk*Czil*std::sqrt(ustar*z0/nu)) : z0;
            real const thstar = vk*(th-th0)/std::log((dy/2+z0h)/z0h);
            tend_th(k,j,i) += -ustar*thstar/dy;
          }
        }
      });

      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        if (imm_prop(hs+k,hs+j,hs+i) > imm_th) return;

        // North neighbor
        int const indk = hs+k;
        int const indj = hs+j+1;
        int const indi = hs+i;
        if (imm_prop(indk,indj,indi) > imm_th) {
          // Compute roughness length, log of height ratio, drag coefficient, immersed temperature,
          //   and adjacent transverse velocity magnitude
          real const u      = state(idU,k,j,i);
          real const w      = state(idW,k,j,i);
          real const th     = state(idT,k,j,i);
          real const z0     = imm_rough(indk,indj,indi);
          real const mag    = std::max( std::sqrt(u*u+w*w) , 1.e-10 );
          real const ustar  = presc_ustar ? ustar_val : vk*mag/std::log((dy/2+z0)/z0);
          tend_u(k,j,i) += -ustar*ustar*(u-0)/mag/dy;
          tend_w(k,j,i) += -ustar*ustar*(w-0)/mag/dy;
          if (idTKE >= 0) tend_tke(k,j,i) += Ctke*std::abs(ustar)*std::abs(ustar)*mag/dy;
          if (force_theta) {
            real const th0    = imm_theta(indk,indj,indi);
            real const z0h    = use_z0h ? z0*std::exp(-vk*Czil*std::sqrt(ustar*z0/nu)) : z0;
            real const thstar = vk*(th-th0)/std::log((dy/2+z0h)/z0h);
            tend_th(k,j,i) += -ustar*thstar/dy;
          }
        }
      });

      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        if (imm_prop(hs+k,hs+j,hs+i) > imm_th) return;

        // Bottom neighbor
        int const indk = hs+k-1;
        int const indj = hs+j;
        int const indi = hs+i;
        if (imm_prop(indk,indj,indi) > imm_th) {
          // Compute roughness length, log of height ratio, drag coefficient, immersed temperature,
          //   and adjacent transverse velocity magnitude
          real const u   = state(idU,k,j,i);
          real const v   = state(idV,k,j,i);
          real const th  = state(idT,k,j,i);
          real const z0  = imm_rough(indk,indj,indi);
          real const mag = std::max( std::sqrt(u*u+v*v) , 1.e-10 );
          real ustar     = presc_ustar ? ustar_val : vk*mag/std::log((dz(k)/2+z0)/z0);
          real const th0 = imm_theta(indk,indj,indi);
          real const z0h = use_z0h ? z0*std::exp(-vk*Czil*std::sqrt(ustar*z0/nu)) : z0;
          real thstar = vk*(th-th0)/std::log((dz(k)/2+z0h)/z0h);
          if (presc_wpthp) thstar = -sfc_wpthp/std::max(ustar,1e-10);
          if (stab_corr) stability_correction(vk,mag,z0,th,th0,grav,Czil,nu,dz(k),use_z0h,presc_ustar,
                                              presc_wpthp,sfc_wpthp,ustar,thstar);
          real const wpthp = presc_wpthp ? sfc_wpthp : (force_theta ? -ustar*thstar : 0);
          tend_u(k,j,i) += -ustar*ustar*(u-0)/mag/dz(k);
          tend_v(k,j,i) += -ustar*ustar*(v-0)/mag/dz(k);
          if (idTKE >= 0) tend_tke(k,j,i) += Ctke*std::abs(ustar)*std::abs(ustar)*mag/dz(k);
          tend_th(k,j,i) += wpthp/dz(k);
          if (k == 0) {
            sfc_ustar (j,i) = ustar;
            sfc_thstar(j,i) = thstar;
            sfc_bflux (j,i) = grav/th0*wpthp;
          }
        }
      });

      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        if (imm_prop(hs+k,hs+j,hs+i) > imm_th) return;

        // Top neighbor
        int const indk = hs+k+1;
        int const indj = hs+j;
        int const indi = hs+i;
        if (imm_prop(indk,indj,indi) > imm_th) {
          // Compute roughness length, log of height ratio, drag coefficient, immersed temperature,
          //   and adjacent transverse velocity magnitude
          real const u      = state(idU,k,j,i);
          real const v      = state(idV,k,j,i);
          real const th     = state(idT,k,j,i);
          real const z0     = imm_rough(indk,indj,indi);
          real const mag    = std::max( std::sqrt(u*u+v*v) , 1.e-10 );
          real const ustar  = presc_ustar ? ustar_val : vk*mag/std::log((dz(k)/2+z0)/z0);
          real const th0    = imm_theta(indk,indj,indi);
          real const z0h    = use_z0h ? z0*std::exp(-vk*Czil*std::sqrt(ustar*z0/nu)) : z0;
          real const thstar = vk*(th-th0)/std::log((dz(k)/2+z0h)/z0h);
          tend_u(k,j,i) += -ustar*ustar*(u-0)/mag/dz(k);
          tend_v(k,j,i) += -ustar*ustar*(v-0)/mag/dz(k);
          if (idTKE >= 0) tend_tke(k,j,i) += Ctke*std::abs(ustar)*std::abs(ustar)*mag/dz(k);
          if (force_theta) tend_th(k,j,i) += -ustar*thstar/dz(k);
        }
      });

      // Apply the accumulated tendencies to the state variables
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        state(idU,k,j,i) += dt*tend_u (k,j,i);
        state(idV,k,j,i) += dt*tend_v (k,j,i);
        state(idW,k,j,i) += dt*tend_w (k,j,i);
        state(idT,k,j,i) += dt*tend_th(k,j,i);
        if (idTKE >= 0) tracers(idTKE,k,j,i) += dt*state(idR,k,j,i)*tend_tke(k,j,i);
      });

      convert_dynamics_to_coupler( coupler , state , tracers );
    }



    // #if defined(KOKKOS_ENABLE_HIP)
    //   KOKKOS_FUNCTION __noinline__
    //   // __attribute__((optimize("O1")))
    // #else
      KOKKOS_INLINE_FUNCTION
    // #endif
    static void stability_correction( real vk , real mag , real z0 , real th , real th0 ,
                                                             real grav , real Czil , real nu , real dzloc ,
                                                             bool use_z0h , bool presc_ustar , bool presc_wpthp , real sfc_wpthp ,
                                                             real & ustar , real & thstar ) {
      using std::sqrt;
      using std::log;
      using std::atan;
      if (presc_wpthp) thstar = -sfc_wpthp/std::max(ustar,1e-10);
      int  max_iter = 20;
      real beta_m   = 5;
      real beta_h   = 5;
      real gamma_m  = 16;
      real gamma_h  = 16;
      real zmin     = -5;
      real zmax     =  5;
      real tol      = 1e-6;
      for (int iter = 0; iter < max_iter; iter++) {
        real ustar_prev  = ustar ;
        real thstar_prev = thstar;
        real z0h   = use_z0h ? z0*std::exp(-vk*Czil*std::sqrt(ustar*z0/nu)) : z0;
        real wpthp = -ustar*thstar;
        wpthp      = std::copysign( std::max( std::abs(wpthp) , 1.e-6 ) , wpthp );
        real L     = -ustar*ustar*ustar*th/(vk*grav*wpthp);
        real zeta  = std::max(zmin,std::min(zmax,(dzloc/2+z0)/L));
        real psi_m_1, psi_h_1;
        if (std::abs(zeta) < neut_thresh) {
          psi_m_1 = 0;
          psi_h_1 = 0;
        } else if (zeta >= 0) {
          psi_m_1 = -beta_m*zeta;
          psi_h_1 = -beta_h*zeta;
        } else {
          real xm = sqrt(sqrt(1-gamma_m*zeta));
          real xh = sqrt(sqrt(1-gamma_h*zeta));
          psi_m_1 = 2*log((1+xm)/2) + log((1+xm*xm)/2) - 2*atan(xm) + M_PI/2;
          psi_h_1 = 2*log((1+xh*xh)/2);
        }
        zeta = std::max(zmin,std::min(zmax,z0/L));
        real psi_m_2;
        if (std::abs(zeta) < neut_thresh) {
          psi_m_2 = 0;
        } else if (zeta >= 0) {
          psi_m_2 = -beta_m*zeta;
        } else {
          real xm = sqrt(sqrt(1-gamma_m*zeta));
          psi_m_2 = 2*log((1+xm)/2) + log((1+xm*xm)/2) - 2*atan(xm) + M_PI/2;
        }
        zeta = std::max(zmin,std::min(zmax,z0h/L));
        real psi_h_2;
        if (std::abs(zeta) < neut_thresh) {
          psi_h_2 = 0;
        } else if (zeta >= 0) {
          psi_h_2 = -beta_h*zeta;
        } else {
          real xh = sqrt(sqrt(1-gamma_h*zeta));
          psi_h_2 = 2*log((1+xh*xh)/2);
        }
        if (! presc_ustar) ustar = vk*mag/std::max(1.e-3,log((dzloc/2+z0)/z0) - psi_m_1 + psi_m_2);
        thstar = vk*(th-th0)/std::max(1.e-3,log((dzloc/2+z0h)/z0h) - psi_h_1 + psi_h_2);
        if (presc_wpthp) thstar = -sfc_wpthp/std::max(ustar,1e-10);
        if (std::abs(ustar-ustar_prev) <= tol && std::abs(thstar-thstar_prev) <= tol) break;
      }
    }



    void change_surface_theta( core::Coupler & coupler , real dt , real rate ) {
      using yakl::SimpleBounds;
      int  nx           = coupler.get_nx();  // Get the number of grid points in the x-direction
      int  ny           = coupler.get_ny();  // Get the number of grid points in the y-direction
      auto &dm          = coupler.get_data_manager_readwrite(); // Get reference to the data manager (read/write)
      auto imm_theta    = dm.get<real,3>("surface_flux_imm_theta");
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<2>(ny+2*hs,nx+2*hs) , KOKKOS_LAMBDA (int j, int i) {
        imm_theta(0,j,i) += dt*rate;
      });
    }



    // Convert dynamics state and tracers arrays to the coupler state and write to the coupler's data
    // coupler : reference to the coupler object
    // state   : dynamics state array
    // tracers : dynamics tracers array
    void convert_dynamics_to_coupler( core::Coupler &coupler ,
                                      realConst4d    state   ,
                                      realConst4d    tracers ) const {
      using yakl::SimpleBounds;
      auto  nx          = coupler.get_nx();                     // Number of cells in x-direction (not including halos)
      auto  ny          = coupler.get_ny();                     // Number of cells in y-direction (not including halos)
      auto  nz          = coupler.get_nz();                     // Number of cells in z-direction (not including halos)
      auto  R_d         = coupler.get_option<real>("R_d"    );  // Gas constant for dry air
      auto  R_v         = coupler.get_option<real>("R_v"    );  // Gas constant for water vapor
      auto  gamma       = coupler.get_option<real>("gamma_d");  // Ratio of specific heats for dry air
      auto  C0          = coupler.get_option<real>("C0"     );  // p = C0 * (rho*theta)^gamma
      auto  idWV        = coupler.get_option<int >("idWV",-1);  // Tracer index for water vapor, or -1 if absent
      auto  num_tracers = coupler.get_num_tracers();            // Number of tracers
      auto  &dm         = coupler.get_data_manager_readwrite(); // Get data manager as read-write
      auto  dm_rho_d    = dm.get<real,3>("density_dry");        // Get coupler dry density array
      auto  dm_uvel     = dm.get<real,3>("uvel"       );        // Get coupler u-velocity array
      auto  dm_vvel     = dm.get<real,3>("vvel"       );        // Get coupler v-velocity array
      auto  dm_wvel     = dm.get<real,3>("wvel"       );        // Get coupler w-velocity array
      auto  dm_temp     = dm.get<real,3>("temperature");        // Get coupler temperature array
      // Get array that determines whether each tracer adds to the mass of the air mixture
      auto  tracer_adds_mass = dm.get<bool const,1>("tracer_adds_mass");
      // Accrue the tracer fields from the coupler data manager
      core::MultiField<real,3> dm_tracers;
      auto tracer_names = coupler.get_tracer_names();
      for (int tr=0; tr < num_tracers; tr++) { dm_tracers.add_field( dm.get<real,3>(tracer_names.at(tr)) ); }
      // Loop over all grid cells to compute dry density, velocities, temperature, and store in coupler arrays
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        real rho   = state(idR,k,j,i);              // Total density
        real u     = state(idU,k,j,i);              // u-velocity
        real v     = state(idV,k,j,i);              // v-velocity
        real w     = state(idW,k,j,i);              // w-velocity
        real theta = state(idT,k,j,i);              // Potential temperature
        real press = C0 * pow( rho*theta , gamma ); // Full pressure
        real rho_v = idWV >= 0 ? tracers(idWV,k,j,i) : 0;  // Water vapor density
        real rho_d = rho;                           // Dry air density starting value
        // Subtract mass-adding tracers from total density to get dry air density
        for (int tr=0; tr < num_tracers; tr++) { if (tracer_adds_mass(tr)) rho_d -= tracers(tr,k,j,i); }
        // Use equation of state to compute temperature from pressure, dry density, and water vapor density
        real temp = press / ( rho_d * R_d + rho_v * R_v );
        dm_uvel (k,j,i) = u;      // Store u-velocity in coupler array
        dm_vvel (k,j,i) = v;      // Store v-velocity in coupler array
        dm_wvel (k,j,i) = w;      // Store w-velocity in coupler array
        dm_temp (k,j,i) = temp;   // Store temperature in coupler array
        // Store tracer densities in coupler arrays
        for (int tr=0; tr < num_tracers; tr++) { dm_tracers(tr,k,j,i) = tracers(tr,k,j,i); }
      });
    }



    // Convert coupler's data to dynamics format of state and tracers arrays
    // coupler : reference to the coupler object
    // state   : dynamics state array
    // tracers : dynamics tracers array
    void convert_coupler_to_dynamics( core::Coupler const &coupler ,
                                      real4d              &state   ,
                                      real4d              &tracers ) const {
      using yakl::SimpleBounds;
      auto  nx          = coupler.get_nx();                    // Number of cells in x-direction (not including halos)
      auto  ny          = coupler.get_ny();                    // Number of cells in y-direction (not including halos)
      auto  nz          = coupler.get_nz();                    // Number of cells in z-direction (not including halos)
      auto  R_d         = coupler.get_option<real>("R_d"    ); // Gas constant for dry air
      auto  R_v         = coupler.get_option<real>("R_v"    ); // Gas constant for water vapor
      auto  gamma       = coupler.get_option<real>("gamma_d"); // Ratio of specific heats for dry air
      auto  C0          = coupler.get_option<real>("C0"     ); // p = C0 * (rho*theta)^gamma
      auto  idWV        = coupler.get_option<int >("idWV",-1); // Tracer index for water vapor, or -1 if absent
      auto  num_tracers = coupler.get_num_tracers();           // Number of tracers
      auto  &dm         = coupler.get_data_manager_readonly(); // Get data manager as read-only
      auto  dm_rho_d    = dm.get<real const,3>("density_dry"); // Get coupler dry density array
      auto  dm_uvel     = dm.get<real const,3>("uvel"       ); // Get coupler u-velocity array
      auto  dm_vvel     = dm.get<real const,3>("vvel"       ); // Get coupler v-velocity array
      auto  dm_wvel     = dm.get<real const,3>("wvel"       ); // Get coupler w-velocity array
      auto  dm_temp     = dm.get<real const,3>("temperature"); // Get coupler temperature array
      // Get array that determines whether each tracer adds to the mass of the air mixture
      auto  tracer_adds_mass = dm.get<bool const,1>("tracer_adds_mass");
      // Accrue the tracer fields from the coupler data manager
      core::MultiField<real const,3> dm_tracers;
      auto tracer_names = coupler.get_tracer_names(); // Get the tracer names
      for (int tr=0; tr < num_tracers; tr++) { dm_tracers.add_field( dm.get<real const,3>(tracer_names.at(tr)) ); }
      // Loop over all grid cells to compute dynamics state and tracers arrays from coupler data
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        real rho_d = dm_rho_d(k,j,i);                         // Dry air density
        real u     = dm_uvel (k,j,i);                         // u-velocity
        real v     = dm_vvel (k,j,i);                         // v-velocity
        real w     = dm_wvel (k,j,i);                         // w-velocity
        real temp  = dm_temp (k,j,i);                         // Temperature
        real rho_v = idWV >= 0 ? dm_tracers(idWV,k,j,i) : 0; // Water vapor density
        real press = rho_d * R_d * temp + rho_v * R_v * temp; // Full pressure
        real rho = rho_d;                                     // Total density starting value
        // Add mass-adding tracers to dry density to get total density
        for (int tr=0; tr < num_tracers; tr++) { if (tracer_adds_mass(tr)) rho += dm_tracers(tr,k,j,i); }
        // Compute potential temperature from pressure and total density
        real theta = pow( press/C0 , 1._fp / gamma ) / rho;
        state(idR,k,j,i) = rho;   // Store total density in dynamics state array
        state(idU,k,j,i) = u;     // Store momentum in dynamics state array
        state(idV,k,j,i) = v;     // Store momentum in dynamics state array
        state(idW,k,j,i) = w;     // Store momentum in dynamics state array
        state(idT,k,j,i) = theta; // Store total potential temperature in dynamics state array
        // Store tracer densities in dynamics tracers array
        for (int tr=0; tr < num_tracers; tr++) { tracers(tr,k,j,i) = dm_tracers(tr,k,j,i); }
      });
    }

  };

}
