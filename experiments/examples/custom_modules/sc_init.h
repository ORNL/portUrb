
#pragma once

#include "main_header.h"
#include "profiles.h"
#include "coupler.h"
#include "helpers/immersed_fields.h"
#include "TransformMatrices.h"
#include "hydrostasis.h"
#include "TriMesh.h"

namespace custom_modules {

  inline void sc_init( core::Coupler & coupler ) {
    using ImmersedMask = core::Coupler::ImmersedMask;
    using ImmersedMaskType = core::Coupler::ImmersedMaskType;
    using yakl::SimpleBounds;
    int constexpr NS = core::Coupler::immersed_subcells;
    // Grid and variable parameters
    auto nx        = coupler.get_nx();
    auto ny        = coupler.get_ny();
    auto nz        = coupler.get_nz();
    auto dx        = coupler.get_dx();
    auto dy        = coupler.get_dy();
    auto dz        = coupler.get_dz();
    auto zint      = coupler.get_zint();
    auto zmid      = coupler.get_zmid();
    auto xlen      = coupler.get_xlen();
    auto ylen      = coupler.get_ylen();
    auto zlen      = coupler.get_zlen();
    auto i_beg     = coupler.get_i_beg();
    auto j_beg     = coupler.get_j_beg();
    auto nx_glob   = coupler.get_nx_glob();
    auto ny_glob   = coupler.get_ny_glob();
    auto roughness = coupler.get_option<real>("roughness",0.1);
    auto idWV = coupler.get_tracer_index("water_vapor");
    coupler.set_option<int>("idWV",idWV);
    bool water_vapor_exists = idWV >= 0;
    // Physics parameters
    real R_d     = coupler.get_option<real>( "R_d"     , 287.                              );
    real cp_d    = coupler.get_option<real>( "cp_d"    , 1003.                             );
    real R_v     = coupler.get_option<real>( "R_v"     , 461.                              );
    real cp_v    = coupler.get_option<real>( "cp_v"    , 1859                              );
    real p0      = coupler.get_option<real>( "p0"      , 1.e5                              );
    real grav    = coupler.get_option<real>( "grav"    , 9.81                              );
    real cv_d    = coupler.get_option<real>( "cv_d"    , cp_d-R_d                          );
    real gamma_d = coupler.get_option<real>( "gamma_d" , cp_d/cv_d                         );
    real kappa_d = coupler.get_option<real>( "kappa_d" , R_d/cp_d                          );
    real cv_v    = coupler.get_option<real>( "cv_v"    , cp_v-R_v                          );
    real C0      = coupler.get_option<real>( "C0"      , pow(R_d*pow(p0,-kappa_d),gamma_d) );
    real immersed_threshold = coupler.get_option<real>( "immersed_threshold" , 0.5 );
    if (! coupler.option_exists("R_d"    )) coupler.set_option<real>("R_d"    ,R_d    );
    if (! coupler.option_exists("cp_d"   )) coupler.set_option<real>("cp_d"   ,cp_d   );
    if (! coupler.option_exists("R_v"    )) coupler.set_option<real>("R_v"    ,R_v    );
    if (! coupler.option_exists("cp_v"   )) coupler.set_option<real>("cp_v"   ,cp_v   );
    if (! coupler.option_exists("p0"     )) coupler.set_option<real>("p0"     ,p0     );
    if (! coupler.option_exists("grav"   )) coupler.set_option<real>("grav"   ,grav   );
    if (! coupler.option_exists("cv_d"   )) coupler.set_option<real>("cv_d"   ,cv_d   );
    if (! coupler.option_exists("gamma_d")) coupler.set_option<real>("gamma_d",gamma_d);
    if (! coupler.option_exists("kappa_d")) coupler.set_option<real>("kappa_d",kappa_d);
    if (! coupler.option_exists("cv_v"   )) coupler.set_option<real>("cv_v"   ,cv_v   );
    if (! coupler.option_exists("C0"     )) coupler.set_option<real>("C0"     ,C0     );
    coupler.register_output_variable<real>("R_d"    ,core::Coupler::DIMS_SCALAR,{{"units",std::string("J kg^-1 K^-1")}});
    coupler.register_output_variable<real>("cp_d"   ,core::Coupler::DIMS_SCALAR,{{"units",std::string("J kg^-1 K^-1")}});
    coupler.register_output_variable<real>("R_v"    ,core::Coupler::DIMS_SCALAR,{{"units",std::string("J kg^-1 K^-1")}});
    coupler.register_output_variable<real>("cp_v"   ,core::Coupler::DIMS_SCALAR,{{"units",std::string("J kg^-1 K^-1")}});
    coupler.register_output_variable<real>("p0"     ,core::Coupler::DIMS_SCALAR,{{"units",std::string("Pa")}});
    coupler.register_output_variable<real>("grav"   ,core::Coupler::DIMS_SCALAR,{{"units",std::string("m s^-2")}});
    coupler.register_output_variable<real>("cv_d"   ,core::Coupler::DIMS_SCALAR,{{"units",std::string("J kg^-1 K^-1")}});
    coupler.register_output_variable<real>("gamma_d",core::Coupler::DIMS_SCALAR,{{"units",std::string("1")}});
    coupler.register_output_variable<real>("kappa_d",core::Coupler::DIMS_SCALAR,{{"units",std::string("1")}});
    coupler.register_output_variable<real>("cv_v"   ,core::Coupler::DIMS_SCALAR,{{"units",std::string("J kg^-1 K^-1")}});
    coupler.register_output_variable<real>("C0"     ,core::Coupler::DIMS_SCALAR,
                                           {{"units",std::string("Pa (kg m^-3 K)^-gamma_d")}});
    // Variables
    auto &dm = coupler.get_data_manager_readwrite();
    auto dims3d = {nz,ny,nx};
    if (! dm.entry_exists("density_dry"        )) dm.register_and_allocate<real>("density_dry"        ,dims3d);
    if (! dm.entry_exists("uvel"               )) dm.register_and_allocate<real>("uvel"               ,dims3d);
    if (! dm.entry_exists("vvel"               )) dm.register_and_allocate<real>("vvel"               ,dims3d);
    if (! dm.entry_exists("wvel"               )) dm.register_and_allocate<real>("wvel"               ,dims3d);
    if (! dm.entry_exists("temperature"        )) dm.register_and_allocate<real>("temperature"        ,dims3d);
    if (water_vapor_exists && ! dm.entry_exists("water_vapor")) {
      dm.register_and_allocate<real>("water_vapor",dims3d);
    }
    auto dm_rho_d          = dm.get<real,3>("density_dry"        );
    auto dm_uvel           = dm.get<real,3>("uvel"               );
    auto dm_vvel           = dm.get<real,3>("vvel"               );
    auto dm_wvel           = dm.get<real,3>("wvel"               );
    auto dm_temp           = dm.get<real,3>("temperature"        );
    real3d dm_rho_v;
    if (water_vapor_exists) dm_rho_v = dm.get<real,3>("water_vapor");
    if (!dm.entry_exists("immersed_mask")) {
      dm.register_and_allocate<ImmersedMaskType>("immersed_mask",{nz,ny,nx});
    }
    auto dm_immersed_mask = dm.get<ImmersedMaskType,3>("immersed_mask");
    dm_immersed_mask = 0;
    real3d dm_immersed_rough("immersed_roughness_init",nz,ny,nx);
    dm_immersed_rough = roughness;
    if (water_vapor_exists) dm_rho_v = 0;
    // Quadrature parameters
    const int nqpoints = 9;
    SArray<real,nqpoints> qpoints;
    SArray<real,nqpoints> qweights;
    TransformMatrices::get_gll_points (qpoints );
    TransformMatrices::get_gll_weights(qweights);

    coupler.add_option<std::string>("bc_x1","periodic");
    coupler.add_option<std::string>("bc_x2","periodic");
    coupler.add_option<std::string>("bc_y1","periodic");
    coupler.add_option<std::string>("bc_y2","periodic");
    coupler.add_option<std::string>("bc_z1","wall_frictioned");
    coupler.add_option<std::string>("bc_z2","wall_free_slip");
    auto enable_gravity = coupler.get_option<bool>("enable_gravity",true);


    if (coupler.get_option<std::string>("init_data") == "building") {

      real uref = 10;
      real href = 300;
      auto compute_theta = KOKKOS_LAMBDA (real z) -> real { return 300; };
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      real x0 = xlen/3;
      real y0 = ylen/2;
      real xr = xlen/8;
      real yr = ylen/8;
      real z2 = zlen/4;
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          for (int jj=0; jj<nqpoints; jj++) {
            for (int ii=0; ii<nqpoints; ii++) {
              real x         = (i_beg+i+0.5)*dx + qpoints(ii)*dx;
              real y         = (j_beg+j+0.5)*dy + qpoints(jj)*dy;
              real z         = zmid(k)          + qpoints(kk)*dz(k);
              real theta     = compute_theta(z);
              real p         = pressGLL(k,kk);
              real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
              real rho       = rho_theta / theta;
              real umag      = uref*std::log(std::max(z,roughness)/roughness)/std::log(href/roughness);
              real u         = umag;
              real v         = 0;
              real w         = 0;
              real T         = p/(rho*R_d);
              real rho_v     = 0;
              real wt        = qweights(kk)*qweights(jj)*qweights(ii);
              dm_rho_d        (k,j,i) += rho * wt;
              dm_uvel         (k,j,i) += u   * wt;
              dm_vvel         (k,j,i) += v   * wt;
              dm_wvel         (k,j,i) += w   * wt;
              dm_temp         (k,j,i) += T   * wt;
              if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
            }
          }
        }
        ImmersedMask imm_mask{0};
        for (int ksub=0; ksub < NS; ksub++) {
          for (int jsub=0; jsub < NS; jsub++) {
            for (int isub=0; isub < NS; isub++) {
              real imm_prop = 0;
              for (int kk=0; kk<nqpoints; kk++) {
                for (int jj=0; jj<nqpoints; jj++) {
                  for (int ii=0; ii<nqpoints; ii++) {
                    real x   = (i_beg+i)*dx + (isub+0.5)*dx   /NS + qpoints(ii)*dx   /NS;
                    real y   = (j_beg+j)*dy + (jsub+0.5)*dy   /NS + qpoints(jj)*dy   /NS;
                    real z   = zint(k)      + (ksub+0.5)*dz(k)/NS + qpoints(kk)*dz(k)/NS;
                    bool imm = x >= x0-xr && x <= x0+xr && y >= y0-yr && y <= y0+yr && z <= z2;
                    imm_prop += (imm ? 1 : 0) * qweights(kk)*qweights(jj)*qweights(ii);
                  }
                }
              }
              imm_mask.set(ksub,jsub,isub,imm_prop > immersed_threshold);
            }
          }
        }
        dm_immersed_mask(k,j,i) = imm_mask.get();
        dm_uvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_vvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_wvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
      });

    } else if (coupler.get_option<std::string>("init_data") == "cubes_periodic") {

      real constexpr p0     = 1.e5;
      real constexpr theta0 = 300;
      real constexpr u0     = 10;
      real constexpr h      = .02;
      coupler.add_option<std::string>("bc_x1","periodic");
      coupler.add_option<std::string>("bc_x2","periodic");
      coupler.add_option<std::string>("bc_y1","periodic");
      coupler.add_option<std::string>("bc_y2","periodic");
      coupler.add_option<std::string>("bc_z1","wall_free_slip");
      coupler.add_option<std::string>("bc_z2","wall_free_slip");
      auto enable_gravity = coupler.get_option<bool>("enable_gravity",false);
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        real x  = (i_beg+i+0.5_fp)*dx;
        real y  = (j_beg+j+0.5_fp)*dy;
        real z  = zmid(k);
        real p  = p0;
        real rt = std::pow( p/C0 , 1._fp/gamma_d );
        real r  = rt / theta0;
        real T  = p/R_d/r;
        dm_rho_d(k,j,i) = r;
        dm_uvel (k,j,i) = u0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = T;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        yakl::Random rand(0,k*ny_glob*nx_glob + (j_beg+j)*nx_glob + (i_beg+i));
        if (z <= 400) dm_uvel(k,j,i) += rand.gen_uniform<real>(-0.1,0.1);
        if (z <= 400) dm_vvel(k,j,i) += rand.gen_uniform<real>(-0.1,0.1);
        if ( (x >= 1*h/2 && x <= 3*h/2 && y >= 1*h/2 && y <= 3*h/2 && z <= h) ||  // Cube 1
             (x >= 1*h/2 && x <= 3*h/2 && y >= 5*h/2 && y <= 7*h/2 && z <= h) ||  // Cube 2
             (x >= 5*h/2 && x <= 7*h/2 && y >= 3*h/2 && y <= 5*h/2 && z <= h) ||  // Cube 3
             (x >= 5*h/2 && x <= 7*h/2 && y >= 0*h/2 && y <= 1*h/2 && z <= h) ||  // Cube 4a
             (x >= 5*h/2 && x <= 7*h/2 && y >= 7*h/2 && y <= 8*h/2 && z <= h) ) { // Cube 4b
          dm_immersed_mask(k,j,i) = ImmersedMask::full_val;
          dm_uvel(k,j,i) = 0;
          dm_vvel(k,j,i) = 0;
          dm_wvel(k,j,i) = 0;
        }
      });

    } else if (coupler.get_option<std::string>("init_data") == "constant") {

      coupler.set_option<std::string>("bc_x1","open");
      coupler.set_option<std::string>("bc_x2","open");
      coupler.set_option<std::string>("bc_y1","open");
      coupler.set_option<std::string>("bc_y2","open");
      coupler.set_option<bool>("enable_gravity",false);
      real u  = coupler.get_option<real>( "constant_uvel"  , 10.  );
      real v  = coupler.get_option<real>( "constant_vvel"  , 0.   );
      real w  = 0;
      real T  = coupler.get_option<real>( "constant_temp"  , 300. );
      real p  = coupler.get_option<real>( "constant_press" , 1.e5 );
      real r  = p/(R_d*T);
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = r;
        dm_uvel (k,j,i) = u;
        dm_vvel (k,j,i) = v;
        dm_wvel (k,j,i) = w;
        dm_temp (k,j,i) = T;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
      });

    } else if (coupler.get_option<std::string>("init_data") == "channel") {

      coupler.set_option<std::string>("bc_x1","periodic");
      coupler.set_option<std::string>("bc_x2","periodic");
      coupler.set_option<std::string>("bc_y1","periodic");
      coupler.set_option<std::string>("bc_y2","periodic");
      coupler.set_option<std::string>("bc_z1","wall_frictioned");
      coupler.set_option<std::string>("bc_z2","wall_frictioned");
      coupler.set_option<bool>("enable_gravity",false);
      real u0 = coupler.get_option<real>( "constant_uvel"  , 1.   );
      real v0 = coupler.get_option<real>( "constant_vvel"  , 0.   );
      real w0 = 0;
      real T0 = coupler.get_option<real>( "constant_temp"  , 300. );
      real p0 = coupler.get_option<real>( "constant_press" , 1.e5 );
      real r0 = p0/(R_d*T0);
      real ustar = coupler.get_option<real>( "surface_flux_fixed_ustar" );
      real vk    = 0.40;
      real z0    = 1./std::exp(vk*u0/ustar);
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        real z    = std::min( zmid(k) , zlen - zmid(k) );
        real umag = u0*std::log((z+z0)/z0)/std::log((zlen/2+z0)/z0);
        dm_rho_d(k,j,i) = r0;
        dm_uvel (k,j,i) = umag;
        dm_vvel (k,j,i) = v0;
        dm_wvel (k,j,i) = w0;
        dm_temp (k,j,i) = T0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
      });

    } else if (coupler.get_option<std::string>("init_data") == "city_stretched") {

      dm_immersed_rough = coupler.get_option<real>("building_roughness");
      auto faces = coupler.get_data_manager_readwrite().get<float,3>("mesh_faces");
      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        if      (z <  500)            { return 300;                        }
        else if (z >= 500 && z < 650) { return 300+0.08*(z-500);           }
        else                          { return 300+0.08*150+0.003*(z-650); }
      };
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      float6d zmesh("zmesh",ny,nx,NS,NS,nqpoints,nqpoints);
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<6>(ny,nx,NS,NS,nqpoints,nqpoints) ,
                                        KOKKOS_LAMBDA (int j, int i, int jsub, int isub, int jj, int ii) {
        real x = (i_beg+i)*dx + (isub+0.5)*dx/NS + qpoints(ii)*dx/NS;
        real y = (j_beg+j)*dy + (jsub+0.5)*dy/NS + qpoints(jj)*dy/NS;
        zmesh(j,i,jsub,isub,jj,ii) = modules::TriMesh::max_height(x,y,faces,0);
        if (zmesh(j,i,jsub,isub,jj,ii) < 1.e-6) zmesh(j,i,jsub,isub,jj,ii) = -1;
      });
      auto u_g = coupler.get_option<real>("geostrophic_u",10.);
      auto v_g = coupler.get_option<real>("geostrophic_v",0. );
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          for (int jj=0; jj<nqpoints; jj++) {
            for (int ii=0; ii<nqpoints; ii++) {
              real z         = zmid(k) + qpoints(kk)*dz(k);
              real theta     = compute_theta(z);
              real p         = pressGLL(k,kk);
              real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
              real rho       = rho_theta / theta;
              real u         = u_g;
              real v         = v_g;
              real w         = 0;
              real T         = p/(rho*R_d);
              real rho_v     = 0;
              real wt = qweights(kk)*qweights(jj)*qweights(ii);
              dm_rho_d(k,j,i) += rho * wt;
              dm_uvel (k,j,i) += u   * wt;
              dm_vvel (k,j,i) += v   * wt;
              dm_wvel (k,j,i) += w   * wt;
              dm_temp (k,j,i) += T   * wt;
              if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
            }
          }
        }
        ImmersedMask imm_mask{0};
        for (int ksub=0; ksub < NS; ksub++) {
          for (int jsub=0; jsub < NS; jsub++) {
            for (int isub=0; isub < NS; isub++) {
              real imm_prop = 0;
              for (int kk=0; kk<nqpoints; kk++) {
                for (int jj=0; jj<nqpoints; jj++) {
                  for (int ii=0; ii<nqpoints; ii++) {
                    real x   = (i_beg+i)*dx + (isub+0.5)*dx   /NS + qpoints(ii)*dx   /NS;
                    real y   = (j_beg+j)*dy + (jsub+0.5)*dy   /NS + qpoints(jj)*dy   /NS;
                    real z   = zint(k)      + (ksub+0.5)*dz(k)/NS + qpoints(kk)*dz(k)/NS;
                    bool imm = (z<=zmesh(j,i,jsub,isub,jj,ii) ? 1 : 0);
                    imm_prop += (imm ? 1 : 0) * qweights(kk)*qweights(jj)*qweights(ii);
                  }
                }
              }
              imm_mask.set(ksub,jsub,isub,imm_prop > immersed_threshold);
            }
          }
        }
        dm_immersed_mask(k,j,i) = imm_mask.get();
        dm_uvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_vvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_wvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
      });

    } else if (coupler.get_option<std::string>("init_data") == "city") {

      dm_immersed_rough = coupler.get_option<real>("building_roughness");
      real uref = 20;
      real href = 500;
      auto faces = coupler.get_data_manager_readwrite().get<float,3>("mesh_faces");
      auto compute_theta = KOKKOS_LAMBDA (real z) -> real { return 300; };
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      auto t1 = std::chrono::high_resolution_clock::now();
      if (coupler.is_mainproc()) std::cout << "*** Beginning setup ***" << std::endl;
      float6d zmesh("zmesh",ny,nx,NS,NS,nqpoints,nqpoints);
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<6>(ny,nx,NS,NS,nqpoints,nqpoints) ,
                                        KOKKOS_LAMBDA (int j, int i, int jsub, int isub, int jj, int ii) {
        real x = (i_beg+i)*dx + (isub+0.5)*dx/NS + qpoints(ii)*dx/NS;
        real y = (j_beg+j)*dy + (jsub+0.5)*dy/NS + qpoints(jj)*dy/NS;
        zmesh(j,i,jsub,isub,jj,ii) = modules::TriMesh::max_height(x,y,faces,0);
        if (zmesh(j,i,jsub,isub,jj,ii) < 1.e-6) zmesh(j,i,jsub,isub,jj,ii) = -1;
      });
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          for (int jj=0; jj<nqpoints; jj++) {
            for (int ii=0; ii<nqpoints; ii++) {
              real x         = (i_beg+i+0.5)*dx + qpoints(ii)*dx;
              real y         = (j_beg+j+0.5)*dy + qpoints(jj)*dy;
              real z         = zmid(k)          + qpoints(kk)*dz(k);
              real theta     = compute_theta(z);
              real p         = pressGLL(k,kk);
              real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
              real rho       = rho_theta / theta;
              real umag      = uref*std::log(std::max(z,roughness)/roughness)/std::log(href/roughness);
              real ang       = 29./180.*M_PI;
              real u         = umag*std::cos(ang);
              real v         = umag*std::sin(ang);
              real w         = 0;
              real T         = p/(rho*R_d);
              real rho_v     = 0;
              real wt = qweights(kk)*qweights(jj)*qweights(ii);
              dm_rho_d        (k,j,i) += rho * wt;
              dm_uvel         (k,j,i) += u   * wt;
              dm_vvel         (k,j,i) += v   * wt;
              dm_wvel         (k,j,i) += w   * wt;
              dm_temp         (k,j,i) += T   * wt;
              if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
            }
          }
        }
        ImmersedMask imm_mask{0};
        for (int ksub=0; ksub < NS; ksub++) {
          for (int jsub=0; jsub < NS; jsub++) {
            for (int isub=0; isub < NS; isub++) {
              real imm_prop = 0;
              for (int kk=0; kk<nqpoints; kk++) {
                for (int jj=0; jj<nqpoints; jj++) {
                  for (int ii=0; ii<nqpoints; ii++) {
                    real x   = (i_beg+i)*dx + (isub+0.5)*dx   /NS + qpoints(ii)*dx   /NS;
                    real y   = (j_beg+j)*dy + (jsub+0.5)*dy   /NS + qpoints(jj)*dy   /NS;
                    real z   = zint(k)      + (ksub+0.5)*dz(k)/NS + qpoints(kk)*dz(k)/NS;
                    bool imm = (z<=zmesh(j,i,jsub,isub,jj,ii) ? 1 : 0);
                    imm_prop += (imm ? 1 : 0) * qweights(kk)*qweights(jj)*qweights(ii);
                  }
                }
              }
              imm_mask.set(ksub,jsub,isub,imm_prop > immersed_threshold);
            }
          }
        }
        dm_immersed_mask(k,j,i) = imm_mask.get();
        dm_uvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_vvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_wvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
      });
      std::chrono::duration<double> dur = std::chrono::high_resolution_clock::now() - t1;
      if (coupler.is_mainproc()) std::cout << "*** Finished setup in [" << dur.count() << "] seconds ***" << std::endl;

    } else if (coupler.get_option<std::string>("init_data") == "tank_set") {

      coupler.set_option<bool       >("enable_gravity",false);
      coupler.set_option<std::string>("bc_x1","periodic"      ); // Boundary condition in west   x direction
      coupler.set_option<std::string>("bc_x2","periodic"      ); // Boundary condition in east   x direction
      if (coupler.get_option<bool>( "tank_set_large" , false )) {
        coupler.set_option<std::string>("bc_y1","periodic"); // Boundary condition in south  y direction
        coupler.set_option<std::string>("bc_y2","periodic"); // Boundary condition in north  y direction
      } else {
        coupler.set_option<std::string>("bc_y1","wall_frictioned"); // Boundary condition in south  y direction
        coupler.set_option<std::string>("bc_y2","wall_frictioned"); // Boundary condition in north  y direction
      }
      coupler.set_option<std::string>("bc_z1","wall_frictioned"); // Boundary condition in bottom z direction
      coupler.set_option<std::string>("bc_z2","wall_frictioned"); // Boundary condition in top    z direction
      auto rho   = coupler.get_option<real>("init_density");
      auto T     = coupler.get_option<real>("init_temperature");
      auto u     = coupler.get_option<real>("init_uvel");
      auto v     = coupler.get_option<real>("init_vvel");
      auto faces = coupler.get_data_manager_readwrite().get<float,3>("mesh_faces");
      auto t1    = std::chrono::high_resolution_clock::now();
      if (coupler.is_mainproc()) std::cout << "*** Beginning setup ***" << std::endl;
      float6d zmesh("zmesh",ny,nx,NS,NS,nqpoints,nqpoints);
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<6>(ny,nx,NS,NS,nqpoints,nqpoints) ,
                                        KOKKOS_LAMBDA (int j, int i, int jsub, int isub, int jj, int ii) {
        real x = (i_beg+i)*dx + (isub+0.5)*dx/NS + qpoints(ii)*dx/NS;
        real y = (j_beg+j)*dy + (jsub+0.5)*dy/NS + qpoints(jj)*dy/NS;
        zmesh(j,i,jsub,isub,jj,ii) = modules::TriMesh::max_height(x,y,faces,0);
        if (zmesh(j,i,jsub,isub,jj,ii) < 1.e-6) zmesh(j,i,jsub,isub,jj,ii) = -1;
      });
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = rho;
        dm_uvel (k,j,i) = u;
        dm_vvel (k,j,i) = v;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = T;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        ImmersedMask imm_mask{0};
        for (int ksub=0; ksub < NS; ksub++) {
          for (int jsub=0; jsub < NS; jsub++) {
            for (int isub=0; isub < NS; isub++) {
              real imm_prop = 0;
              for (int kk=0; kk<nqpoints; kk++) {
                for (int jj=0; jj<nqpoints; jj++) {
                  for (int ii=0; ii<nqpoints; ii++) {
                    real x   = (i_beg+i)*dx + (isub+0.5)*dx   /NS + qpoints(ii)*dx   /NS;
                    real y   = (j_beg+j)*dy + (jsub+0.5)*dy   /NS + qpoints(jj)*dy   /NS;
                    real z   = zint(k)      + (ksub+0.5)*dz(k)/NS + qpoints(kk)*dz(k)/NS;
                    bool imm = (z<=zmesh(j,i,jsub,isub,jj,ii) ? 1 : 0);
                    imm_prop += (imm ? 1 : 0) * qweights(kk)*qweights(jj)*qweights(ii);
                  }
                }
              }
              imm_mask.set(ksub,jsub,isub,imm_prop > immersed_threshold);
            }
          }
        }
        dm_immersed_mask(k,j,i) = imm_mask.get();
        dm_uvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_vvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_wvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
      });
      std::chrono::duration<double> dur = std::chrono::high_resolution_clock::now() - t1;
      if (coupler.is_mainproc()) std::cout << "*** Finished setup in [" << dur.count() << "] seconds ***" << std::endl;

    } else if (coupler.get_option<std::string>("init_data") == "sphere") {

      coupler.set_option<std::string>("bc_x1","periodic");
      coupler.set_option<std::string>("bc_x2","periodic");
      coupler.set_option<std::string>("bc_y1","periodic");
      coupler.set_option<std::string>("bc_y2","periodic");
      coupler.set_option<std::string>("bc_z1","periodic");
      coupler.set_option<std::string>("bc_z2","periodic");
      coupler.set_option<bool>("enable_gravity",false);
      real u  = coupler.get_option<real>( "constant_uvel"  , 20.  );
      real v  = coupler.get_option<real>( "constant_vvel"  , 0.   );
      real w  = 0;
      real T  = coupler.get_option<real>( "constant_temp"  , 300. );
      real p  = coupler.get_option<real>( "constant_press" , 1.e5 );
      real r  = p/(R_d*T);
      real sph_r  = zlen/10;
      real sph_x0 = sph_r*4;
      real sph_y0 = ylen/2;
      real sph_z0 = zlen/2;
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = r;
        dm_uvel (k,j,i) = u;
        dm_vvel (k,j,i) = v;
        dm_wvel (k,j,i) = w;
        dm_temp (k,j,i) = T;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        ImmersedMask imm_mask{0};
        for (int ksub=0; ksub < NS; ksub++) {
          for (int jsub=0; jsub < NS; jsub++) {
            for (int isub=0; isub < NS; isub++) {
              real imm_prop = 0;
              for (int kk=0; kk<nqpoints; kk++) {
                for (int jj=0; jj<nqpoints; jj++) {
                  for (int ii=0; ii<nqpoints; ii++) {
                    real x   = (i_beg+i)*dx + (isub+0.5)*dx   /NS + qpoints(ii)*dx   /NS;
                    real y   = (j_beg+j)*dy + (jsub+0.5)*dy   /NS + qpoints(jj)*dy   /NS;
                    real z   = zint(k)      + (ksub+0.5)*dz(k)/NS + qpoints(kk)*dz(k)/NS;
                    real rad = std::sqrt( (x-sph_x0)*(x-sph_x0) + (y-sph_y0)*(y-sph_y0) + (z-sph_z0)*(z-sph_z0) );
                    bool imm = rad <= sph_r;
                    imm_prop += (imm ? 1 : 0) * qweights(kk)*qweights(jj)*qweights(ii);
                  }
                }
              }
              imm_mask.set(ksub,jsub,isub,imm_prop > immersed_threshold);
            }
          }
        }
        dm_immersed_mask(k,j,i) = imm_mask.get();
        dm_uvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_vvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
        dm_wvel(k,j,i) *= ImmersedMask{dm_immersed_mask(k,j,i)}.any() ? 0 : 1;
      });

    } else if (coupler.get_option<std::string>("init_data") == "shallow_convection") {

      if (! water_vapor_exists) endrun("ERROR: shallow_convection initialization requires the water_vapor tracer");

      // auto compute_u = KOKKOS_LAMBDA (real z) -> real {
      //   real constexpr z0 = 0;
      //   real constexpr z1 = 700;
      //   real constexpr z2 = 3000;
      //   real constexpr v0 = -8.75;
      //   real constexpr v1 = -8.75;
      //   real constexpr v2 = -4.61;
      //   if      (z >= z0 && z <= z1) { return v0+(v1-v0)/(z1-z0)*(z-z0); }
      //   else if (z >  z1 && z <= z2) { return v1+(v2-v1)/(z2-z1)*(z-z1); }
      //   return 0;
      // };
      auto compute_qv = KOKKOS_LAMBDA (real z) -> real {
        real constexpr z0 = 0;
        real constexpr z1 = 520;
        real constexpr z2 = 1480;
        real constexpr z3 = 2000;
        real constexpr z4 = 3000;
        real constexpr v0 = 17.0e-3;
        real constexpr v1 = 16.3e-3;
        real constexpr v2 = 10.7e-3;
        real constexpr v3 = 4.2e-3 ;
        real constexpr v4 = 3.0e-3 ;
        if      (z >= z0 && z <= z1) { return v0+(v1-v0)/(z1-z0)*(z-z0); }
        else if (z >  z1 && z <= z2) { return v1+(v2-v1)/(z2-z1)*(z-z1); }
        else if (z >  z2 && z <= z3) { return v2+(v3-v2)/(z3-z2)*(z-z2); }
        else if (z >  z3 && z <= z4) { return v3+(v4-v3)/(z4-z3)*(z-z3); }
        return 0;
      };
      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        real constexpr z0 = 0;
        real constexpr z1 = 520;
        real constexpr z2 = 1480;
        real constexpr z3 = 2000;
        real constexpr z4 = 3000;
        real constexpr v0 = 298.7;
        real constexpr v1 = 298.7;
        real constexpr v2 = 302.4;
        real constexpr v3 = 308.2;
        real constexpr v4 = 311.85;
        if      (z >= z0 && z <= z1) { return v0+(v1-v0)/(z1-z0)*(z-z0); }
        else if (z >  z1 && z <= z2) { return v1+(v2-v1)/(z2-z1)*(z-z1); }
        else if (z >  z2 && z <= z3) { return v2+(v3-v2)/(z3-z2)*(z-z2); }
        else if (z >  z3 && z <= z4) { return v3+(v4-v3)/(z4-z3)*(z-z3); }
        return 0;
      };
      auto p0 = 1.015e5;
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          real z         = zmid(k) + qpoints(kk)*dz(k);
          real qv        = compute_qv(z)*(1+compute_qv(z));
          for (int iter=0; iter < 10; iter++) { qv = compute_qv(z)*(1+qv); }
          real theta     = compute_theta(z);
          real p         = pressGLL(k,kk);
          real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
          real rho       = rho_theta / theta;
          real rho_d     = rho / (1 + qv);
          real rho_v     = rho - rho_d;
          real u         = 0; // compute_u(z);
          real v         = 0;
          real w         = 0;
          real T         = p/(rho_d*R_d+rho_v*R_v);
          real wt = qweights(kk);
          dm_rho_d(k,j,i) += rho_d * wt;
          dm_uvel (k,j,i) += u     * wt;
          dm_vvel (k,j,i) += v     * wt;
          dm_wvel (k,j,i) += w     * wt;
          dm_temp (k,j,i) += T     * wt;
          if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
        }
      });

    } else if (coupler.get_option<std::string>("init_data") == "ABL_neutral") {

      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        if      (z <  500)            { return 300;                        }
        else if (z >= 500 && z < 650) { return 300+0.08*(z-500);           }
        else                          { return 300+0.08*150+0.003*(z-650); }
      };
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      auto u_g = coupler.get_option<real>("geostrophic_u",10.);
      auto v_g = coupler.get_option<real>("geostrophic_v",0. );
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          real z         = zmid(k) + qpoints(kk)*dz(k);
          real theta     = compute_theta(z);
          real p         = pressGLL(k,kk);
          real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
          real rho       = rho_theta / theta;
          real u         = u_g;
          real v         = v_g;
          real w         = 0;
          real T         = p/(rho*R_d);
          real rho_v     = 0;
          real wt = qweights(kk);
          dm_rho_d(k,j,i) += rho   * wt;
          dm_uvel (k,j,i) += u     * wt;
          dm_vvel (k,j,i) += v     * wt;
          dm_wvel (k,j,i) += w     * wt;
          dm_temp (k,j,i) += T     * wt;
          if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
        }
      });

    } else if (coupler.get_option<std::string>("init_data") == "nrel_5mw_convective") {

      real z1 = 0;
      real z2 = 750;
      real z3 = 850;
      real z4 = 2000;
      real T1 = 300;
      real T2 = 300;
      real T3 = 308;
      real T4 = 311.45;
      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        if      (z < z1) { return T1                         ; }
        if      (z < z2) { return T1 + (z-z1)*(T2-T1)/(z2-z1); }
        else if (z < z3) { return T2 + (z-z2)*(T3-T2)/(z3-z2); }
        else if (z < z4) { return T3 + (z-z3)*(T4-T3)/(z4-z3); }
        else             { return T4                         ; }
      };
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0/(p0/R_d/T1),grav,R_d,cp_d).createDeviceCopy();
      auto hub_u = coupler.get_option<real>("hub_height_uvel");
      auto hub_v = coupler.get_option<real>("hub_height_vvel");
      auto hub_z = coupler.get_option<real>("turbine_hub_height");
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          real z         = zmid(k) + qpoints(kk)*dz(k);
          real theta     = compute_theta(z);
          real p         = pressGLL(k,kk);
          real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
          real rho       = rho_theta / theta;
          real u         = hub_u * std::log(std::max(z,roughness)/roughness) / std::log(hub_z/roughness);
          real v         = hub_v * std::log(std::max(z,roughness)/roughness) / std::log(hub_z/roughness);
          real w         = 0;
          real T         = p/(rho*R_d);
          real rho_v     = 0;
          real wt = qweights(kk);
          dm_rho_d(k,j,i) += rho   * wt;
          dm_uvel (k,j,i) += u     * wt;
          dm_vvel (k,j,i) += v     * wt;
          dm_wvel (k,j,i) += w     * wt;
          dm_temp (k,j,i) += T     * wt;
          if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
        }
      });


    } else if (coupler.get_option<std::string>("init_data") == "ABL_convective") {

      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        if   (z <  600) { return 309;               }
        else            { return 309+0.004*(z-600); }
      };
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      auto u_g = coupler.get_option<real>("geostrophic_u",10.);
      auto v_g = coupler.get_option<real>("geostrophic_v",0.);
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          real z         = zmid(k) + qpoints(kk)*dz(k);
          real theta     = compute_theta(z);
          real p         = pressGLL(k,kk);
          real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
          real rho       = rho_theta / theta;
          real u         = u_g;
          real v         = v_g;
          real w         = 0;
          real T         = p/(rho*R_d);
          real rho_v     = 0;
          real wt = qweights(kk);
          dm_rho_d(k,j,i) += rho   * wt;
          dm_uvel (k,j,i) += u     * wt;
          dm_vvel (k,j,i) += v     * wt;
          dm_wvel (k,j,i) += w     * wt;
          dm_temp (k,j,i) += T     * wt;
          if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
        }
      });

    } else if (coupler.get_option<std::string>("init_data") == "ABL_convective2") {

      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        if   (z <  500) { return 300-0.02*z;       }
        else            { return 290+0.05*(z-500); }
      };
      real p0     = 1*R_d*300; // Assume a density of one
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      real uref     = coupler.get_option<real>("hub_height_wind_mag",12); // Velocity at hub height
      real href     = coupler.get_option<real>("turbine_hub_height",90);  // Height of hub / center of windmills
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          real z         = zmid(k) + qpoints(kk)*dz(k);
          real theta     = compute_theta(z);
          real p         = pressGLL(k,kk);
          real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
          real rho       = rho_theta / theta;
          real ustar     = uref / std::log(href/roughness);
          real u         = ustar * std::log(std::max(z,roughness)/roughness);
          real v         = 0;
          real w         = 0;
          real T         = p/(rho*R_d);
          real rho_v     = 0;
          real wt = qweights(kk);
          dm_rho_d(k,j,i) += rho   * wt;
          dm_uvel (k,j,i) += u     * wt;
          dm_vvel (k,j,i) += v     * wt;
          dm_wvel (k,j,i) += w     * wt;
          dm_temp (k,j,i) += T     * wt;
          if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
        }
      });

    } else if (coupler.get_option<std::string>("init_data") == "ABL_stable") {

      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        if   (z <  100) { return 265;              }
        else            { return 265+0.01*(z-100); }
      };
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      auto u_g = coupler.get_option<real>("geostrophic_u",8.);
      auto v_g = coupler.get_option<real>("geostrophic_v",0.);
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          real z         = zmid(k) + qpoints(kk)*dz(k);
          real theta     = compute_theta(z);
          real p         = pressGLL(k,kk);
          real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
          real rho       = rho_theta / theta;
          real u         = u_g;
          real v         = v_g;
          real w         = 0;
          real T         = p/(rho*R_d);
          real rho_v     = 0;
          real wt = qweights(kk);
          dm_rho_d(k,j,i) += rho   * wt;
          dm_uvel (k,j,i) += u     * wt;
          dm_vvel (k,j,i) += v     * wt;
          dm_wvel (k,j,i) += w     * wt;
          dm_temp (k,j,i) += T     * wt;
          if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
        }
      });

    } else if (coupler.get_option<std::string>("init_data") == "ABL_stable_bvf") {

      real theta0 = 300;
      real p0     = 1*R_d*theta0; // Assume a density of one
      auto bvf    = coupler.get_option<real>("bvf_freq",0.01);
      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        if   (z <  100) { return 300;              }
        else            { return 300+0.01*(z-100); }
      };
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      real uref     = coupler.get_option<real>("hub_height_wind_mag",12); // Velocity at hub height
      real href     = coupler.get_option<real>("turbine_hub_height",90);  // Height of hub / center of windmills
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          real z         = zmid(k) + qpoints(kk)*dz(k);
          real theta     = compute_theta(z);
          real p         = pressGLL(k,kk);
          real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
          real rho       = rho_theta / theta;
          real ustar     = uref / std::log(href/roughness);
          real u         = ustar * std::log(std::max(z,roughness)/roughness);
          real v         = 0;
          real w         = 0;
          real T         = p/(rho*R_d);
          real rho_v     = 0;
          real wt = qweights(kk);
          dm_rho_d(k,j,i) += rho   * wt;
          dm_uvel (k,j,i) += u     * wt;
          dm_vvel (k,j,i) += v     * wt;
          dm_wvel (k,j,i) += w     * wt;
          dm_temp (k,j,i) += T     * wt;
          if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
        }
      });

    } else if (coupler.get_option<std::string>("init_data") == "ABL_neutral2") {

      auto compute_theta = KOKKOS_LAMBDA (real z) -> real {
        // if      (z <  500)            { return 300;                        }
        // else if (z >= 500 && z < 650) { return 300+0.08*(z-500);           }
        // else                          { return 300+0.08*150+0.003*(z-650); }
        return 300;
      };
      real uref     = coupler.get_option<real>("hub_height_wind_mag",12); // Velocity magnitude at hub height
      real dref     = coupler.get_option<real>("hub_height_wind_dir",0 ); // Velocity direction at hub height
      real href     = coupler.get_option<real>("turbine_hub_height" ,90); // Height of hub / center of windmills
      auto pressGLL = modules::integrate_hydrostatic_pressure_gll_theta(compute_theta,zint,dz,p0,grav,R_d,cp_d).createDeviceCopy();
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          real z         = zmid(k) + qpoints(kk)*dz(k);
          real theta     = compute_theta(z);
          real p         = pressGLL(k,kk);
          real rho_theta = std::pow( p/C0 , 1._fp/gamma_d );
          real rho       = rho_theta / theta;
          real ustar     = uref / std::log(href/roughness);
          real u         = ustar * std::log(std::max(z,roughness)/roughness) * std::cos(dref);
          real v         = ustar * std::log(std::max(z,roughness)/roughness) * std::sin(dref);
          real w         = 0;
          real T         = p/(rho*R_d);
          real rho_v     = 0;
          real wt = qweights(kk);
          dm_rho_d(k,j,i) += rho   * wt;
          dm_uvel (k,j,i) += u     * wt;
          dm_vvel (k,j,i) += v     * wt;
          dm_wvel (k,j,i) += w     * wt;
          dm_temp (k,j,i) += T     * wt;
          if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
        }
      });

    } else if (coupler.get_option<std::string>("init_data") == "AWAKEN_neutral") {

      real uref   = 6.27;
      real angle  = 4.33;
      real theta0 = 305;
      real href   = 89;
      real pwr    = 0.116;
      real slope  = -grav*std::pow( p0 , R_d/cp_d ) / (cp_d*theta0);
      realHost1d press_host("press",nz);
      auto dz_host = dz.createHostCopy();
      press_host(0) = std::pow( p0 , R_d/cp_d ) + slope*dz_host(0)/2;
      for (int k=1; k < nz; k++) { press_host(k) = press_host(k-1) + slope*(dz_host(k-1)+dz_host(k))/2; }
      for (int k=0; k < nz; k++) { press_host(k) = std::pow( press_host(k) , cp_d/R_d ); }
      auto press = press_host.createDeviceCopy();
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        real zloc = zmid(k);
        real ustar = uref;
        real u     = ustar * std::pow( zloc/href , pwr );
        real p     = press(k);
        real rt    = std::pow( p/C0 , 1._fp/gamma_d );
        real r     = rt / theta0;
        real T     = p/R_d/r;
        dm_rho_d(k,j,i) = rt / theta0;
        dm_uvel (k,j,i) = u*std::cos(angle/180*M_PI);
        dm_vvel (k,j,i) = u*std::sin(angle/180*M_PI);
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = T;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
      });

    } else if (coupler.get_option<std::string>("init_data") == "supercell") {

      if (! water_vapor_exists) endrun("ERROR: supercell initialization requires the water_vapor tracer");

      YAML::Node config = YAML::LoadFile( "./inputs/wrf_supercell_sounding.yaml" );
      if ( !config ) { endrun("ERROR: Invalid turbine input file"); }
      auto sounding = config["sounding"].as<std::vector<std::vector<real>>>();
      int num_entries = sounding.size();
      realHost1d shost_height("s_height",num_entries);
      realHost1d shost_theta ("s_theta" ,num_entries);
      realHost1d shost_qv    ("s_qv"    ,num_entries);
      realHost1d shost_uvel  ("s_uvel"  ,num_entries);
      realHost1d shost_vvel  ("s_vvel"  ,num_entries);
      for (int i=0; i < num_entries; i++) {
        shost_height(i) = sounding[i][0];
        shost_theta (i) = sounding[i][1];
        shost_qv    (i) = sounding[i][2]/1000;
        shost_uvel  (i) = sounding[i][3];
        shost_vvel  (i) = sounding[i][4];
      }
      auto s_height = shost_height.createDeviceCopy();
      auto s_theta  = shost_theta .createDeviceCopy();
      auto s_qv     = shost_qv    .createDeviceCopy();
      auto s_uvel   = shost_uvel  .createDeviceCopy();
      auto s_vvel   = shost_vvel  .createDeviceCopy();
      // Linear interpolation in a reference variable based on u_infinity and reference u_infinity
      auto interp = KOKKOS_LAMBDA ( real1d ref_z , real1d ref_var , real z ) -> real {
        int imax = ref_z.size()-1; // Max index for the table
        if ( z < ref_z(0   ) ) return ref_var(0   );
        if ( z > ref_z(imax) ) return ref_var(imax);
        int i = 0;
        while (z > ref_z(i)) { i++; }
        if (i > 0) i--;
        real fac = (ref_z(i+1) - z) / (ref_z(i+1)-ref_z(i));
        return fac*ref_var(i) + (1-fac)*ref_var(i+1);
      };
      auto interp_host = KOKKOS_LAMBDA ( realHost1d ref_z , realHost1d ref_var , real z ) -> real {
        int imax = ref_z.size()-1; // Max index for the table
        if ( z < ref_z(0   ) ) return ref_var(0   );
        if ( z > ref_z(imax) ) return ref_var(imax);
        int i = 0;
        while (z > ref_z(i)) { i++; }
        if (i > 0) i--;
        real fac = (ref_z(i+1) - z) / (ref_z(i+1)-ref_z(i));
        return fac*ref_var(i) + (1-fac)*ref_var(i+1);
      };
      real T0  = 300;
      real Ttr = 213;
      real ztr = 12000;
      auto c_T = KOKKOS_LAMBDA (real z) -> real {
        if (z <= 12000) { return T0 + z/ztr*(Ttr-T0); }
        else            { return Ttr; }
      };
      auto c_qv = KOKKOS_LAMBDA (real z) -> real { return interp_host( shost_height , shost_qv , z ); };
      using modules::integrate_hydrostatic_pressure_gll_temp_qv;
      auto pressGLL = integrate_hydrostatic_pressure_gll_temp_qv(c_T,c_qv,zint,dz,p0,grav,R_d,R_v).createDeviceCopy();
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        dm_rho_d(k,j,i) = 0;
        dm_uvel (k,j,i) = 0;
        dm_vvel (k,j,i) = 0;
        dm_wvel (k,j,i) = 0;
        dm_temp (k,j,i) = 0;
        if (water_vapor_exists) dm_rho_v(k,j,i) = 0;
        for (int kk=0; kk<nqpoints; kk++) {
          for (int jj=0; jj<nqpoints; jj++) {
            for (int ii=0; ii<nqpoints; ii++) {
              real x     = (i_beg+i+0.5)*dx + qpoints(ii)*dx;
              real y     = (j_beg+j+0.5)*dy + qpoints(jj)*dy;
              real z     = zmid(k)          + qpoints(kk)*dz(k);
              real T     = c_T(z);
              real qv    = interp( s_height , s_qv    , z );
              real u     = interp( s_height , s_uvel  , z );
              real v     = interp( s_height , s_vvel  , z );
              real p     = pressGLL(k,kk);
              real rho_d = p/((R_d+qv*R_v)*T);
              real rho_v = qv*rho_d;
              real w     = 0;
              real wt = qweights(kk)*qweights(jj)*qweights(ii);
              dm_rho_d(k,j,i) += rho_d * wt;
              dm_uvel (k,j,i) += u     * wt;
              dm_vvel (k,j,i) += v     * wt;
              dm_wvel (k,j,i) += w     * wt;
              dm_temp (k,j,i) += T     * wt;
              if (water_vapor_exists) dm_rho_v(k,j,i) += rho_v * wt;
            }
          }
        }
      });

    } // if (init_data == ...)

    if (!dm.entry_exists("immersed_roughness")) {
      dm.register_and_allocate<real>("immersed_roughness",{nz,ny,nx});
    }
    dm_immersed_rough.deep_copy_to(dm.get<real,3>("immersed_roughness"));
    coupler.register_output_variable<ImmersedMaskType>("immersed_mask",core::Coupler::DIMS_3D,
                                           {{"units",std::string("1")}});
    coupler.register_output_variable<real>("immersed_roughness",core::Coupler::DIMS_3D,
                                           {{"units",std::string("m")}});
    modules::register_immersed_fraction_output(coupler);
  }

}
