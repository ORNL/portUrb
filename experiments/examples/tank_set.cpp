
#include "coupler.h"
#include "dynamics_cell_centered.h"
#include "time_averager.h"
#include "sc_init.h"
#include "sc_perturb.h"
#include "les_closure.h"
#include "surface_flux.h"
#include "uniform_pg_wind_forcing.h"
#include "TriMesh.h"
#include "tank_tracer_injection.h"
#include <numeric>
#include "edge_sponge.h"
#include "synthetic_turbulent_inflow.h"
#include "sponge_layer.h"

/*
In blender, delete the initial objects.
Import opensteetmap, buildings only, as separate objects.
Then rotate to align with your grid and delete what you want.
Export to obj with all options turn off except for triangulate faces turned on, Y Forward, Z Up.
We only want triangle faces for simplicity.
This code will handle the rest.
*/

int main(int argc, char** argv) {
  MPI_Init( &argc , &argv );
  Kokkos::initialize();
  yakl::init();
  {
    yakl::timer_start("main");

    bool large = false;

    real scale                = large ? 1 : 1./1250.;
    real dx                   = 0.30*scale;
    real u0                   = large ? 8 : 0.58;
    real turbulence_intensity = 0.06;
    real inj_conc_width       = 4.0*scale;
    real inj_wvel_width       = 4.5*scale;
    real inj_conc             = 0.65;
    real inj_wvel             = large ? 8.28 : 0.60;
    real roughness            = 0.000625*scale;
    real max_wind             = large ? 20 : 2;
    real cs                   = max_wind * 4;
    real ydom                 = large ? 400 : 200;
    real zdom                 = large ? 100 : 50;


    real les_delta_multiplier = 0.30;

    modules::TriMesh mesh;
    mesh.load_file("/ccs/home/imn/330deg.obj");
    mesh.zero_domain_lo();
    if (core::ParallelComm(MPI_COMM_WORLD).get_rank_id()==0) std::cout << mesh;
    real disk_x    = mesh.domain_hi.x;
    real disk_y    = mesh.domain_hi.y;
    real offset_x1 = (10 + 1 + 50) * (large ? 2 : 1); // 38.85 is the original fetch between grid and circle
    real offset_x2 = 30 * (large ? 2 : 1);
    real offset_y1 = (ydom-disk_y)/2;
    real offset_y2 = (ydom-disk_y)/2;
    mesh.add_offset(offset_x1,offset_y1,0);
    mesh.apply_scaling(scale,scale,scale);
    DEBUG_PRINT_MAIN_VAL(offset_x1+disk_x/2);

    // real        xlen        = std::ceil((mesh.domain_hi.x + 0     *scale)/dx)*dx;
    // real        ylen        = std::ceil((mesh.domain_hi.y + 0     *scale)/dx)*dx;
    // real        zlen        = std::ceil((mesh.domain_hi.z*5             )/dx)*dx;
    real        xlen        = mesh.domain_hi.x + offset_x2*scale;
    real        ylen        = ydom*scale;
    real        zlen        = zdom*scale;
    real        sim_time    = 10*xlen/u0;
    int         nx_glob     = xlen/dx;
    int         ny_glob     = ylen/dx;
    int         nz          = zlen/dx;
    real        dtphys_in   = 0;    // Use dycore time step
    int         dyn_cycle   = 2;
    real        out_freq    = xlen/u0/2;
    real        inform_freq = xlen/u0/20;
    std::string out_prefix  = "tank_set";
    bool        is_restart  = false;

    core::Coupler coupler;
    coupler.set_option<std::string>( "out_prefix"                         , out_prefix  );
    coupler.set_option<std::string>( "init_data"                          , "tank_set"  );
    coupler.set_option<real       >( "out_freq"                           , out_freq    );
    coupler.set_option<bool       >( "is_restart"                         , is_restart  );
    coupler.set_option<std::string>( "restart_file"                       , ""          );
    coupler.set_option<real       >( "latitude"                           , 0.          );
    coupler.set_option<real       >( "roughness"                          , roughness   );
    coupler.set_option<real       >( "init_density"                       , 1           );
    coupler.set_option<real       >( "init_temperature"                   , 300         );
    coupler.set_option<real       >( "init_uvel"                          , u0          );
    coupler.set_option<real       >( "init_vvel"                          , 0           );
    coupler.set_option<real       >( "cfl"                                , 0.6         );
    coupler.set_option<real       >( "dycore_max_wind"                    , max_wind    );
    coupler.set_option<real       >( "dycore_cs"                          , cs          );
    coupler.set_option<std::string>( "dycore_time_stepper"                , "linrk3"    );
    coupler.set_option<bool       >( "dycore_use_weno"                    , false       );
    coupler.set_option<bool       >( "dycore_use_weno_immersed"           , true        );
    coupler.set_option<bool       >( "dycore_buoyancy_theta"              , false       );
    coupler.set_option<bool       >( "dycore_immersed_hypervis"           , false       );
    coupler.set_option<int        >( "dycore_max_cycles"                  , dyn_cycle+1 );
    coupler.set_option<real       >( "kinematic_viscosity"                , large ? 1e-5 : 1.e-6 );
    coupler.set_option<real       >( "les_closure_delta_multiplier"       , les_delta_multiplier );
    coupler.set_option<bool       >( "surface_flux_force_theta"           , false       );
    coupler.set_option<bool       >( "surface_flux_stability_corrections" , false       );
    coupler.set_option<bool       >( "tank_set_large"                     , large       );

    coupler.init( core::ParallelComm(MPI_COMM_WORLD) ,
                  coupler.generate_levels_const_low_high(zlen,dx,11.2*scale,16*scale,dx*4) ,
                  // coupler.generate_levels_equal(nz,zlen) ,
                  ny_glob , nx_glob , ylen , xlen );

    nz = coupler.get_nz();

    int nfaces = mesh.faces.extent(0);
    coupler.get_data_manager_readwrite().register_and_allocate<float>("mesh_faces",{nfaces,3,3});
    mesh.faces.deep_copy_to( coupler.get_data_manager_readwrite().get<float,3>("mesh_faces") );
    Kokkos::fence();

    modules::Dynamics_Euler_Stratified  dycore;
    modules::SurfaceFlux                       sfc_flux;
    modules::Time_Averager                     time_averager;
    modules::LES_Closure                       les_closure;
    modules::EdgeSponge                        edge_sponge1;
    modules::EdgeSponge                        edge_sponge2;
    modules::DigitalFilterTurbulentInflow      inflow;

    coupler.add_tracer("tank_tracer","tank_tracer",true,false,true);
    coupler.get_data_manager_readwrite().get<real,3>("tank_tracer") = 0;

    custom_modules::sc_init   ( coupler );
    coupler.set_option<std::string>("bc_x1","precursor");
    coupler.set_option<std::string>("bc_x2","open"     );
    les_closure  .init        ( coupler );
    dycore       .init        ( coupler );
    custom_modules::register_tank_tracer_injection( coupler , dycore ,
                                                    (offset_x1+disk_x/2)*scale ,
                                                    (offset_y1+disk_y/2)*scale ,
                                                    inj_conc_width , inj_wvel_width , inj_conc , inj_wvel , "tank_tracer" );
    sfc_flux     .init        ( coupler );
    time_averager.init        ( coupler , {"tank_tracer"});
    edge_sponge1 .set_column  ( coupler , {"density_dry","temperature"} );
    edge_sponge2 .set_column  ( coupler , {"vvel","wvel"} );
    real1d u_mean("synthetic_inflow_u_mean",nz);
    real1d v_mean("synthetic_inflow_v_mean",nz);
    real1d intensity("synthetic_inflow_intensity",nz);
    u_mean    = u0;
    v_mean    = 0;
    intensity = turbulence_intensity;
    modules::DigitalFilterTurbulentInflow::Config inflow_config;
    inflow.init( coupler , dycore , u_mean , v_mean , intensity , inflow_config );
    custom_modules::sc_perturb( coupler );

    real etime = coupler.get_option<real>("elapsed_time");
    core::Counter output_counter( out_freq    , etime );
    core::Counter inform_counter( inform_freq , etime );

    // if restart, overwrite with restart data, and set the counters appropriately. Otherwise, write initial output
    if (is_restart) {
      coupler.overwrite_with_restart();
      etime = coupler.get_option<real>("elapsed_time");
      output_counter = core::Counter( out_freq    , etime-((int)(etime/out_freq   ))*out_freq    );
      inform_counter = core::Counter( inform_freq , etime-((int)(etime/inform_freq))*inform_freq );
    } else if (out_freq >= 0) {
      coupler.write_output_file( out_prefix , true );
    }

    std::vector<real> pgu;

    real dt = dtphys_in;
    Kokkos::fence();
    auto tm = std::chrono::high_resolution_clock::now();
    while (etime < sim_time) {
      // If dt <= 0, then set it to the dynamical core's max stable time step
      if (dtphys_in <= 0.) { dt = dycore.compute_time_step(coupler)*dyn_cycle; }
      // If we're about to go past the final time, then limit to time step to exactly hit the final time
      if (etime + dt > sim_time) { dt = sim_time - etime; }

      // Run modules
      {
        using core::Coupler;
        using modules::uniform_pg_wind_forcing_yzplane;
        using modules::uniform_pg_wind_forcing_specified;
        using modules::sponge_layer_w;
        // {
        //   real z1  = 0.013470728;
        //   real z2  = 0.02;
        //   real y1  = 0.1*ylen;
        //   real y2  = 0.9*ylen;
        //   real x0  = (offset_x1+disk_x/2)*scale;
        //   real v0  = 0.;
        //   real tau = dt;
        //   real force_v = false;
        //   real pguloc, pgvloc;
        //   coupler.run_module( [&] (Coupler &c) {
        //     std::tie(pguloc,pgvloc) = uniform_pg_wind_forcing_yzplane(c,dt,z1,z2,y1,y2,x0,force_v,u0,v0,tau);
        //   } , "pg_forcing" );
        //   pgu.push_back(pguloc);
        // }
        // {
        //   real utend = 1.1;
        //   real vtend = 0;
        //   coupler.run_module( [&] (Coupler &c) { uniform_pg_wind_forcing_specified(c,dt,utend,vtend); } , "pg_forcing" );
        // }
        coupler.run_module( [&] (Coupler &c) { edge_sponge1.apply      (c,0,0.1,0,0);   } , "edge_sponge1"  );
        coupler.run_module( [&] (Coupler &c) { inflow.apply(c,dycore,dt); } , "digital_filter_inflow" );
        coupler.run_module( [&] (Coupler &c) { dycore.time_step        (c,dt); } , "dycore"         );
        coupler.run_module( [&] (Coupler &c) { sfc_flux.apply          (c,dt); } , "surface_fluxes" );
        // coupler.run_module( [&] (Coupler &c) { les_closure.apply       (c,dt); } , "les_closure"    );
        if (large) {
          coupler.run_module( [&] (Coupler &c) { modules::sponge_layer_w(c,dt,0.25*xlen/u0,0.05); } , "sponge" );
        }
        coupler.run_module( [&] (Coupler &c) { time_averager.accumulate(c,dt); } , "time_averager"  );
      }

      // Update time step
      etime += dt; // Advance elapsed time
      coupler.set_option<real>("elapsed_time",etime);
      if (inform_freq >= 0. && inform_counter.update_and_check(dt)) {
        coupler.inform_user();
        inform_counter.reset();
        // DEBUG_PRINT_MAIN_VAL(std::accumulate(pgu.begin(), pgu.end(), 0.0) / pgu.size());
        // pgu.clear();
      }
      if (out_freq    >= 0. && output_counter.update_and_check(dt)) {
        coupler.write_output_file( out_prefix , true );
        time_averager.reset(coupler);
        output_counter.reset();
      }
    } // End main simulation loop

    yakl::timer_stop("main");
  }
  yakl::finalize();
  Kokkos::finalize();
  MPI_Finalize();
}
