
#include "coupler.h"
#include "dynamics_cell_centered.h"
#include "time_averager.h"
#include "sc_init.h"
#include "sc_perturb.h"
#include "integration_test.h"
#include "les_closure.h"
#include "windmill_actuators_yaw.h"
#include "surface_flux.h"
#include "uniform_pg_wind_forcing.h"
#include "Ensembler.h"
#include "column_nudging.h"
#include "fluctuation_scaling.h"
#include "restart_consistency.h"

int main(int argc, char** argv) {
  MPI_Init( &argc , &argv );
  Kokkos::initialize();
  yakl::init();
  {
    bool const restart_check = custom_modules::restart_check_requested(argc,argv,"turbine_neutral_ensemble");
    std::string turbine_file      = "./inputs/NREL_5MW_126_RWT_amrwind.yaml";
    YAML::Node  node              = YAML::LoadFile(turbine_file);
    real        turbine_hubz      = node["hub_height"  ].as<real>();
    real        turbine_rad       = node["blade_radius"].as<real>();
    real        D                 = turbine_rad*2;

    // This holds all of the model's variables, dimension sizes, and options
    core::Coupler coupler_main;
    core::Coupler coupler_prec;

    coupler_main.set_option<std::string>("ensemble_stdout","ensemble" );
    coupler_main.set_option<std::string>("out_prefix"     ,"turbulent");

    // This holds all of the model's variables, dimension sizes, and options
    core::Ensembler ensembler;

    // Add wind dimension
    {
      auto func_nranks  = [=] (int ind) { return 1; };
      auto func_coupler = [=] (int ind, core::Coupler &coupler) {
        real wind = ind==0 ? 5 : 20;
        coupler.set_option<real>("hub_height_wind_mag",wind);
        real z0 = 0.0001;
        for (int iter=0; iter < 100; iter++) {
          real ustar = 0.4*wind/std::log(turbine_hubz/z0);
          z0 = 0.018*ustar*ustar/9.81;
        }
        coupler.set_option<real>("roughness",z0);
        ensembler.append_coupler_string(coupler,"ensemble_stdout",std::string("wind-")+std::to_string(wind));
        ensembler.append_coupler_string(coupler,"out_prefix"     ,std::string("wind-")+std::to_string(wind));
      };
      ensembler.register_dimension( 1 , func_nranks , func_coupler );
    }
    // coupler_main.set_option<real>("hub_height_wind_mag",11);

    int ntasks;
    MPI_Comm_size(MPI_COMM_WORLD,&ntasks);
    auto par_comm = ensembler.create_coupler_comm( coupler_main , ntasks , MPI_COMM_WORLD );
    coupler_main.set_parallel_comm( par_comm );

    auto orig_cout_buf = std::cout.rdbuf();
    auto orig_cerr_buf = std::cerr.rdbuf();
    std::ofstream ostr(coupler_main.get_option<std::string>("ensemble_stdout")+std::string(".out"));
    if (!restart_check) {
      std::cout.rdbuf(ostr.rdbuf());
      std::cerr.rdbuf(ostr.rdbuf());
    }

    // core::ParallelComm par_comm(MPI_COMM_WORLD);
    // coupler_main.set_option<real>("hub_height_wind_mag",12);

    real dx = 60;

    if (par_comm.valid()) {
      yakl::timer_start("main");

      if (coupler_main.is_mainproc()) std::cout << "Ensemble memeber using an initial hub wind speed of ["
                                                << coupler_main.get_option<real>("hub_height_wind_mag")
                                                << "] m/s" << std::endl;
      real        sim_time          = 30;
      real        xlen              = 30*D;
      real        ylen              = 10*D;
      real        zlen              = 800;
      int         nx_glob           = (int) std::round(xlen/dx);
      int         ny_glob           = (int) std::round(ylen/dx);
      int         nz                = (int) std::round(zlen/dx);
      real        dtphys_in         = 0.;  // Dycore determined time step size
      int         dyn_cycle         = 4;
      std::string init_data         = "ABL_neutral2";
      real        out_freq          = sim_time + 1;
      real        inform_freq       = 10;
      std::string out_prefix        = coupler_main.get_option<std::string>("out_prefix");
      std::string out_prefix_prec   = out_prefix+std::string("_precursor");
      std::string restart_file      = restart_check ? custom_modules::restart_check_filename(out_prefix) : "";
      std::string restart_file_prec = restart_check ? custom_modules::restart_check_filename(out_prefix_prec) : "";
      std::string snapshot_prefix = custom_modules::restart_check_snapshot_prefix(out_prefix);
      std::string snapshot_prefix_prec = custom_modules::restart_check_snapshot_prefix(out_prefix_prec);
      bool        run_main          = true;
      real        hub_wind          = coupler_main.get_option<real>("hub_height_wind_mag");
      coupler_main.set_option<std::string>( "init_data"                , init_data         );
      coupler_main.set_option<real       >( "out_freq"                 , out_freq          );
      coupler_main.set_option<std::string>( "restart_file"             , restart_file      );
      coupler_main.set_option<std::string>( "restart_file_precursor"   , restart_file_prec );
      coupler_main.set_option<real       >( "latitude"                 , 0.                );
      coupler_main.set_option<std::string>( "turbine_file"             , turbine_file      );
      coupler_main.set_option<real       >( "turbine_initial_yaw"      , 0                 );
      coupler_main.set_option<bool       >( "turbine_fixed_yaw"        , false             );
      coupler_main.set_option<bool       >( "turbine_orig_C_T"         , true              );
      coupler_main.set_option<real       >( "turbine_f_TKE"            , 0.25              );
      coupler_main.set_option<real       >( "cfl"                      , 0.6               );
      coupler_main.set_option<real       >( "dycore_max_wind"          , 50                );
      coupler_main.set_option<real       >( "dycore_cs"                , 100               );
      coupler_main.set_option<int        >( "dycore_max_cycles"        , dyn_cycle+1       );
      real z0       = coupler_main.get_option<real>("roughness");
      real u19_5    = hub_wind*std::log(19.5/z0)/std::log(turbine_hubz/z0);
      real omega_pm = 0.877*9.81/u19_5;
      real h_1_3    = 0.21*u19_5*u19_5/9.81;
      coupler_main.set_option<bool             >( "turbine_floating_motions"   , true     );
      coupler_main.set_option<real             >( "turbine_floating_sine_amp"  , h_1_3    );
      coupler_main.set_option<real             >( "turbine_floating_sine_freq" , omega_pm );
      coupler_main.set_option<std::vector<real>>( "turbine_x_locs"             , {6*D}    );
      coupler_main.set_option<std::vector<real>>( "turbine_y_locs"             , {ylen/2} );
      coupler_main.set_option<std::vector<bool>>( "turbine_apply_thrust"       , {true}   );

      if (coupler_main.is_mainproc()) std::cout << "z0:       " << z0       << "\n"
                                                << "uhub:     " << hub_wind << "\n"
                                                << "u19_5:    " << u19_5    << "\n"
                                                << "omega_pm: " << omega_pm << "\n"
                                                << "h_1_3:    " << h_1_3    << std::endl;

      coupler_main.init( par_comm ,
                         coupler_main.generate_levels_equal(nz,zlen) ,
                         ny_glob , nx_glob , ylen , xlen );


      // Classes that can work on multiple couplers without issue (no internal state)
      modules::LES_Closure                       les_closure;
      modules::Dynamics_Euler_Stratified  dycore;
      modules::SurfaceFlux                       sfc_flux;
      modules::Time_Averager                     time_averager;
      modules::WindmillActuators                 windmills;
      modules::ColumnNudger                      col_nudge_prec;
      modules::ColumnNudger                      col_nudge_main;

      // Run the initialization modules on coupler_main
      custom_modules::sc_init     ( coupler_main );

      /////////////////////////////////////////////////////////////////////////
      // Everything previous to this is now replicated in coupler_precursor
      // From here out, the will be treated separately
      coupler_main.clone_into(coupler_prec);
      /////////////////////////////////////////////////////////////////////////

      coupler_prec.set_option<bool>("dycore_is_precursor",true);
      coupler_prec.set_option<std::string>("bc_x1","periodic");
      coupler_prec.set_option<std::string>("bc_x2","periodic");
      coupler_prec.set_option<std::string>("bc_y1","periodic");
      coupler_prec.set_option<std::string>("bc_y2","periodic");
      coupler_prec.set_option<std::string>("bc_z1","wall_frictioned");
      coupler_prec.set_option<std::string>("bc_z2","wall_free_slip");

      coupler_main.set_option<std::string>("bc_x1","precursor");
      coupler_main.set_option<std::string>("bc_x2","precursor");
      coupler_main.set_option<std::string>("bc_y1","precursor");
      coupler_main.set_option<std::string>("bc_y2","precursor");
      coupler_main.set_option<std::string>("bc_z1","wall_frictioned");
      coupler_main.set_option<std::string>("bc_z2","wall_free_slip");

      les_closure  .init        ( coupler_main );
      dycore       .init        ( coupler_main );
      sfc_flux     .init        ( coupler_main );
      custom_modules::sc_perturb( coupler_main );
      windmills    .init        ( coupler_main );
      time_averager.init        ( coupler_main );

      les_closure  .init        ( coupler_prec );
      dycore       .init        ( coupler_prec );
      sfc_flux     .init        ( coupler_prec );
      custom_modules::sc_perturb( coupler_prec );
      time_averager.init        ( coupler_prec );

      // Get elapsed time (zero), and create counters for output and informing the user in stdout
      real etime = coupler_main.get_option<real>("elapsed_time");
      core::Counter output_counter( out_freq    , etime );
      core::Counter inform_counter( inform_freq , etime );
      bool restart_valid = true;
      std::map<std::string,std::string> const ignored_entries = {
        {"dycore_ghost_x1","transient precursor boundary buffer regenerated before use"},
        {"dycore_ghost_x2","transient precursor boundary buffer regenerated before use"},
        {"dycore_ghost_y1","transient precursor boundary buffer regenerated before use"},
        {"dycore_ghost_y2","transient precursor boundary buffer regenerated before use"}
      };

      // if restart, overwrite with restart data, and set the counters appropriately. Otherwise, write initial output
      if (restart_file != "" && restart_file != "null") {
        coupler_main.overwrite_with_restart();
        etime = coupler_main.get_option<real>("elapsed_time");
        output_counter = core::Counter( out_freq    , etime-((int)(etime/out_freq   ))*out_freq    );
        inform_counter = core::Counter( inform_freq , etime-((int)(etime/inform_freq))*inform_freq );
        restart_valid = custom_modules::compare_data_manager_snapshot(coupler_main,snapshot_prefix,out_prefix,
                                                                       ignored_entries) && restart_valid;
      } else {
        if (out_freq >= 0 && run_main) coupler_main.write_output_file( out_prefix );
      }

      // if restart, overwrite with restart data, and set the counters appropriately. Otherwise, write initial output
      if (restart_file_prec != "" && restart_file_prec != "null") {
        coupler_prec.set_option<std::string>("restart_file",restart_file_prec);
        coupler_prec.overwrite_with_restart();
        restart_valid = custom_modules::compare_data_manager_snapshot(coupler_prec,snapshot_prefix_prec,out_prefix_prec,
                                                                       ignored_entries) && restart_valid;
        if (!restart_check) {
          auto &dm_prec = coupler_prec.get_data_manager_readonly();
          auto &dm_main = coupler_main.get_data_manager_readwrite();
          dm_prec.get<real const,3>("density_dry").deep_copy_to(dm_main.get<real,3>("density_dry"));
          dm_prec.get<real const,3>("uvel"       ).deep_copy_to(dm_main.get<real,3>("uvel"       ));
          dm_prec.get<real const,3>("vvel"       ).deep_copy_to(dm_main.get<real,3>("vvel"       ));
          dm_prec.get<real const,3>("wvel"       ).deep_copy_to(dm_main.get<real,3>("wvel"       ));
          dm_prec.get<real const,3>("temperature").deep_copy_to(dm_main.get<real,3>("temperature"));
          dm_prec.get<real const,3>("TKE"        ).deep_copy_to(dm_main.get<real,3>("TKE"        ));
        }
      } else {
        if (out_freq >= 0) coupler_prec.write_output_file( out_prefix_prec );
      }
      if (!restart_valid) endrun("DataManager restart consistency test failed");

      // Begin main simulation loop over time steps
      real dt = dtphys_in;
      while (etime < sim_time) {
        // If dt <= 0, then set it to the dynamical core's max stable time step
        if (dtphys_in <= 0.) { dt = dycore.compute_time_step(coupler_main)*dyn_cycle; }
        // If we're about to go past the final time, then limit to time step to exactly hit the final time
        if (etime + dt > sim_time) { dt = sim_time - etime; }

        // Run modules
        using core::Coupler;
        using modules::uniform_pg_wind_forcing_height;
        using modules::uniform_pg_wind_forcing_specified;
        using modules::fluctuation_scaling;

        real pgu, pgv;
        {
          real h = turbine_hubz;
          real u = coupler_prec.get_option<real>("hub_height_wind_mag");
          real v = 0;

          coupler_prec.run_module( [&] (Coupler &c) { std::tie(pgu,pgv) = uniform_pg_wind_forcing_height(c,dt,h,u,v,10); } , "pg_forcing" );
          coupler_prec.run_module( [&] (Coupler &c) { dycore.time_step             (c,dt); } , "dycore"         );
          coupler_prec.run_module( [&] (Coupler &c) { sfc_flux.apply               (c,dt); } , "surface_fluxes" );
          coupler_prec.run_module( [&] (Coupler &c) { les_closure.apply            (c,dt); } , "les_closure"    );
          coupler_prec.run_module( [&] (Coupler &c) { time_averager.accumulate     (c,dt); } , "time_averager"  );
        }

        col_nudge_prec.set_column( coupler_prec , {"density_dry","temperature"} );
        col_nudge_main.column = col_nudge_prec.column;
        col_nudge_main.names  = col_nudge_prec.names;
        
        dycore.copy_precursor_ghost_cells( coupler_prec , coupler_main );

        if (run_main) {
          coupler_main.run_module( [&] (Coupler &c) { uniform_pg_wind_forcing_specified(c,dt,pgu,pgv); } , "pg_forcing" );
          coupler_main.run_module( [&] (Coupler &c) { col_nudge_main.nudge_to_column(c,dt,dt*100); } , "col_nudge"  );
          coupler_main.run_module( [&] (Coupler &c) { dycore.time_step              (c,dt); } , "dycore"            );
          coupler_main.run_module( [&] (Coupler &c) { sfc_flux.apply                (c,dt); } , "surface_fluxes"    );
          coupler_main.run_module( [&] (Coupler &c) { windmills.apply               (c,dt); } , "windmillactuators" );
          coupler_main.run_module( [&] (Coupler &c) { les_closure.apply             (c,dt); } , "les_closure"       );
          coupler_main.run_module( [&] (Coupler &c) { time_averager.accumulate      (c,dt); } , "time_averager"     );
        }

        // Update time step
        etime += dt; // Advance elapsed time
        coupler_main.set_option<real>("elapsed_time",etime);
        coupler_prec.set_option<real>("elapsed_time",etime);
        if (inform_freq >= 0. && inform_counter.update_and_check(dt)) {
          if (run_main) { if (coupler_main.is_mainproc()) std::cout << "MAIN: "; coupler_main.inform_user(); }
          if (coupler_main.is_mainproc()) std::cout << "PREC: "; coupler_prec.inform_user();
          inform_counter.reset();
        }
        if (out_freq    >= 0. && output_counter.update_and_check(dt)) {
          if (run_main) coupler_main.write_output_file( out_prefix , true );
          coupler_prec.write_output_file( out_prefix_prec , true );
          time_averager.reset(coupler_main);
          time_averager.reset(coupler_prec);
          output_counter.reset();
        }
      } // End main simulation loop
      if (!restart_check) {
        if (run_main) {
          coupler_main.write_output_file(out_prefix, true);
          custom_modules::write_data_manager_snapshot(coupler_main,snapshot_prefix);
          custom_modules::check_turbine_ensemble_solution(coupler_main, out_prefix, hub_wind, true);
        }
        coupler_prec.write_output_file(out_prefix_prec, true);
        custom_modules::write_data_manager_snapshot(coupler_prec,snapshot_prefix_prec);
        custom_modules::check_turbine_ensemble_solution(coupler_prec, out_prefix_prec, hub_wind, false);
      }

      yakl::timer_stop("main");
    } // if (par_comm.valid()) 

    std::cout.rdbuf(orig_cout_buf);
    std::cerr.rdbuf(orig_cerr_buf);
  }
  yakl::finalize();
  Kokkos::finalize();
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
}
