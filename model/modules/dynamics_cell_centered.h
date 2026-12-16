
#pragma once

#include "main_header.h"
#include "coupler.h"
#include "helpers/immersed_fields.h"
#include "MultipleFields.h"
#include "TransformMatrices.h"
#include "WenoLimiter.h"
#include <functional>
#include <sstream>
#include <vector>

namespace modules {

  // This class simplements an A-grid (collocated) cell-centered Finite-Volume method with an upwind Riemann
  // solver at cell edges, high-order-accurate reconstruction, Weighted Essentially Non-Oscillatory (WENO) limiting,
  // and Strong Stability Preserving Runge-Kutta time stepping.
  // The dycore prognoses full density, u-, v-, and w-momenta, and mass-weighted virtual potential temperature
  // This dynamical core supports immersed boundaries. Immersed
  // boundaries will have no-slip wall BC's, and surface fluxes are applied in a separate module to model friction
  // based on a prescribed roughness length with Monin-Obukhov thoery.

  struct Dynamics_Euler_Stratified {
    // Order of accuracy (numerical convergence rate for smooth flows) for the dynamical core
    #ifndef PORTURB_ORD
      int static constexpr ord = 9;
    #else
      int static constexpr ord = PORTURB_ORD;
    #endif
    static_assert(ord == 3 || ord == 5 || ord == 7 || ord == 9,
                  "dynamics_rk_simpler requires ord to be 3, 5, 7, or 9");
    int static constexpr hs  = (ord+1)/2; // Number of halo cells ("hs" == "halo size")
    int static constexpr num_state = 5;   // Number of state variables
    // IDs for the variables in the state vector
    int  static constexpr idR = 0;  // Density
    int  static constexpr idU = 1;  // u-momentum
    int  static constexpr idV = 2;  // v-momentum
    int  static constexpr idW = 3;  // w-momentum
    int  static constexpr idT = 4;  // Density * potential temperature

    typedef float FLOC; // Use single precision locally

    using FluxArray = yakl::Array<FLOC ****>;
    using FluxAdditionCallback = std::function<void(core::Coupler       &,
                                                     real4d        const &,
                                                     real4d        const &,
                                                     FluxArray     const &,
                                                     FluxArray     const &,
                                                     FluxArray     const &,
                                                     int                   ,
                                                     real                  ,
                                                     int                   ,
                                                     int                   )>;

    std::vector<FluxAdditionCallback> flux_addition_callbacks;

    void register_flux_addition_callback(FluxAdditionCallback const &callback) {
      flux_addition_callbacks.push_back(callback);
    }


    // Increase precursor ghost-cell storage when the current sub-cycle exceeds its capacity
    void ensure_dycore_max_cycles(core::Coupler &coupler, int icycle) const {
      auto max_cycles = coupler.get_option<int>("dycore_max_cycles");
      if (icycle < max_cycles) return;

      using yakl::SimpleBounds;
      auto &dm         = coupler.get_data_manager_readwrite();
      auto new_cycles  = icycle+1;
      auto num_stages  = coupler.get_option<int>("dycore_num_stages");
      auto num_tracers = coupler.get_num_tracers();
      auto nx          = coupler.get_nx();
      auto ny          = coupler.get_ny();
      auto nz          = coupler.get_nz();

      auto resize = [&](std::string const & name, std::vector<int> dims) {
        if (! dm.entry_exists(name)) return;
        auto old_arr    = dm.get_collapsed<FLOC const>(name);
        auto old_size   = old_arr.extent(0);
        auto cycle_size = old_size / max_cycles;
        yakl::Array<FLOC *,yakl::DeviceSpace> saved(name+"_saved",old_size);
        old_arr.deep_copy_to(saved);
        Kokkos::fence();
        dm.unregister_and_deallocate(name);
        dims.at(0) = new_cycles;
        dm.register_and_allocate<FLOC>(name,dims);
        auto new_arr = dm.get_collapsed<FLOC>(name);
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<1>(new_arr.extent(0)) , KOKKOS_LAMBDA (int i) {
          new_arr(i) = saved(i < old_size ? i : i % cycle_size);
        });
        Kokkos::fence();
      };

      resize("dycore_ghost_x1",{max_cycles,num_stages,num_state+num_tracers+1,nz,ny,hs});
      resize("dycore_ghost_x2",{max_cycles,num_stages,num_state+num_tracers+1,nz,ny,hs});
      resize("dycore_ghost_y1",{max_cycles,num_stages,num_state+num_tracers+1,nz,hs,nx});
      resize("dycore_ghost_y2",{max_cycles,num_stages,num_state+num_tracers+1,nz,hs,nx});
      coupler.set_option("dycore_max_cycles",new_cycles);
    }



    // Compute total mass of density and total mass of virtual potential temperature in the domain
    //  for verification purposes
    // coupler : Coupler instance
    // state   : State array from the dynamical core
    // Returns a tuple of summed density mass and virtual potential temperature mass
    std::tuple<real,real> compute_mass( core::Coupler & coupler , real4d const & state ) const {
      using yakl::SimpleBounds;
      auto nx = coupler.get_nx();
      auto ny = coupler.get_ny();
      auto nz = coupler.get_nz();
      auto dx = coupler.get_dx(); // grid spacing in x-direction
      auto dy = coupler.get_dy(); // grid spacing in y-direction
      auto dz = coupler.get_dz(); // 1D array of vertical cell grid spacing
      real3d r("r",nz,ny,nx); // Array for local mass
      real3d t("t",nz,ny,nx); // Array for local virtual potential temperature mass
      // Accumulate local mass
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j , int i) {
        r(k,j,i) = state(idR,k,j,i)*dx*dy*dz(k);
        t(k,j,i) = state(idT,k,j,i)*dx*dy*dz(k);
      });
      // Reduce the global mass across all MPI ranks
      real rmass = coupler.get_parallel_comm().all_reduce( yakl::intrinsics::sum(r) , MPI_SUM );
      real tmass = coupler.get_parallel_comm().all_reduce( yakl::intrinsics::sum(t) , MPI_SUM );
      return std::make_tuple(rmass,tmass);
    }



    // Compute the time step based on CFL condition using a global minimum over the domain with static wave speed
    real compute_time_step( core::Coupler const &coupler ) const {
      using yakl::intrinsics::minval;
      auto dx = coupler.get_dx();
      auto dy = coupler.get_dy();
      auto dz = coupler.get_dz();
      auto cs = coupler.get_option<real>( "dycore_cs" , 350 ); // Speed of sound in m/s
      real maxwave = cs + coupler.get_option<real>( "dycore_max_wind" , 100 ); // Max wave speed in m/s (cs+wind)
      real cfl = coupler.get_option<real>("cfl",0.60);         // CFL number
      // Return the maximum stable time step based on the minimum cell size in the domain, max wave speed, and CFL number
      return cfl * std::min( std::min( dx , dy ) , minval(dz) ) / maxwave;
    }
    // real compute_time_step( core::Coupler const &coupler ) const {
    //   using yakl::SimpleBounds;
    //   auto nx = coupler.get_nx();
    //   auto ny = coupler.get_ny();
    //   auto nz = coupler.get_nz();
    //   auto dx = coupler.get_dx();
    //   auto dy = coupler.get_dy();
    //   auto dz = coupler.get_dz();
    //   auto R_d = coupler.get_option<real>("R_d");
    //   auto gamma = coupler.get_option<real>("gamma_d");
    //   auto &dm = coupler.get_data_manager_readonly();
    //   auto rho_d = dm.get<real const,3>("density_dry");
    //   auto uvel  = dm.get<real const,3>("uvel"       );
    //   auto vvel  = dm.get<real const,3>("vvel"       );
    //   auto wvel  = dm.get<real const,3>("wvel"       );
    //   auto temp  = dm.get<real const,3>("temperature");
    //   real3d dt3d("dt3d",nz,ny,nx);
    //   real cfl = coupler.get_option<real>("cfl",0.15);
    //   real csconst = coupler.get_option<real>( "dycore_cs" , -1 );
    //   yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
    //     real r = rho_d(k,j,i);
    //     real u = uvel (k,j,i);
    //     real v = vvel (k,j,i);
    //     real w = wvel (k,j,i);
    //     real T = temp (k,j,i);
    //     real p = r*R_d*T;
    //     real cs = csconst < 0 ? std::sqrt(gamma*p/r) : csconst;
    //     real dtx = cfl*dx   /(std::abs(u)+cs);
    //     real dty = cfl*dy   /(std::abs(v)+cs);
    //     real dtz = cfl*dz(k)/(std::abs(w)+cs);
    //     dt3d(k,j,i) = std::min(std::min(dtx,dty),dtz);
    //   });
    //   real maxwave = yakl::intrinsics::minval(dt3d);
    //   return coupler.get_parallel_comm().all_reduce( maxwave , MPI_MIN );
    // }



    // Perform a time step
    // coupler : Coupler instance
    // dt_phys : Desired physical time step to advance the solution (may be sub-cycled internally for stability)
    // Advances the solution in the coupler's data manager state and tracer arrays by dt_phys
    // Uses sub-cycling with stable dynamical core time steps as needed
    void time_step(core::Coupler &coupler, real dt_phys) const {
      if (dt_phys <= 0) {
        endrun("ERROR: dynamics time_step requires dt_phys > 0");
      }
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("time_step");
      #endif
      using yakl::SimpleBounds;
      auto num_tracers = coupler.get_num_tracers(); // Total number of tracers
      auto nx          = coupler.get_nx(); // Number of cells in x-direction (excluding halos)
      auto ny          = coupler.get_ny(); // Number of cells in y-direction (excluding halos)
      auto nz          = coupler.get_nz(); // Number of cells in z-direction (excluding halos)
      auto &dm         = coupler.get_data_manager_readwrite(); // Get data manager for read/write access
      real4d state("state",num_state,nz,ny,nx); // State array for the dynamical core
      real4d tracers;
      if (num_tracers > 0) tracers = real4d("tracers",num_tracers,nz,ny,nx);
      convert_coupler_to_dynamics( coupler , state , tracers ); // Convert coupler data to dynamical core format
      real dt_dyn = compute_time_step( coupler );        // Compute maximum stable dynamical core time step
      int ncycles = (int) std::ceil( dt_phys / dt_dyn ); // Determine number of sub-cycles needed for stability
      dt_dyn = dt_phys / ncycles;                        // Make sure individual sub-step time steps are equal

      // auto mass1 = compute_mass( coupler , state );
      // Get the desired time stepper from the coupler options and perform the sub-cycled time stepping
      // Must pass the icycle number to the time stepper for proper ghost cell exchanges with precursor simulations
      auto time_stepper = coupler.get_option<std::string>("dycore_time_stepper","ssprk3");
      for (int icycle = 0; icycle < ncycles; icycle++) {
        ensure_dycore_max_cycles(coupler,icycle);
        if      (time_stepper == "linrk3") { time_step_rk3   (coupler,state,tracers,dt_dyn,icycle); }
        else if (time_stepper == "linrk4") { time_step_rk4   (coupler,state,tracers,dt_dyn,icycle); }
        else if (time_stepper == "ssprk3") { time_step_ssprk3(coupler,state,tracers,dt_dyn,icycle); }
        else                               { throw std::runtime_error(std::string("ERROR: Unknown time stepper: ") + time_stepper); }
      }
      // auto mass2 = compute_mass( coupler , state );
      // if (coupler.is_mainproc()) std::cout << "Mass change: "
      //                                      << (std::get<0>(mass2)-std::get<0>(mass1))/std::get<0>(mass1) << " , "
      //                                      << (std::get<1>(mass2)-std::get<1>(mass1))/std::get<1>(mass1) << std::endl;
      // Convert the dynamical core state and tracer arrays back to the coupler format
      convert_dynamics_to_coupler( coupler , state , tracers );
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("time_step");
      #endif
    }



    // Max CFL: 0.72
    // This CFL is smaller than normal because dimensions are split within each RK stage
    // This is the linearly third-order, non-linearly second-order quasi-Runge-Kutta method used by WRF
    // coupler : Coupler instance
    // state   : State array from the dynamical core
    // tracers : Tracer array from the dynamical core
    // dt_dyn  : Dynamical core time step to use for this sub-step
    // icycle  : Current sub-cycle index (from 0 to ncycles-1)
    // Advances the solution in state and tracers by dt_dyn using the linRK3 method
    // The icycle number is used for proper ghost cell exchanges between precursor and forced simulations
    void time_step_rk3( core::Coupler & coupler ,
                        real4d const  & state   ,
                        real4d const  & tracers ,
                        real            dt_dyn  ,
                        int             icycle  ) const {
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("time_step_rk_3_3");
      #endif
      using yakl::SimpleBounds;
      auto num_tracers = coupler.get_num_tracers(); // Total number of tracers
      auto nx          = coupler.get_nx();          // Number of cells in x-direction (excluding halos)
      auto ny          = coupler.get_ny();          // Number of cells in y-direction (excluding halos)
      auto nz          = coupler.get_nz();          // Number of cells in z-direction (excluding halos)
      auto &dm         = coupler.get_data_manager_readonly(); // Get data manager for read-only access
      auto tracer_positive = dm.get<bool const,1>("tracer_positive"); // Whether each tracer is positive definite
      // RK3 requires temporary arrays to hold intermediate state and tracers arrays
      real4d state_tmp("state_tmp",num_state,nz,ny,nx);
      real4d tracers_tmp;
      // To hold tendencies (time derivatives of state and tracers)
      real4d state_tend("state_tend",num_state,nz,ny,nx);
      real4d tracers_tend;
      if (num_tracers > 0) {
        tracers_tmp  = real4d("tracers_tmp" ,num_tracers,nz,ny,nx);
        tracers_tend = real4d("tracers_tend",num_tracers,nz,ny,nx);
      }

      // Set immersed boundaries in state and tracers to hydrostasis at rest
      enforce_immersed_boundaries( coupler , state , tracers );

      // Stage 1
      // Compute time derivatives of the state and tracers using a time steyp of dt/3
      compute_tendencies(coupler,state    ,state_tend,tracers    ,tracers_tend,dt_dyn/3,0,icycle);
      // Apply tendencies for the first stage for state and tracers
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state_tmp  (l,k,j,i) = state  (l,k,j,i) + dt_dyn/3 * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers_tmp(l,k,j,i) = tracers(l,k,j,i) + dt_dyn/3 * tracers_tend(l,k,j,i);
        }
      });
      enforce_immersed_boundaries( coupler , state_tmp , tracers_tmp );

      // Stage 2
      // Compute time derivatives of the state and tracers using a time step of dt/2
      compute_tendencies(coupler,state_tmp,state_tend,tracers_tmp,tracers_tend,dt_dyn/2,1,icycle);
      // Apply tendencies for the second stage for state and tracers
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state_tmp  (l,k,j,i) = state  (l,k,j,i) + dt_dyn/2 * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers_tmp(l,k,j,i) = tracers(l,k,j,i) + dt_dyn/2 * tracers_tend(l,k,j,i);
        }
      });
      enforce_immersed_boundaries( coupler , state_tmp , tracers_tmp );

      // Stage 3
      // Compute time derivatives of the state and tracers using a time step of dt/1
      compute_tendencies(coupler,state_tmp,state_tend,tracers_tmp,tracers_tend,dt_dyn/1,2,icycle);
      // Apply tendencies for the third stage for state and tracers
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state      (l,k,j,i) = state  (l,k,j,i) + dt_dyn/1 * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers    (l,k,j,i) = tracers(l,k,j,i) + dt_dyn/1 * tracers_tend(l,k,j,i);
          // Correct tracer values to be positive definite if needed
          if (tracer_positive(l))  tracers(l,k,j,i) = std::max( 0._fp , tracers(l,k,j,i) );
        }
      });

      // Set immersed boundaries in state and tracers to hydrostasis at rest
      enforce_immersed_boundaries( coupler , state , tracers );

      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("time_step_rk_3_3");
      #endif
    }



    // Max CFL: 0.99
    // This CFL is smaller than normal because dimensions are split within each RK stage
    // This is the linearly fourth-order, non-linearly second-order quasi-Runge-Kutta method used by WRF
    // coupler : Coupler instance
    // state   : State array from the dynamical core
    // tracers : Tracer array from the dynamical core
    // dt_dyn  : Dynamical core time step to use for this sub-step
    // icycle  : Current sub-cycle index (from 0 to ncycles-1)
    // Advances the solution in state and tracers by dt_dyn using the linRK3 method
    // The icycle number is used for proper ghost cell exchanges between precursor and forced simulations
    void time_step_rk4( core::Coupler & coupler ,
                        real4d const  & state   ,
                        real4d const  & tracers ,
                        real            dt_dyn  ,
                        int             icycle  ) const {
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("time_step_rk_3_3");
      #endif
      using yakl::SimpleBounds;
      auto num_tracers = coupler.get_num_tracers();           // Total number of tracers
      auto nx          = coupler.get_nx();                    // Number of cells in x-direction (excluding halos)
      auto ny          = coupler.get_ny();                    // Number of cells in y-direction (excluding halos)
      auto nz          = coupler.get_nz();                    // Number of cells in z-direction (excluding halos)
      auto &dm         = coupler.get_data_manager_readonly(); // Get data manager for read-only access
      auto tracer_positive = dm.get<bool const,1>("tracer_positive"); // Whether each tracer is positive definite
      // SSPRK3 requires temporary arrays to hold intermediate state and tracers arrays
      real4d state_tmp("state_tmp",num_state,nz,ny,nx);
      real4d tracers_tmp;
      // To hold tendencies (time derivatives of state and tracers)
      real4d state_tend("state_tend",num_state,nz,ny,nx);
      real4d tracers_tend;
      if (num_tracers > 0) {
        tracers_tmp  = real4d("tracers_tmp" ,num_tracers,nz,ny,nx);
        tracers_tend = real4d("tracers_tend",num_tracers,nz,ny,nx);
      }

      // Set immersed boundaries in state and tracers to hydrostasis at rest
      enforce_immersed_boundaries( coupler , state , tracers );

      // Stage 1
      // Compute time derivatives of the state and tracers using a time steyp of dt/4
      compute_tendencies(coupler,state    ,state_tend,tracers    ,tracers_tend,dt_dyn/4,0,icycle);
      // Apply tendencies for the first stage for state and tracers
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state_tmp  (l,k,j,i) = state  (l,k,j,i) + dt_dyn/4 * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers_tmp(l,k,j,i) = tracers(l,k,j,i) + dt_dyn/4 * tracers_tend(l,k,j,i);
        }
      });
      enforce_immersed_boundaries( coupler , state_tmp , tracers_tmp );

      // Stage 2
      // Compute time derivatives of the state and tracers using a time step of dt/3
      compute_tendencies(coupler,state_tmp,state_tend,tracers_tmp,tracers_tend,dt_dyn/3,1,icycle);
      // Apply tendencies for the second stage for state and tracers
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state_tmp  (l,k,j,i) = state  (l,k,j,i) + dt_dyn/3 * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers_tmp(l,k,j,i) = tracers(l,k,j,i) + dt_dyn/3 * tracers_tend(l,k,j,i);
        }
      });
      enforce_immersed_boundaries( coupler , state_tmp , tracers_tmp );

      // Stage 3
      // Compute time derivatives of the state and tracers using a time step of dt/2
      compute_tendencies(coupler,state_tmp,state_tend,tracers_tmp,tracers_tend,dt_dyn/2,2,icycle);
      // Apply tendencies for the third stage for state and tracers
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state_tmp  (l,k,j,i) = state  (l,k,j,i) + dt_dyn/2 * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers_tmp(l,k,j,i) = tracers(l,k,j,i) + dt_dyn/2 * tracers_tend(l,k,j,i);
        }
      });
      enforce_immersed_boundaries( coupler , state_tmp , tracers_tmp );

      // Stage 4
      // Compute time derivatives of the state and tracers using a time step of dt/1
      compute_tendencies(coupler,state_tmp,state_tend,tracers_tmp,tracers_tend,dt_dyn/1,3,icycle);
      // Apply tendencies for the fourth stage for state and tracers
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state      (l,k,j,i) = state  (l,k,j,i) + dt_dyn/1 * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers    (l,k,j,i) = tracers(l,k,j,i) + dt_dyn/1 * tracers_tend(l,k,j,i);
          // Correct tracer values to be positive definite if needed
          if (tracer_positive(l))  tracers(l,k,j,i) = std::max( 0._fp , tracers(l,k,j,i) );
        }
      });

      // Set immersed boundaries in state and tracers to hydrostasis at rest
      enforce_immersed_boundaries( coupler , state , tracers );

      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("time_step_rk_3_3");
      #endif
    }



    // Max CFL: 0.72
    // This CFL is smaller than normal because dimensions are split within each RK stage
    // This is the optimal three-stage third-order Strong Stability Preserving Runge-Kutta method
    // coupler : Coupler instance
    // state   : State array from the dynamical core
    // tracers : Tracer array from the dynamical core
    // dt_dyn  : Dynamical core time step to use for this sub-step
    // icycle  : Current sub-cycle index (from 0 to ncycles-1)
    // Advances the solution in state and tracers by dt_dyn using the linRK3 method
    // The icycle number is used for proper ghost cell exchanges between precursor and forced simulations
    void time_step_ssprk3( core::Coupler & coupler ,
                           real4d const  & state   ,
                           real4d const  & tracers ,
                           real            dt_dyn  ,
                           int             icycle  ) const {
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("time_step_rk_3_3");
      #endif
      using yakl::SimpleBounds;
      auto num_tracers = coupler.get_num_tracers();            // Total number of tracers
      auto nx          = coupler.get_nx();                     // Number of cells in x-direction (excluding halos)
      auto ny          = coupler.get_ny();                     // Number of cells in y-direction (excluding halos)
      auto nz          = coupler.get_nz();                     // Number of cells in z-direction (excluding halos)
      auto &dm         = coupler.get_data_manager_readonly();  // Get data manager for read-only access
      auto tracer_positive = dm.get<bool const,1>("tracer_positive"); // Whether each tracer is positive definite
      // SSPRK3 requires temporary arrays to hold intermediate state and tracers arrays
      real4d state_tmp("state_tmp",num_state,nz,ny,nx);
      real4d tracers_tmp;
      // To hold tendencies (time derivatives of state and tracers)
      real4d state_tend("state_tend",num_state,nz,ny,nx);
      real4d tracers_tend;
      if (num_tracers > 0) {
        tracers_tmp  = real4d("tracers_tmp" ,num_tracers,nz,ny,nx);
        tracers_tend = real4d("tracers_tend",num_tracers,nz,ny,nx);
      }

      // Set immersed boundaries in state and tracers to hydrostasis at rest
      enforce_immersed_boundaries( coupler , state , tracers );

      // Stage 1
      // Compute time derivatives of the state and tracers using a time steyp of dt
      compute_tendencies(coupler,state,state_tend,tracers,tracers_tend,dt_dyn,0,icycle);
      // Apply tendencies for the first stage for state and tracers
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                                        KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state_tmp  (l,k,j,i) = state  (l,k,j,i) + dt_dyn * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers_tmp(l,k,j,i) = tracers(l,k,j,i) + dt_dyn * tracers_tend(l,k,j,i);
        }
      });
      enforce_immersed_boundaries( coupler , state_tmp , tracers_tmp );

      // Stage 2
      // Compute time derivatives of the state and tracers using a time step of dt/4
      compute_tendencies(coupler,state_tmp,state_tend,tracers_tmp,tracers_tend,dt_dyn/4.,1,icycle);
      // Apply tendencies for the second stage for state and tracers
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                                        KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state_tmp  (l,k,j,i) = (3._fp/4._fp) * state      (l,k,j,i) + 
                                 (1._fp/4._fp) * state_tmp  (l,k,j,i) +
                                 (1._fp/4._fp) * dt_dyn * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers_tmp(l,k,j,i) = (3._fp/4._fp) * tracers    (l,k,j,i) + 
                                 (1._fp/4._fp) * tracers_tmp(l,k,j,i) +
                                 (1._fp/4._fp) * dt_dyn * tracers_tend(l,k,j,i);
        }
      });
      enforce_immersed_boundaries( coupler , state_tmp , tracers_tmp );

      // Stage 3
      // Compute time derivatives of the state and tracers using a time step of dt*2/3
      compute_tendencies(coupler,state_tmp,state_tend,tracers_tmp,tracers_tend,dt_dyn*2./3.,2,icycle);
      // Apply tendencies for the third stage for state and tracers
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers,nz,ny,nx) ,
                                                        KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          state  (l,k,j,i) = (1._fp/3._fp) * state      (l,k,j,i) +
                             (2._fp/3._fp) * state_tmp  (l,k,j,i) +
                             (2._fp/3._fp) * dt_dyn * state_tend  (l,k,j,i);
        } else {
          l -= num_state;
          tracers(l,k,j,i) = (1._fp/3._fp) * tracers    (l,k,j,i) +
                             (2._fp/3._fp) * tracers_tmp(l,k,j,i) +
                             (2._fp/3._fp) * dt_dyn * tracers_tend(l,k,j,i);
          // Ensure positive tracers stay positive
          if (tracer_positive(l))  tracers(l,k,j,i) = std::max( 0._fp , tracers(l,k,j,i) );
        }
      });

      // Set immersed boundaries in state and tracers to hydrostasis at rest
      enforce_immersed_boundaries( coupler , state , tracers );

      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("time_step_rk_3_3");
      #endif
    }



    // Enforce immersed boundary conditions by relaxing variables toward hydrostasis at rest
    // coupler : Coupler instance
    // state   : State array from the dynamical core
    // tracers : Tracer array from the dynamical core
    void enforce_immersed_boundaries( core::Coupler       & coupler ,
                                      real4d        const & state   ,
                                      real4d        const & tracers ) const {
      using ImmersedMaskType = core::Coupler::ImmersedMaskType;
      using ImmersedMask = core::Coupler::ImmersedMask;
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("enforce_immersed_boundaries");
      #endif
      using yakl::SimpleBounds;
      auto num_tracers     = coupler.get_num_tracers();                    // Total number of tracers
      auto nx              = coupler.get_nx();                             // Number of cells in x-direction (excluding halos)
      auto ny              = coupler.get_ny();                             // Number of cells in y-direction (excluding halos)
      auto nz              = coupler.get_nz();                             // Number of cells in z-direction (excluding halos)
      auto &dm             = coupler.get_data_manager_readonly();          // Get data manager for read-only access
      auto hy_dens_cells   = dm.get<real const,1>("hy_dens_cells" );       // Hydrostatic density
      auto hy_theta_cells  = dm.get<real const,1>("hy_theta_cells");       // Hydrostatic potential temperature
      auto immersed_mask   = dm.get<ImmersedMaskType const,3>("dycore_immersed_mask_halos");
      auto tracer_positive = dm.get<bool const,1>("tracer_positive");      // Whether each tracer is positive definite

      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        real mult = ImmersedMask{immersed_mask(hs+k,hs+j,hs+i)}.all() ? 1 : 0;
        // TODO: Find a way to calculate drag in here
        // Density
        {
          auto &var = state(idR,k,j,i);
          real  target = hy_dens_cells(hs+k);
          var = var + (target - var)*mult;
        }
        // u-momentum
        {
          auto &var = state(idU,k,j,i);
          real  target = 0;
          var = var + (target - var)*mult;
        }
        // v-momentum
        {
          auto &var = state(idV,k,j,i);
          real  target = 0;
          var = var + (target - var)*mult;
        }
        // w-momentum
        {
          auto &var = state(idW,k,j,i);
          real  target = 0;
          var = var + (target - var)*mult;
        }
        // density*theta
        {
          auto &var = state(idT,k,j,i);
          real  target = hy_dens_cells(hs+k)*hy_theta_cells(hs+k);
          var = var + (target - var)*mult;
        }
        // Tracers
        for (int tr=0; tr < num_tracers; tr++) {
          auto &var = tracers(tr,k,j,i);
          real  target = 0;
          var = var + (target - var)*mult;
          if (tracer_positive(tr))  var = std::max( 0._fp , var ); // Keep positive tracers positive
        }
      });
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("enforce_immersed_boundaries");
      #endif
    }



    // Once you encounter an immersed boundary, set zero derivative boundary conditions from there out in that direction
    // stencil  : Stencil array to modify
    // immersed : Boolean array indicating which points are immersed
    template <class FP, int ORD>
    KOKKOS_INLINE_FUNCTION static void modify_stencil_immersed_der0( SArray<FP  ,ORD>       & stencil  ,
                                                                     SArray<bool,ORD> const & immersed ) {
      int constexpr hs = (ORD-1)/2; // Halo size
      // Don't modify the stencils of immersed cells
      if (! immersed(hs)) {
        // Move out from the center of the stencil. once you encounter a boundary, enforce zero derivative,
        //     which is essentially replication of the last in-domain value
        for (int i2=hs+1; i2<ORD; i2++) {
          if (immersed(i2)) { for (int i3=i2; i3<ORD; i3++) { stencil(i3) = stencil(i2-1); }; break; }
        }
        for (int i2=hs-1; i2>=0 ; i2--) {
          if (immersed(i2)) { for (int i3=i2; i3>=0 ; i3--) { stencil(i3) = stencil(i2+1); }; break; }
        }
      }
    }



    template <class FP, int ORD>
    KOKKOS_INLINE_FUNCTION static void mod_sten_imm_der0_x( SArray<FP                             ,ORD>       & s   , // stencil
                                                            SArray<core::Coupler::ImmersedMaskType,ORD> const & imm ) {
      using ImmersedMask = core::Coupler::ImmersedMask;
      int constexpr hs = (ORD-1)/2; // Halo size
      int constexpr NS = core::Coupler::immersed_subcells;
      // Early return for fully fluid stencils
      bool any_imm = ImmersedMask{imm(0)}.any();
      for (int i=1; i<ORD; i++) { any_imm |= ImmersedMask{imm(i)}.any(); }
      if (!any_imm) return;
      SArray<FP,ORD> snew;
      snew = 0;
      snew(hs) = s(hs)*NS*NS; // Initialize the central cell with its original value
      for (int kk=0; kk<NS; kk++) {
        for (int jj=0; jj<NS; jj++) {
          // Right going ray
          bool imm_hit = ImmersedMask{imm(hs)}.get(kk,jj,NS-1);
          int  fluid_cell = hs; // Index of the last physical fluid cell
          for (int i=hs+1; i<ORD; i++) {
            if (! imm_hit) {
              bool loc_hit_0 = ImmersedMask{imm(i)}.get(kk,jj,0);
              bool loc_hit = loc_hit_0;
              for (int ii=1; ii<NS; ii++) { loc_hit |= ImmersedMask{imm(i)}.get(kk,jj,ii); }
              imm_hit = loc_hit;
              fluid_cell = loc_hit_0 ? i-1 : i;
            }
            snew(i) += s(imm_hit ? fluid_cell : i);
          }
          // Left going ray
          imm_hit = ImmersedMask{imm(hs)}.get(kk,jj,0);
          fluid_cell = hs; // Index of the last physical fluid cell
          for (int i=hs-1; i>=0; i--) {
            if (! imm_hit) {
              bool loc_hit_0 = ImmersedMask{imm(i)}.get(kk,jj,NS-1);
              bool loc_hit = loc_hit_0;
              for (int ii=NS-2; ii>=0; ii--) { loc_hit |= ImmersedMask{imm(i)}.get(kk,jj,ii); }
              imm_hit = loc_hit;
              fluid_cell = loc_hit_0 ? i+1 : i;
            }
            snew(i) += s(imm_hit ? fluid_cell : i);
          }
        }
      }
      FP r_ns_ns = static_cast<FP>(1)/static_cast<FP>(NS*NS);
      for (int i=0; i < ORD; i++) { s(i) = snew(i)*r_ns_ns; }
    }



    template <class FP, int ORD>
    KOKKOS_INLINE_FUNCTION static void mod_sten_imm_der0_x( SArray<FP,ORD> & s,
                                                            SArray<core::Coupler::ImmersedMaskType,ORD> const & imm ) {
      using ImmersedMask = core::Coupler::ImmersedMask;
      int constexpr hs = (ORD-1)/2;
      int constexpr NS = core::Coupler::immersed_subcells;
      // Early return for fully fluid stencils
      bool any_imm = ImmersedMask{imm(0)}.any();
      for (int i=1; i<ORD; i++) { any_imm |= ImmersedMask{imm(i)}.any(); }
      if (!any_imm) return;
      SArray<FP,ORD> snew;
      snew = 0;
      snew(hs) = s(hs)*NS*NS;
      for (int kk=0; kk<NS; kk++) {
        for (int jj=0; jj<NS; jj++) {
          // Positive x-going ray
          bool imm_hit = ImmersedMask{imm(hs)}.get(kk,jj,NS-1);
          FP held = s(hs);
          for (int i=hs+1; i<ORD; i++) {
            bool loc_hit_0 = ImmersedMask{imm(i)}.get(kk,jj,0);
            bool loc_hit = loc_hit_0;
            for (int ii=1; ii<NS; ii++) { loc_hit |= ImmersedMask{imm(i)}.get(kk,jj,ii); }
            bool new_hit = (!imm_hit) && loc_hit;
            FP candidate = loc_hit_0 ? s(i-1) : s(i);
            held = new_hit ? candidate : held;
            imm_hit |= loc_hit;
            snew(i) += imm_hit ? held : s(i);
          }
          // Negative x-going ray
          imm_hit = ImmersedMask{imm(hs)}.get(kk,jj,0);
          held = s(hs);
          for (int i=hs-1; i>=0; i--) {
            bool loc_hit_0 = ImmersedMask{imm(i)}.get(kk,jj,NS-1);
            bool loc_hit = loc_hit_0;
            for (int ii=NS-2; ii>=0; ii--) { loc_hit |= ImmersedMask{imm(i)}.get(kk,jj,ii); }
            bool new_hit = (!imm_hit) && loc_hit;
            FP candidate = loc_hit_0 ? s(i+1) : s(i);
            held = new_hit ? candidate : held;
            imm_hit |= loc_hit;
            snew(i) += imm_hit ? held : s(i);
          }
        }
      }
      FP r_ns_ns = FP(1)/FP(NS*NS);
      for (int i=0; i<ORD; i++) { s(i) = snew(i)*r_ns_ns; }
    }



    template <class FP, int ORD>
    KOKKOS_INLINE_FUNCTION static void mod_sten_imm_der0_y( SArray<FP,ORD> & s,
                                                            SArray<core::Coupler::ImmersedMaskType,ORD> const & imm ) {
      using ImmersedMask = core::Coupler::ImmersedMask;
      int constexpr hs = (ORD-1)/2;
      int constexpr NS = core::Coupler::immersed_subcells;
      // Early return for fully fluid stencils
      bool any_imm = ImmersedMask{imm(0)}.any();
      for (int j=1; j<ORD; j++) { any_imm |= ImmersedMask{imm(j)}.any(); }
      if (!any_imm) return;
      SArray<FP,ORD> snew;
      snew = 0;
      snew(hs) = s(hs)*NS*NS;
      for (int kk=0; kk<NS; kk++) {
        for (int ii=0; ii<NS; ii++) {
          // Positive y-going ray
          bool imm_hit = ImmersedMask{imm(hs)}.get(kk,NS-1,ii);
          FP held = s(hs);
          for (int j=hs+1; j<ORD; j++) {
            bool loc_hit_0 = ImmersedMask{imm(j)}.get(kk,0,ii);
            bool loc_hit = loc_hit_0;
            for (int jj=1; jj<NS; jj++) { loc_hit |= ImmersedMask{imm(j)}.get(kk,jj,ii); }
            bool new_hit = (!imm_hit) && loc_hit;
            FP candidate = loc_hit_0 ? s(j-1) : s(j);
            held = new_hit ? candidate : held;
            imm_hit |= loc_hit;
            snew(j) += imm_hit ? held : s(j);
          }
          // Negative y-going ray
          imm_hit = ImmersedMask{imm(hs)}.get(kk,0,ii);
          held = s(hs);
          for (int j=hs-1; j>=0; j--) {
            bool loc_hit_0 = ImmersedMask{imm(j)}.get(kk,NS-1,ii);
            bool loc_hit = loc_hit_0;
            for (int jj=NS-2; jj>=0; jj--) { loc_hit |= ImmersedMask{imm(j)}.get(kk,jj,ii); }
            bool new_hit = (!imm_hit) && loc_hit;
            FP candidate = loc_hit_0 ? s(j+1) : s(j);
            held = new_hit ? candidate : held;
            imm_hit |= loc_hit;
            snew(j) += imm_hit ? held : s(j);
          }
        }
      }
      FP r_ns_ns = FP(1)/FP(NS*NS);
      for (int j=0; j<ORD; j++) { s(j) = snew(j)*r_ns_ns; }
    }



    template <class FP, int ORD>
    KOKKOS_INLINE_FUNCTION static void mod_sten_imm_der0_z( SArray<FP,ORD> & s,
                                                            SArray<core::Coupler::ImmersedMaskType,ORD> const & imm ) {
      using ImmersedMask = core::Coupler::ImmersedMask;
      int constexpr hs = (ORD-1)/2;
      int constexpr NS = core::Coupler::immersed_subcells;
      // Early return for fully fluid stencils
      bool any_imm = ImmersedMask{imm(0)}.any();
      for (int k=1; k<ORD; k++) { any_imm |= ImmersedMask{imm(k)}.any(); }
      if (!any_imm) return;
      SArray<FP,ORD> snew;
      snew = 0;
      snew(hs) = s(hs)*NS*NS;
      for (int jj=0; jj<NS; jj++) {
        for (int ii=0; ii<NS; ii++) {
          // Positive z-going ray
          bool imm_hit = ImmersedMask{imm(hs)}.get(NS-1,jj,ii);
          FP held = s(hs);
          for (int k=hs+1; k<ORD; k++) {
            bool loc_hit_0 = ImmersedMask{imm(k)}.get(0,jj,ii);
            bool loc_hit = loc_hit_0;
            for (int kk=1; kk<NS; kk++) { loc_hit |= ImmersedMask{imm(k)}.get(kk,jj,ii); }
            bool new_hit = (!imm_hit) && loc_hit;
            FP candidate = loc_hit_0 ? s(k-1) : s(k);
            held = new_hit ? candidate : held;
            imm_hit |= loc_hit;
            snew(k) += imm_hit ? held : s(k);
          }
          // Negative z-going ray
          imm_hit = ImmersedMask{imm(hs)}.get(0,jj,ii);
          held = s(hs);
          for (int k=hs-1; k>=0; k--) {
            bool loc_hit_0 = ImmersedMask{imm(k)}.get(NS-1,jj,ii);
            bool loc_hit = loc_hit_0;
            for (int kk=NS-2; kk>=0; kk--) { loc_hit |= ImmersedMask{imm(k)}.get(kk,jj,ii); }
            bool new_hit = (!imm_hit) && loc_hit;
            FP candidate = loc_hit_0 ? s(k+1) : s(k);
            held = new_hit ? candidate : held;
            imm_hit |= loc_hit;
            snew(k) += imm_hit ? held : s(k);
          }
        }
      }
      FP r_ns_ns = FP(1)/FP(NS*NS);
      for (int k=0; k<ORD; k++) { s(k) = snew(k)*r_ns_ns; }
    }



    template <class FP, int ORD>
    KOKKOS_INLINE_FUNCTION static void mod_sten_imm_val0_x( SArray<FP,ORD> & s ,
                                                            SArray<core::Coupler::ImmersedMaskType,ORD> const & imm ) {
      using ImmersedMask = core::Coupler::ImmersedMask;
      int constexpr hs = (ORD-1)/2;
      int constexpr NS = core::Coupler::immersed_subcells;
      // Early return for fully fluid stencils
      bool any_imm = ImmersedMask{imm(0)}.any();
      for (int i=1; i<ORD; i++) { any_imm |= ImmersedMask{imm(i)}.any(); }
      if (!any_imm) return;
      SArray<int,ORD> visible_count;
      visible_count = 0;
      for (int kk=0; kk<NS; kk++) {
        for (int jj=0; jj<NS; jj++) {
          // Positive x-going ray
          bool imm_hit = ImmersedMask{imm(hs)}.get(kk,jj,NS-1);
          for (int i=hs+1; i<ORD; i++) {
            for (int ii=0; ii<NS; ii++) {
              imm_hit |= ImmersedMask{imm(i)}.get(kk,jj,ii);
              visible_count(i) += static_cast<int>(!imm_hit);
            }
          }
          // Negative x-going ray
          imm_hit = ImmersedMask{imm(hs)}.get(kk,jj,0);
          for (int i=hs-1; i>=0; i--) {
            for (int ii=NS-1; ii>=0; ii--) {
              imm_hit |= ImmersedMask{imm(i)}.get(kk,jj,ii);
              visible_count(i) += static_cast<int>(!imm_hit);
            }
          }
        }
      }
      FP constexpr inv_NS3 = FP(1)/FP(NS*NS*NS);
      for (int i=0; i<ORD; i++) {
        s(i) *= (i==hs) ? FP(1)-ImmersedMask{imm(i)}.fraction<FP>() : static_cast<FP>(visible_count(i))*inv_NS3;
      }
    }



    template <class FP, int ORD>
    KOKKOS_INLINE_FUNCTION static void mod_sten_imm_val0_y( SArray<FP,ORD> & s ,
                                                            SArray<core::Coupler::ImmersedMaskType,ORD> const & imm ) {
      using ImmersedMask = core::Coupler::ImmersedMask;
      int constexpr hs = (ORD-1)/2;
      int constexpr NS = core::Coupler::immersed_subcells;
      // Early return if nothing's immersed
      bool any_imm = ImmersedMask{imm(0)}.any();
      for (int j=1; j<ORD; j++) { any_imm |= ImmersedMask{imm(j)}.any(); }
      if (!any_imm) return;
      SArray<int,ORD> visible_count;
      visible_count = 0;
      for (int kk=0; kk<NS; kk++) {
        for (int ii=0; ii<NS; ii++) {
          // Positive y-going ray
          bool imm_hit = ImmersedMask{imm(hs)}.get(kk,NS-1,ii);
          for (int j=hs+1; j<ORD; j++) {
            for (int jj=0; jj<NS; jj++) {
              imm_hit |= ImmersedMask{imm(j)}.get(kk,jj,ii);
              visible_count(j) += static_cast<int>(!imm_hit);
            }
          }
          // Negative y-going ray
          imm_hit = ImmersedMask{imm(hs)}.get(kk,0,ii);
          for (int j=hs-1; j>=0; j--) {
            for (int jj=NS-1; jj>=0; jj--) {
              imm_hit |= ImmersedMask{imm(j)}.get(kk,jj,ii);
              visible_count(j) += static_cast<int>(!imm_hit);
            }
          }
        }
      }
      FP constexpr inv_NS3 = FP(1)/FP(NS*NS*NS);
      for (int j=0; j<ORD; j++) {
        s(j) *= (j==hs) ? FP(1)-ImmersedMask{imm(j)}.fraction<FP>() : static_cast<FP>(visible_count(j))*inv_NS3;
      }
    }



    template <class FP, int ORD>
    KOKKOS_INLINE_FUNCTION static void mod_sten_imm_val0_z( SArray<FP,ORD> & s ,
                                                            SArray<core::Coupler::ImmersedMaskType,ORD> const & imm ) {
      using ImmersedMask = core::Coupler::ImmersedMask;
      int constexpr hs = (ORD-1)/2;
      int constexpr NS = core::Coupler::immersed_subcells;
      // Early return if nothing's immersed
      bool any_imm = ImmersedMask{imm(0)}.any();
      for (int k=1; k<ORD; k++) { any_imm |= ImmersedMask{imm(k)}.any(); }
      if (!any_imm) return;
      SArray<int,ORD> visible_count;
      visible_count = 0;
      for (int jj=0; jj<NS; jj++) {
        for (int ii=0; ii<NS; ii++) {
          // Positive z-going ray
          bool imm_hit = ImmersedMask{imm(hs)}.get(NS-1,jj,ii);
          for (int k=hs+1; k<ORD; k++) {
            for (int kk=0; kk<NS; kk++) {
              imm_hit |= ImmersedMask{imm(k)}.get(kk,jj,ii);
              visible_count(k) += static_cast<int>(!imm_hit);
            }
          }
          // Negative z-going ray
          imm_hit = ImmersedMask{imm(hs)}.get(0,jj,ii);
          for (int k=hs-1; k>=0; k--) {
            for (int kk=NS-1; kk>=0; kk--) {
              imm_hit |= ImmersedMask{imm(k)}.get(kk,jj,ii);
              visible_count(k) += static_cast<int>(!imm_hit);
            }
          }
        }
      }
      FP constexpr inv_NS3 = FP(1)/FP(NS*NS*NS);
      for (int k=0; k<ORD; k++) {
        s(k) *= (k==hs) ? FP(1)-ImmersedMask{imm(k)}.fraction<FP>() : static_cast<FP>(visible_count(k))*inv_NS3;
      }
    }



    int static constexpr idP = 5; // Index of pressure in total array of num_state+1+num_tracers in compute_tendencies

    // Compute the tendencies (time derivatives) of the state and tracer variables
    // coupler      : Coupler instance
    // state        : State array from the dynamical core
    // state_tend   : Output array for time derivatives of the state
    // tracers      : Tracer array from the dynamical core
    // tracers_tend : Output array for time derivatives of the tracers
    // dt           : Time step to use for this tendency calculation
    // istage       : Current RK stage index
    // icycle       : Current sub-cycle index (from 0 to ncycles-1)
    // This function fills in state_tend and tracers_tend based on the current state and tracers
    // The istage and icycle numbers are used for proper ghost cell exchanges between precursor and forced simulations
    // The dt value is provided in case any time-dependent terms are needed (e.g., for time filtering)
    void compute_tendencies( core::Coupler       & coupler      ,
                             real4d        const & state        ,
                             real4d        const & state_tend   ,
                             real4d        const & tracers      ,
                             real4d        const & tracers_tend ,
                             real                  dt           ,
                             int                   istage       ,
                             int                   icycle       ) const {
      using ImmersedMaskType = core::Coupler::ImmersedMaskType;
      using ImmersedMask = core::Coupler::ImmersedMask;
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("compute_tendencies");
      #endif
      using yakl::SimpleBounds;
      auto nx                = coupler.get_nx();           // Number of cells in x-direction (excluding halos)
      auto ny                = coupler.get_ny();           // Number of cells in y-direction (excluding halos)
      auto nz                = coupler.get_nz();           // Number of cells in z-direction (excluding halos)
      auto dx                = coupler.get_dx();           // Grid spacing in x-direction
      auto dy                = coupler.get_dy();           // Grid spacing in y-direction
      auto dz                = coupler.get_dz();           // Grid spacing in z-direction
      auto px                = coupler.get_px();           // Grid spacing in x-direction
      auto py                = coupler.get_py();           // Grid spacing in y-direction
      auto nproc_x           = coupler.get_nproc_x();      // Grid spacing in x-direction
      auto nproc_y           = coupler.get_nproc_y();      // Grid spacing in y-direction
      auto num_tracers       = coupler.get_num_tracers();  // Total number of tracers
      auto enable_gravity    = coupler.get_option<bool>("enable_gravity",true); // Whether to enable gravity
      auto C0                = coupler.get_option<real>("C0"     );    // pressure = C0*pow(rho*theta,gamma)
      auto grav              = coupler.get_option<real>("grav"   );    // Gravity
      auto gamma             = coupler.get_option<real>("gamma_d");    // cp_dry / cv_dry (about 1.4)
      auto latitude          = coupler.get_option<real>("latitude",0); // For coriolis
      auto &dm               = coupler.get_data_manager_readonly();    // Grab read-only data manager
      auto immersed_mask     = dm.get<ImmersedMaskType const,3>("dycore_immersed_mask_halos");
      auto immersed_dist     = dm.get<real const,3>("dycore_immersed_distance"); // Distance to the nearest immersed cell
      auto hy_dens_cells     = dm.get<real const,1>("hy_dens_cells"        ); // Hydrostatic density in cells with halos
      auto hy_theta_cells    = dm.get<real const,1>("hy_theta_cells"       ); // Hydrostatic potential temperature in cells with halos
      auto hy_theta_edges    = dm.get<real const,1>("hy_theta_edges"       ); // Hydrostatic potential temperature at edges (no halos)
      auto hy_pressure_cells = dm.get<real const,1>("hy_pressure_cells"    ); // Hydrostatic pressure in cells with halos
      auto hy_dens_edges     = dm.get<real const,1>("hy_dens_edges"        ); // Hydrostatic density in cells with halos
      auto metjac_edges      = dm.get<real const,2>("dycore_metjac_edges"  ); // Vertical metric jacobian at edges
      // Compute matrices to convert polynomial coefficients to 2 GLL points and stencil values to 2 GLL points
      // These matrices will be in column-row format. That performed better than row-column format in performance tests
      real r_dx = 1./dx; // reciprocal of grid spacing
      real r_dy = 1./dy; // reciprocal of grid spacing
      real fcor = 2*7.2921e-5*std::sin(latitude/180*M_PI);  // For coriolis: 2*Omega*sin(latitude)

      FLOC cs = coupler.get_option<real>("dycore_cs",350);  // Speed of sound

      int constexpr hsm1 = hs-1; // Halo size minus one

      // The main working array that holds all prognostic variables plus pressure
      yakl::Array<FLOC ****> fields_loc("fields_loc",num_state+num_tracers+1,nz+2*hs,ny+2*hs,nx+2*hs);
      bool rsst = coupler.get_option<bool>("dycore_rsst",false) || (coupler.get_option<real>("dycore_cs",350) != 350);

      // Load state and tracers into working array, dividing by density to get specific quantities, computing pressure,
      //  and subtracting hydrostatic values from density, potential temperature, and pressure
      // If Reduced Speed of Sound Technique (RSST) is being used, set pressure using cs^2 * (rho - rho_hydrostatic)
      //  Otherwise, use true pressure from equation of state
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        // Perturbation pressure if RSST is not used
        if (!rsst) fields_loc(idP,hs+k,hs+j,hs+i) = C0*std::pow(state(idT,k,j,i),gamma) - hy_pressure_cells(hs+k);
        real r_r = 1._fp / state(idR,k,j,i); // Reciprocal of density
        fields_loc(idR,hs+k,hs+j,hs+i) = state(idR,k,j,i);
        // Load in state and tracers as specific quantities
        for (int l=1; l < num_state  ; l++) { fields_loc(            l,hs+k,hs+j,hs+i) = state  (l,k,j,i)*r_r; }
        for (int l=0; l < num_tracers; l++) { fields_loc(num_state+1+l,hs+k,hs+j,hs+i) = tracers(l,k,j,i)*r_r; }
        // Remove hydrostasis from density and potential temperature
        fields_loc(idR,hs+k,hs+j,hs+i) -= hy_dens_cells (hs+k);
        fields_loc(idT,hs+k,hs+j,hs+i) -= hy_theta_cells(hs+k);
        // Perturbation pressure if RSST is used
        if (rsst) { fields_loc(idP,hs+k,hs+j,hs+i) = cs*cs*fields_loc(idR,hs+k,hs+j,hs+i); }
      });

      // Perform periodic halo exchange in the horizontal, and implement vertical no-slip solid wall boundary conditions
      #ifdef YAKL_AUTO_PROFILE
      coupler.get_parallel_comm().barrier();
      yakl::timer_start("dycore_halo_exchange_x");
      #endif
      if (ord > 1) coupler.halo_exchange_x( fields_loc , hs ); // Halo exchange in x-direction
      #ifdef YAKL_AUTO_PROFILE
      coupler.get_parallel_comm().barrier();
      yakl::timer_stop("dycore_halo_exchange_x");
      yakl::timer_start("dycore_halo_exchange_y");
      #endif
      if (ord > 1) coupler.halo_exchange_y( fields_loc , hs ); // Halo exchange in y-direction
      #ifdef YAKL_AUTO_PROFILE
      coupler.get_parallel_comm().barrier();
      yakl::timer_stop("dycore_halo_exchange_y");
      #endif
      // Set all boundary conditions. istage and icycle are needed for proper halo exchanges between
      //  precursor and forced simulations
      halo_boundary_conditions( coupler , fields_loc , istage , icycle );

      // Storage for cell-edge fluxes in each direction
      yakl::Array<FLOC ****> flux_x("flux_x",num_state+num_tracers,nz,ny,nx+1);
      yakl::Array<FLOC ****> flux_y("flux_y",num_state+num_tracers,nz,ny+1,nx);
      yakl::Array<FLOC ****> flux_z("flux_z",num_state+num_tracers,nz+1,ny,nx);

      // Storage for cell-edge pressure in each direction
      yakl::Array<FLOC ***> p_x("p_x",nz,ny,nx+1);
      yakl::Array<FLOC ***> p_y("p_y",nz,ny+1,nx);
      yakl::Array<FLOC ***> p_z("p_z",nz+1,ny,nx);

      // Storage for cell-edge momentum in each direction
      yakl::Array<FLOC ***> ru_x("ru_x",nz,ny,nx+1);
      yakl::Array<FLOC ***> rv_y("rv_y",nz,ny+1,nx);
      yakl::Array<FLOC ***> rw_z("rw_z",nz+1,ny,nx);

      // Determine if the bottom and top boundaries are solid walls
      auto wall_x1 = core::Coupler::is_wall_boundary(coupler.get_option<std::string>("bc_x1"));
      auto wall_x2 = core::Coupler::is_wall_boundary(coupler.get_option<std::string>("bc_x2"));
      auto wall_y1 = core::Coupler::is_wall_boundary(coupler.get_option<std::string>("bc_y1"));
      auto wall_y2 = core::Coupler::is_wall_boundary(coupler.get_option<std::string>("bc_y2"));
      auto wall_z1 = core::Coupler::is_wall_boundary(coupler.get_option<std::string>("bc_z1"));
      auto wall_z2 = core::Coupler::is_wall_boundary(coupler.get_option<std::string>("bc_z2"));
      typedef WenoLimiter<FLOC,ord> Limiter; // Declare the WENO limiter
      auto use_weno = coupler.get_option<bool>("dycore_use_weno",true); // Whether to use WENO limiter
      auto imm_weno = coupler.get_option<bool>("dycore_use_weno_immersed",false); // Whether to use WENO limiter

      /////////////////////////////////////////////////////////////////////////////////////////
      // COMPUTE UPWIND CELL_EDGE PRESSURE AND MOMENTUM (ACOUSTIC UPWINDING)
      /////////////////////////////////////////////////////////////////////////////////////////
      // Reconstruct upwind cell-edge pressure and momentum in x-direction
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx+1) , KOKKOS_LAMBDA (int k, int j, int i) {
        SArray<ImmersedMaskType,ord> immersed; // Whether a stencil cell is immersed
        SArray<FLOC,ord> s;        // Stencil values
        
        // Load the stencils for cell immersion and pressure with the cell to the left of the edge as the center cell
        for (int ii = 0; ii < ord; ii++) { immersed(ii) = immersed_mask(hs+k,hs+j,i+ii); }
        for (int ii = 0; ii < ord; ii++) { s       (ii) = fields_loc(idP,hs+k,hs+j,i+ii); }
        // Upon encountering an immersed boundary, set zero derivative boundary conditions from there out in that direction
        mod_sten_imm_der0_x( s , immersed );
        FLOC p_L, dummy;  // To hold left pressure and dummy right pressure
        if (use_weno || (imm_weno && immersed_dist(k,j,std::min(nx-1,i)) <= 6)) {
          Limiter::value_based(s,dummy,p_L,false,false);
        } else {
          p_L = TransformMatrices::sampR(s);
        }

        // Load the stencil for momentum with the cell to the left of the edge as the center cell
        for (int ii = 0; ii < ord; ii++) { s(ii) = (fields_loc(idR,hs+k,hs+j,i+ii)+hy_dens_cells(hs+k))*
                                                    fields_loc(idU,hs+k,hs+j,i+ii); }
        mod_sten_imm_val0_x( s , immersed );
        // Non-WENO reconstruction of momentum at this edge from the left side
        FLOC ru_L = 0;
        if (use_weno || (imm_weno && immersed_dist(k,j,std::min(nx-1,i)) <= 6)) {
          Limiter::value_based(s,dummy,ru_L,ImmersedMask{immersed(hsm1-1)}.any(),ImmersedMask{immersed(hsm1+1)}.any());
        } else {
          ru_L = TransformMatrices::sampR(s);
        }

        // Load the stencils for cell immersion and pressure with the cell to the right of the edge as the center cell
        for (int ii = 0; ii < ord; ii++) { immersed(ii) = immersed_mask (hs+k,hs+j,i+ii+1); }
        for (int ii = 0; ii < ord; ii++) { s       (ii) = fields_loc(idP,hs+k,hs+j,i+ii+1); }
        // Upon encountering an immersed boundary, set zero derivative boundary conditions from there out in that direction
        mod_sten_imm_der0_x( s , immersed );
        FLOC p_R; // To hold right pressure
        if (use_weno || (imm_weno && immersed_dist(k,j,std::min(nx-1,i)) <= 6)) {
          Limiter::value_based(s,p_R,dummy,false,false);
        } else {
          p_R = TransformMatrices::sampL(s);
        }

        // Load the stencil for momentum with the cell to the right of the edge as the center cell
        for (int ii = 0; ii < ord; ii++) { s(ii) = (fields_loc(idR,hs+k,hs+j,i+ii+1)+hy_dens_cells(hs+k))*
                                                    fields_loc(idU,hs+k,hs+j,i+ii+1); }
        mod_sten_imm_val0_x( s , immersed );
        // Non-WENO reconstruction of momentum at this edge from the right side
        FLOC ru_R = 0;
        if (use_weno || (imm_weno && immersed_dist(k,j,std::min(nx-1,i)) <= 6)) {
          Limiter::value_based(s,ru_R,dummy,ImmersedMask{immersed(hsm1-1)}.any(),ImmersedMask{immersed(hsm1+1)}.any());
        } else {
          ru_R = TransformMatrices::sampL(s);
        }

        // Compute the upwind state of pressure and momentum at this edge
        FLOC p_upw  = 0.5f*(p_L  + p_R  - cs*(ru_R-ru_L)   );
        FLOC ru_upw = 0.5f*(ru_L + ru_R -    (p_R -p_L )/cs);

        bool wall_x1_loc = wall_x1 && px == 0         && i == 0 ;
        bool wall_x2_loc = wall_x2 && px == nproc_x-1 && i == nx;
        ImmersedMask imm_L{immersed_mask(hs+k,hs+j,hs+i-1)};
        ImmersedMask imm_R{immersed_mask(hs+k,hs+j,hs+i  )};
        FLOC p_upw_corr  = 0;
        FLOC ru_upw_corr = 0;
        for (int kk=0; kk < NS; kk++) {
          for (int jj=0; jj < NS; jj++) {
            bool imm_L_loc = imm_L.get(kk,jj,NS-1) || wall_x1_loc;
            bool imm_R_loc = imm_R.get(kk,jj,0   ) || wall_x2_loc;
            ru_upw_corr += (imm_L_loc || imm_R_loc) ? 0 : ru_upw;
            if      (imm_L_loc && !imm_R_loc) { p_upw_corr += p_R - cs*ru_R; }
            else if (imm_R_loc && !imm_L_loc) { p_upw_corr += p_L + cs*ru_L; }
            else                              { p_upw_corr += p_upw; }
          }
        }

        p_x (k,j,i) = p_upw_corr /float(NS*NS);
        ru_x(k,j,i) = ru_upw_corr/float(NS*NS);
      });

      // Reconstruct upwind cell-edge pressure and momentum in y-direction
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny+1,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        SArray<bool,ord> immersed; // Whether a stencil cell is immersed
        SArray<FLOC,ord> s;         // Stencil values

        // Load the stencils for cell immersion and pressure with the cell left of the edge as the center cell
        for (int jj = 0; jj < ord; jj++) { immersed(jj) = immersed_mask (hs+k,j+jj,hs+i); }
        for (int jj = 0; jj < ord; jj++) { s       (jj) = fields_loc(idP,hs+k,j+jj,hs+i); }
        // Upon encountering an immersed boundary, set zero derivative boundary conditions from there out in that direction
        mod_sten_imm_der0_x( s , immersed );
        FLOC p_L, dummy; // To hold left pressure and dummy right pressure
        if (use_weno || (imm_weno && immersed_dist(k,std::min(ny-1,j),i) <= 6)) {
          Limiter::value_based(s,dummy,p_L,false,false);
        } else {
          p_L = TransformMatrices::sampR(s);
        }

        // Load the stencil for momentum with the cell left of the edge as the center cell
        for (int jj = 0; jj < ord; jj++) { s(jj) = (fields_loc(idR,hs+k,j+jj,hs+i)+hy_dens_cells(hs+k))*
                                                    fields_loc(idV,hs+k,j+jj,hs+i); }
        mod_sten_imm_val0_x( s , immersed );
        // Non-WENO reconstruction of momentum at this edge from the left side
        FLOC rv_L;
        if (use_weno || (imm_weno && immersed_dist(k,std::min(ny-1,j),i) <= 6)) {
          Limiter::value_based(s,dummy,rv_L,ImmersedMask{immersed(hsm1-1)}.any(),ImmersedMask{immersed(hsm1+1)}.any());
        }
        else                                                               { rv_L = TransformMatrices::sampR(s);      }
        if (wall_y1 && py == 0         && j == 0 ) rv_L = 0; // Impose wall boundary condition
        if (wall_y2 && py == nproc_y-1 && j == ny) rv_L = 0; // Impose wall boundary condition

        // Load the stencils for cell immersion and pressure with the cell right of the edge as the center cell
        for (int jj = 0; jj < ord; jj++) { immersed(jj) = ImmersedMask{immersed_mask (hs+k,j+jj+1,hs+i)}.all(); }
        for (int jj = 0; jj < ord; jj++) { s       (jj) = fields_loc(idP,hs+k,j+jj+1,hs+i); }
        // Upon encountering an immersed boundary, set zero derivative boundary conditions from there out in that direction
        modify_stencil_immersed_der0( s , immersed );
        FLOC p_R; // To hold right pressure
        if (use_weno || (imm_weno && immersed_dist(k,std::min(ny-1,j),i) <= 6)) { Limiter::value_based(s,p_R,dummy,false,false); }
        else                                                               { p_R = TransformMatrices::sampL(s);      }

        // Load the stencil for momentum with the cell right of the edge as the center cell
        for (int jj = 0; jj < ord; jj++) { s(jj) = (fields_loc(idR,hs+k,j+jj+1,hs+i)+hy_dens_cells(hs+k))*
                                                    fields_loc(idV,hs+k,j+jj+1,hs+i); }
        // Non-WENO reconstruction of momentum at this edge from the right side
        FLOC rv_R;
        if (use_weno || (imm_weno && immersed_dist(k,std::min(ny-1,j),i) <= 6)) {
          Limiter::value_based(s,rv_R,dummy,immersed(hsm1-1),immersed(hsm1+1));
        }
        else                                                               { rv_R = TransformMatrices::sampL(s);      }
        bool immersed_L = ImmersedMask{immersed_mask(hs+k,hs+j-1,hs+i)}.all();
        bool immersed_R = ImmersedMask{immersed_mask(hs+k,hs+j  ,hs+i)}.all();
        if (immersed_L || immersed_R) {
          rv_L = 0;
          rv_R = 0;
          if      (immersed_L && ! immersed_R) p_L = p_R;
          else if (immersed_R && ! immersed_L) p_R = p_L;
        }
        if (wall_y1 && py == 0         && j == 0 ) rv_R = 0; // Impose wall boundary condition
        if (wall_y2 && py == nproc_y-1 && j == ny) rv_R = 0; // Impose wall boundary condition
        // Compute the upwind state of pressure and momentum at this edge
        p_y (k,j,i) = 0.5f*(p_L  + p_R  - cs*(rv_R-rv_L)   );
        rv_y(k,j,i) = 0.5f*(rv_L + rv_R -    (p_R -p_L )/cs);
        if (wall_y1 && py == 0         && j == 0 ) rv_y(k,j,i) = 0; // Impose wall boundary condition
        if (wall_y2 && py == nproc_y-1 && j == ny) rv_y(k,j,i) = 0; // Impose wall boundary condition
      });

      // Reconstruct upwind cell-edge pressure and momentum in z-direction
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz+1,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        SArray<bool,ord> immersed; // Whether a stencil cell is immersed
        SArray<FLOC,ord> s;         // Stencil values
        SArray<FLOC,ord> rho_pert;  // Density perturbation stencil used to construct momentum

        // Load the stencils for cell immersion and pressure with the cell left of the edge as the center cell
        for (int kk = 0; kk < ord; kk++) { immersed(kk) = ImmersedMask{immersed_mask (k+kk,hs+j,hs+i)}.all(); }
        for (int kk = 0; kk < ord; kk++) { s       (kk) = fields_loc(idP,k+kk,hs+j,hs+i); }
        // Upon encountering an immersed boundary, set zero derivative boundary conditions from there out in that direction
        modify_stencil_immersed_der0( s , immersed );
        for (int kk = 0; kk < ord; kk++) { s(kk) *= dz(std::max(0,std::min(nz-1,k-hsm1-1+kk)))/dz(std::max(0,k-1)); }
        FLOC p_L, dummy; // To hold left pressure and dummy right pressure
        if (use_weno || (imm_weno && immersed_dist(std::min(nz-1,k),j,i) <= 6)) { Limiter::value_based(s,dummy,p_L,false,false); }
        else                                                               { p_L = TransformMatrices::sampR(s);      }
        p_L /= metjac_edges(1+k-1,1);

        // Extend primitive values before constructing momentum so vertical hydrostatic density is retained
        for (int kk = 0; kk < ord; kk++) {
          rho_pert(kk) = fields_loc(idR,k+kk,hs+j,hs+i);
          s       (kk) = fields_loc(idW,k+kk,hs+j,hs+i);
        }
        modify_stencil_immersed_der0( rho_pert , immersed );
        for (int kk = 0; kk < ord; kk++) { s(kk) *= rho_pert(kk) + hy_dens_cells(k+kk); }
        // Multiply by normalized grid spacing to transform into zeta space
        for (int kk = 0; kk < ord; kk++) { s(kk) *= dz(std::max(0,std::min(nz-1,k-hsm1-1+kk)))/dz(std::max(0,k-1)); }
        // Non-WENO reconstruction of momentum at this edge from the left side
        FLOC rw_L;
        if (use_weno || (imm_weno && immersed_dist(std::min(nz-1,k),j,i) <= 6)) {
          Limiter::value_based(s,dummy,rw_L,immersed(hsm1-1),immersed(hsm1+1));
        }
        else                                                               { rw_L = TransformMatrices::sampR(s);      }
        rw_L /= metjac_edges(1+k-1,1);  // Divide by metric jacobian at this edge to transform to physical space
        if (wall_z1 && k == 0 ) rw_L = 0; // Impose wall boundary condition
        if (wall_z2 && k == nz) rw_L = 0; // Impose wall boundary condition

        // Load the stencils for cell immersion and pressure with the cell right of the edge as the center cell
        for (int kk = 0; kk < ord; kk++) { immersed(kk) = ImmersedMask{immersed_mask (k+kk+1,hs+j,hs+i)}.all(); }
        for (int kk = 0; kk < ord; kk++) { s       (kk) = fields_loc(idP,k+kk+1,hs+j,hs+i); }
        // Upon encountering an immersed boundary, set zero derivative boundary conditions from there out in that direction
        modify_stencil_immersed_der0( s , immersed );
        // Multiply by normalized grid spacing to transform into zeta space
        for (int kk = 0; kk < ord; kk++) { s       (kk) *= dz(std::max(0,std::min(nz-1,k-hsm1+kk)))/dz(std::min(nz-1,k)); }
        FLOC p_R; // To hold right pressure
        if (use_weno || (imm_weno && immersed_dist(std::min(nz-1,k),j,i) <= 6)) { Limiter::value_based(s,p_R,dummy,false,false); }
        else                                                               { p_R = TransformMatrices::sampL(s);      }
        p_R /= metjac_edges(1+k,0); // Divide by metric jacobian at this edge to transform to physical space

        // Extend primitive values before constructing momentum so vertical hydrostatic density is retained
        for (int kk = 0; kk < ord; kk++) {
          rho_pert(kk) = fields_loc(idR,k+kk+1,hs+j,hs+i);
          s       (kk) = fields_loc(idW,k+kk+1,hs+j,hs+i);
        }
        modify_stencil_immersed_der0( rho_pert , immersed );
        for (int kk = 0; kk < ord; kk++) { s(kk) *= rho_pert(kk) + hy_dens_cells(k+kk+1); }
        // Multiply by normalized grid spacing to transform into zeta space
        for (int kk = 0; kk < ord; kk++) { s(kk) *= dz(std::max(0,std::min(nz-1,k-hsm1+kk)))/dz(std::min(nz-1,k)); }
        // Non-WENO reconstruction of momentum at this edge from the right side
        FLOC rw_R;
        if (use_weno || (imm_weno && immersed_dist(std::min(nz-1,k),j,i) <= 6)) {
          Limiter::value_based(s,rw_R,dummy,immersed(hsm1-1),immersed(hsm1+1));
        }
        else                                                               { rw_R = TransformMatrices::sampL(s);      }
        rw_R /= metjac_edges(1+k,0); // Divide by metric jacobian at this edge to transform to physical space
        bool immersed_L = ImmersedMask{immersed_mask(hs+k-1,hs+j,hs+i)}.all();
        bool immersed_R = ImmersedMask{immersed_mask(hs+k  ,hs+j,hs+i)}.all();
        if (immersed_L || immersed_R) {
          rw_L = 0;
          rw_R = 0;
          if      (immersed_L && ! immersed_R) p_L = p_R;
          else if (immersed_R && ! immersed_L) p_R = p_L;
        }
        if (wall_z1 && k == 0 ) rw_R = 0; // Impose wall boundary condition
        if (wall_z2 && k == nz) rw_R = 0; // Impose wall boundary condition
        // Compute the upwind state of pressure and momentum at this edge
        p_z (k,j,i) = 0.5f*(p_L  + p_R  - cs*(rw_R-rw_L)   );
        rw_z(k,j,i) = 0.5f*(rw_L + rw_R -    (p_R -p_L )/cs);
        if (wall_z1 && k == 0 ) rw_z(k,j,i) = 0; // Impose wall boundary condition
        if (wall_z2 && k == nz) rw_z(k,j,i) = 0; // Impose wall boundary condition
      });

      //////////////////////////////////////////////////////////////////////////////////////////////
      // COMPUTE UPWIND ADVECTED QUANTITIES, AND COMPUTE TOTAL UPWIND FLUXES (ADVECTIVE UPWINDING)
      //////////////////////////////////////////////////////////////////////////////////////////////

      // Pressure will not be included in the advected fields, so accure a MultiField without pressure
      core::MultiField<FLOC,3> advect_fields;
      advect_fields.add_field( fields_loc.slice<3>(idR,0,0,0) ); // Think of these 0 indices as Fortran's (:,:,:)
      advect_fields.add_field( fields_loc.slice<3>(idU,0,0,0) );
      advect_fields.add_field( fields_loc.slice<3>(idV,0,0,0) );
      advect_fields.add_field( fields_loc.slice<3>(idW,0,0,0) );
      advect_fields.add_field( fields_loc.slice<3>(idT,0,0,0) );
      for (int tr=0; tr < num_tracers; tr++) { advect_fields.add_field( fields_loc.slice<3>(num_state+1+tr,0,0,0) ); }
      int num_fields = advect_fields.get_num_fields(); // This will be num_state+num_tracers

      // Reconstruct cell-edge advectively upwind advected quantities and compute total fluxes in x-direction
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx+1) , KOKKOS_LAMBDA (int k, int j, int i) {
        SArray<bool,ord> immersed; // Whether a stencil cell is immersed
        FLOC ru = ru_x(k,j,i);        // Acoustically upwinded momentum in x-direction
        int ind = ru > 0 ? 0 : 1;     // Determine index offset based on flow direction
        // Load the cell immersersion stencil based on upwind offset
        for (int ii = 0; ii < ord; ii++) { immersed(ii) = ImmersedMask{immersed_mask(hs+k,hs+j,i+ii+ind)}.all(); }
        for (int l=1; l < num_fields; l++) { // Loop over all advected fields except density
          // Gather the stencil values based on upwind offset
          SArray<FLOC,ord> s;
          for (int ii = 0; ii < ord; ii++) { s(ii) = advect_fields(l,hs+k,hs+j,i+ii+ind); }
          // Extend the last fluid value through immersed portions of the stencil
          if (l != idU) modify_stencil_immersed_der0( s , immersed );
          FLOC val_L, val_R;
          if (use_weno || (imm_weno && immersed_dist(k,j,std::min(nx-1,i)) <= 6)) {
            Limiter::value_based(s,val_L,val_R,l == idU && immersed(hsm1-1),l == idU && immersed(hsm1+1));
          } else {
            val_L = TransformMatrices::sampL(s);
            val_R = TransformMatrices::sampR(s);
          }
          FLOC val = ru > 0 ? val_R : val_L;
          if (l == idT) val += hy_theta_cells(hs+k); // Add hydrostatic potential temperature back in
          flux_x(l,k,j,i) = ru*val;      // Compute total flux vector for advected fields
        }
        flux_x(idR,k,j,i)  = ru;         // Mass flux
        flux_x(idU,k,j,i) += p_x(k,j,i); // Momentum flux includes pressure
      });

      // Reconstruct cell-edge advectively upwind advected quantities and compute total fluxes in y-direction
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny+1,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        SArray<bool,ord> immersed; // Whether a stencil cell is immersed
        FLOC rv = rv_y(k,j,i);        // Acoustically upwinded momentum in y-direction
        rv *= (1-static_cast<FLOC>(num_blocked)/(NS*NS));
        int ind = rv > 0 ? 0 : 1;     // Determine index offset based on flow direction
        // Load the cell immersion stencil based on upwind offset
        for (int jj = 0; jj < ord; jj++) { immersed(jj) = ImmersedMask{immersed_mask(hs+k,j+jj+ind,hs+i)}.all(); }
        for (int l=1; l < num_fields; l++) { // Loop over all advected fields except density
          // Gather the stencil values based on upwind offset
          SArray<FLOC,ord> s;
          for (int jj = 0; jj < ord; jj++) { s(jj) = advect_fields(l,hs+k,j+jj+ind,hs+i); }
          // Extend the last fluid value through immersed portions of the stencil
          if (l != idV) modify_stencil_immersed_der0( s , immersed );
          FLOC val_L, val_R;
          if (use_weno || (imm_weno && immersed_dist(k,std::min(ny-1,j),i) <= 6)) {
            Limiter::value_based(s,val_L,val_R,l == idV && immersed(hsm1-1),l == idV && immersed(hsm1+1));
          } else {
            val_L = TransformMatrices::sampL(s);
            val_R = TransformMatrices::sampR(s);
          }
          FLOC val = rv > 0 ? val_R : val_L; // Choose value based on flow direction
          if (l == idT) val += hy_theta_cells(hs+k); // Add hydrostatic potential temperature back in
          flux_y(l,k,j,i) = rv*val;       // Compute total flux vector for advected fields
        }
        flux_y(idR,k,j,i)  = rv;          // Mass flux
        flux_y(idV,k,j,i) += p_y(k,j,i);  // Momentum flux includes pressure
      });

      // Reconstruct cell-edge advectively upwind advected quantities and compute total fluxes in z-direction
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz+1,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        SArray<bool,ord> immersed; // Whether a stencil cell is immersed
        FLOC rw = rw_z(k,j,i);        // Acoustically upwinded momentum in z-direction
        int ind = rw > 0 ? 0 : 1;     // Determine index offset based on flow direction
        // Load the cell immersion stencil based on upwind offset
        for (int kk = 0; kk < ord; kk++) { immersed(kk) = ImmersedMask{immersed_mask(k+kk+ind,hs+j,hs+i)}.all(); }
        for (int l=1; l < num_fields; l++) { // Loop over all advected fields except density
          // Gather the stencil values based on upwind offset
          SArray<FLOC,ord> s;
          for (int kk = 0; kk < ord; kk++) { s(kk) = advect_fields(l,k+kk+ind,hs+j,hs+i); }
          // Extend physical values before applying the vertical metric transformation
          if (l != idW) modify_stencil_immersed_der0( s , immersed );
          // Multiply by normalized grid spacing to transform into zeta space
          for (int kk = 0; kk < ord; kk++) { s(kk) *= dz(std::max(0,std::min(nz-1,k-hs+ind+kk)))/
                                                      dz(std::max(0,std::min(nz-1,k-1 +ind   ))); }
          FLOC val_L, val_R;
          if (use_weno || (imm_weno && immersed_dist(std::min(nz-1,k),j,i) <= 6)) {
            Limiter::value_based(s,val_L,val_R,l == idW && immersed(hsm1-1),l == idW && immersed(hsm1+1));
          } else {
            val_L = TransformMatrices::sampL(s);
            val_R = TransformMatrices::sampR(s);
          }
          FLOC val = rw > 0 ? val_R : val_L; // Choose value based on flow direction
          // Divide by metric jacobian at this edge to transform to physical space
          val /= rw > 0 ? metjac_edges(1+k-1,1) : metjac_edges(1+k,0);
          if (l == idT)  val += hy_theta_edges(k); // Add hydrostatic potential temperature back in
          flux_z(l,k,j,i) = rw*val;       // Compute total flux vector for advected fields
        }
        flux_z(idR,k,j,i)  = rw;          // Mass flux
        flux_z(idW,k,j,i) += p_z(k,j,i);  // Momentum flux includes pressure
      });

      // Add user-specified fluxes after the dycore flux construction and before computing flux divergences.
      for (auto const &callback : flux_addition_callbacks) {
        callback(coupler,state,tracers,flux_x,flux_y,flux_z,num_state,dt,istage,icycle);
      }

      //////////////////////////////////////////////////////////////////////////////////////////////
      // COMPUTE TENDENCIES FROM FLUX DIVERGENCES AND SOURCE TERMS
      //////////////////////////////////////////////////////////////////////////////////////////////

      // Use g*rho*theta'/theta0 for buoyancy if desired or if RSST is being used
      auto buoy_theta = coupler.get_option<bool>("dycore_buoyancy_theta",false) || rsst;
      int mx = std::max(num_state,num_tracers);
      // Compute tendencies as the flux divergence + gravity source term + coriolis
      yakl::autotune::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(mx,nz,ny,nx) ,
                                                        KOKKOS_LAMBDA (int l, int k, int j, int i) {
        if (l < num_state) {
          // Compute tendencies as the flux divergence
          state_tend(l,k,j,i) = -( flux_x(l,k,j,i+1) - flux_x(l,k,j,i) ) * r_dx
                                -( flux_y(l,k,j+1,i) - flux_y(l,k,j,i) ) * r_dy
                                -( flux_z(l,k+1,j,i) - flux_z(l,k,j,i) ) / dz(k);
          // Add gravity term to vertical momentum
          if (l == idW && enable_gravity) {
            if (buoy_theta) { // theta-based buoyancy
              FLOC rho    = state(idR,k,j,i);
              FLOC thetap = fields_loc(idT,hs+k,hs+j,hs+i);
              FLOC theta  = thetap + hy_theta_cells(hs+k);
              FLOC pp, p;
              pp = fields_loc(idP,hs+k,hs+j,hs+i);
              p  = pp + hy_pressure_cells(hs+k);
              // state_tend(l,k,j,i) += grav*rho*thetap/hy_theta_cells(hs+k);
              state_tend(l,k,j,i) += grav*rho*(thetap/theta - pp/(gamma*p));
            } else {          // density-based buoyancy
              state_tend(l,k,j,i) += -grav*fields_loc(idR,hs+k,hs+j,hs+i);
            }
          }
          // Add Coriolis terms to horizontal momenta
          if (latitude != 0 && l == idU) state_tend(l,k,j,i) += fcor*state(idV,k,j,i);
          if (latitude != 0 && l == idV) state_tend(l,k,j,i) -= fcor*state(idU,k,j,i);
        }
        if (l < num_tracers) {
          // Compute tendencies as the flux divergence
          tracers_tend(l,k,j,i) = -( flux_x(num_state+l,k,j,i+1) - flux_x(num_state+l,k,j,i) ) * r_dx
                                  -( flux_y(num_state+l,k,j+1,i) - flux_y(num_state+l,k,j,i) ) * r_dy 
                                  -( flux_z(num_state+l,k+1,j,i) - flux_z(num_state+l,k,j,i) ) / dz(k);
        }
      });

      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("compute_tendencies");
      #endif
    }



    // Apply halo boundary conditions to the fields
    // Precursor BCs assume that the ghost cell data has already been copied into this coupler object
    //  before this function is called
    // coupler : reference to the coupler object
    // fields  : array of fields with halos
    // istage  : current RK stage
    // icycle  : current cycle number (for precursor data lookup)
    void halo_boundary_conditions( core::Coupler & coupler               ,
                                   yakl::Array<FLOC ****> const & fields ,
                                   int istage                            ,
                                   int icycle                            ) const {
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("halo_boundary_conditions");
      #endif
      using yakl::SimpleBounds;
      auto nx           = coupler.get_nx(); // Local number of cells in x-direction (not including halos)
      auto ny           = coupler.get_ny(); // Local number of cells in y-direction (not including halos)
      auto nz           = coupler.get_nz(); // Local number of cells in z-direction (not including halos)
      auto px           = coupler.get_px(); // MPI rank in x-direction
      auto py           = coupler.get_py(); // MPI rank in y-direction
      auto bc_x1        = coupler.get_option<std::string>("bc_x1"); // Boundary condition in west   x direction
      auto bc_x2        = coupler.get_option<std::string>("bc_x2"); // Boundary condition in east   x direction
      auto bc_y1        = coupler.get_option<std::string>("bc_y1"); // Boundary condition in south  y direction
      auto bc_y2        = coupler.get_option<std::string>("bc_y2"); // Boundary condition in north  y direction
      auto bc_z1        = coupler.get_option<std::string>("bc_z1"); // Boundary condition in bottom z direction
      auto bc_z2        = coupler.get_option<std::string>("bc_z2"); // Boundary condition in top    z direction
      auto nproc_x      = coupler.get_nproc_x();               // Number of MPI ranks in x-direction
      auto nproc_y      = coupler.get_nproc_y();               // Number of MPI ranks in y-direction
      auto num_tracers  = coupler.get_num_tracers();           // Number of tracer fields
      auto &dm          = coupler.get_data_manager_readonly(); // Get data manager as read-only

      // The halo exchange called before this has already handled periodic BCs
      // If this is a precursor-forced simulation, the ghost cells must have been copied to this coupler object
      //  before this function is called, so here we just need to copy them into the halo cells for inflow boundaries

      if (px == 0) { // If my rank is on the west edge of the domain
        if (bc_x1 == "periodic") { // Already handled in halo_exchange
        } else if (bc_x1 == "open") {
          // Simple zero-gradient extrapolation for open boundary.
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,ny,hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int j, int ii) {
            fields(l,hs+k,hs+j,hs-1-ii) = fields(l,hs+k,hs+j,hs+0);
          });
        } else if (core::Coupler::is_wall_boundary(bc_x1)) {
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,ny+2*hs,hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int j, int ii) {
            fields(l,hs+k,j,hs-1-ii) =
                l == idU ? 0 : fields(l,hs+k,j,hs+0);
          });
        } else if (bc_x1 == "precursor") {
          // For inflow boundaries, use precursor data in ghost cells except for pressure field
          // For outflow boundaries, use zero-gradient extrapolation
          auto prec_x1 = dm.get<FLOC const,6>("dycore_ghost_x1");
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,ny,hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int j, int ii) {
            if (l!=idP) {
              auto u = fields(idU,hs+k,hs+j,hs);
              fields(l,hs+k,hs+j,hs-1-ii) = u > 0 ? prec_x1(icycle,istage,l,k,j,ii) : fields(l,hs+k,hs+j,hs+0);
            } else {
              fields(l,hs+k,hs+j,hs-1-ii) = fields(l,hs+k,hs+j,hs+0);
            }
          });
        } else {
          std::cout << __FILE__ << ":" << __LINE__
                    << ": ERROR: bc_x1 can only be periodic, open, precursor, wall_free_slip, or wall_frictioned";
          Kokkos::abort("");
        }
      }

      if (px == nproc_x-1) { // If my rank is on the east edge of the domain
        if (bc_x2 == "periodic") { // Already handled in halo_exchange
        } else if (bc_x2 == "open") {
          // Simple zero-gradient extrapolation for open boundary.
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,ny,hs) ,
                                            KOKKOS_LAMBDA (int l, int k, int j, int ii) {
                  fields(l,hs+k,hs+j,hs+nx+ii) = fields(l,hs+k,hs+j,hs+nx-1);
          });
        } else if (core::Coupler::is_wall_boundary(bc_x2)) {
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,ny+2*hs,hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int j, int ii) {
            fields(l,hs+k,j,hs+nx+ii) =
                l == idU ? 0 : fields(l,hs+k,j,hs+nx-1);
          });
        } else if (bc_x2 == "precursor") {
          // For inflow boundaries, use precursor data in ghost cells except for pressure field
          // For outflow boundaries, use zero-gradient extrapolation
          auto prec_x2 = dm.get<FLOC const,6>("dycore_ghost_x2");
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,ny,hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int j, int ii) {
            if (l!=idP) {
              auto u = fields(idU,hs+k,hs+j,hs+nx-1);
              fields(l,hs+k,hs+j,hs+nx+ii) = u > 0 ? fields(l,hs+k,hs+j,hs+nx-1) : prec_x2(icycle,istage,l,k,j,ii);
            } else {
              fields(l,hs+k,hs+j,hs+nx+ii) = fields(l,hs+k,hs+j,hs+nx-1);
            }
          });
        } else {
          std::cout << __FILE__ << ":" << __LINE__
                    << ": ERROR: bc_x2 can only be periodic, open, precursor, wall_free_slip, or wall_frictioned";
          Kokkos::abort("");
        }
      }

      if (py == 0) { // If my rank is on the south edge of the domain
        if (bc_y1 == "periodic") { // Already handled in halo_exchange
        } else if (bc_y1 == "open") {
          // Simple zero-gradient extrapolation for open boundary
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,hs,nx) ,
                                                  KOKKOS_LAMBDA (int l, int k, int jj, int i) {
            fields(l,hs+k,hs-1-jj,hs+i) = fields(l,hs+k,hs+0,hs+i);
          });
        } else if (core::Coupler::is_wall_boundary(bc_y1)) {
          // Zero-gradient tangential extrapolation with zero normal velocity.
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,hs,nx+2*hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int jj, int i) {
            if (l == idV) { fields(l,hs+k,hs-1-jj,i) = 0; }
            else          { fields(l,hs+k,hs-1-jj,i) = fields(l,hs+k,hs+0,i); }
          });
        } else if (bc_y1 == "precursor") {
          // For inflow boundaries, use precursor data in ghost cells except for pressure field
          // For outflow boundaries, use zero-gradient extrapolation
          auto prec_y1 = dm.get<FLOC const,6>("dycore_ghost_y1");
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,hs,nx) ,
                                                  KOKKOS_LAMBDA (int l, int k, int jj, int i) {
            if (l!=idP) {
              auto v = fields(idV,hs+k,hs,hs+i);
              fields(l,hs+k,hs-1-jj,hs+i) = v > 0 ? prec_y1(icycle,istage,l,k,jj,i) : fields(l,hs+k,hs+0,hs+i);
            } else {
              fields(l,hs+k,hs-1-jj,hs+i) = fields(l,hs+k,hs+0,hs+i);
            }
          });
        } else {
          std::cout << __FILE__ << ":" << __LINE__
                    << ": ERROR: bc_y1 can only be periodic, wall_free_slip, wall_frictioned, or open";
          Kokkos::abort("");
        }
      }

      if (py == nproc_y-1) { // If my rank is on the north edge of the domain
        if (bc_y2 == "periodic") { // Already handled in halo_exchange
        } else if (bc_y2 == "open") {
          // Simple zero-gradient extrapolation for open boundary
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,hs,nx) ,
                                                  KOKKOS_LAMBDA (int l, int k, int jj, int i) {
            fields(l,hs+k,hs+ny+jj,hs+i) = fields(l,hs+k,hs+ny-1,hs+i);
          });
        } else if (core::Coupler::is_wall_boundary(bc_y2)) {
          // Zero-gradient tangential extrapolation with zero normal velocity.
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,hs,nx+2*hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int jj, int i) {
            if (l == idV) { fields(l,hs+k,hs+ny+jj,i) = 0; }
            else          { fields(l,hs+k,hs+ny+jj,i) = fields(l,hs+k,hs+ny-1,i); }
          });
        } else if (bc_y2 == "precursor") {
          // For inflow boundaries, use precursor data in ghost cells except for pressure field
          // For outflow boundaries, use zero-gradient extrapolation
          auto prec_y2 = dm.get<FLOC const,6>("dycore_ghost_y2");
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,hs,nx) ,
                                                  KOKKOS_LAMBDA (int l, int k, int jj, int i) {
            if (l!=idP) {
              auto v = fields(idV,hs+k,hs+ny-1,hs+i);
              fields(l,hs+k,hs+ny+jj,hs+i) = v > 0 ? fields(l,hs+k,hs+ny-1,hs+i) : prec_y2(icycle,istage,l,k,jj,i);
            } else {
              fields(l,hs+k,hs+ny+jj,hs+i) = fields(l,hs+k,hs+ny-1,hs+i);
            }
          });
        } else {
          std::cout << __FILE__ << ":" << __LINE__
                    << ": ERROR: bc_y2 can only be periodic, wall_free_slip, wall_frictioned, or open";
          Kokkos::abort("");
        }
      }

      if (core::Coupler::is_wall_boundary(bc_z1)) {
        // Both wall types are impermeable with zero-gradient tangential extrapolation.
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,hs,ny+2*hs,nx+2*hs) ,
                                                KOKKOS_LAMBDA (int l, int kk, int j, int i) {
          if (l == idW) {
            fields(l,kk,j,i) = 0;
          } else {
            fields(l,hs-1-kk,j,i) = fields(l,hs+0,j,i);
          }
        });
      } else if (bc_z1 == "periodic") {
        // Periodic boundary condition at bottom boundary
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,hs,ny+2*hs,nx+2*hs) ,
                                                KOKKOS_LAMBDA (int l, int kk, int j, int i) {
          fields(l,kk,j,i) = fields(l,nz+kk,j,i);
        });
      } else {
        std::cout << __FILE__ << ":" << __LINE__
                  << ": ERROR: bc_z1 can only be periodic, wall_free_slip, or wall_frictioned";
        Kokkos::abort("");
      }

      if (core::Coupler::is_wall_boundary(bc_z2)) {
        // Both wall types are impermeable with zero-gradient tangential extrapolation.
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,hs,ny+2*hs,nx+2*hs) ,
                                                KOKKOS_LAMBDA (int l, int kk, int j, int i) {
          if (l == idW) {
            fields(l,hs+nz+kk,j,i) = 0;
          } else {
            fields(l,hs+nz+kk,j,i) = fields(l,hs+nz-1,j,i);
          }
        });
      } else if (bc_z2 == "open") {
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,hs,ny+2*hs,nx+2*hs) ,
                                                KOKKOS_LAMBDA (int l, int kk, int j, int i) {
          fields(l,hs+nz+kk,j,i) = fields(l,hs+nz-1,j,i);
        });
      } else if (bc_z2 == "periodic") {
        // Periodic boundary condition at top boundary
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,hs,ny+2*hs,nx+2*hs) ,
                                                KOKKOS_LAMBDA (int l, int kk, int j, int i) {
          fields(l,hs+nz+kk,j,i) = fields(l,hs+kk,j,i);
        });
      } else {
        std::cout << __FILE__ << ":" << __LINE__
                  << ": ERROR: bc_z2 can only be periodic, wall_free_slip, open, or wall_frictioned";
        Kokkos::abort("");
      }

      // If this is a precursor simualtion forcing another coupler object, then store the ghost cells
      //  into the coupler object for use by the other coupler object
      if (coupler.get_option<bool>("dycore_is_precursor",false)) {
        if (px == 0) {
          auto ghost_x1 = coupler.get_data_manager_readwrite().get<FLOC,6>("dycore_ghost_x1");
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,ny,hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int j, int ii) {
            ghost_x1(icycle,istage,l,k,j,ii) = fields(l,hs+k,hs+j,hs-1-ii);
          });
        }
        if (px == nproc_x-1) {
          auto ghost_x2 = coupler.get_data_manager_readwrite().get<FLOC,6>("dycore_ghost_x2");
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,ny,hs) ,
                                                  KOKKOS_LAMBDA (int l, int k, int j, int ii) {
            ghost_x2(icycle,istage,l,k,j,ii) = fields(l,hs+k,hs+j,hs+nx+ii);
          });
        }
        if (py == 0) {
          auto ghost_y1 = coupler.get_data_manager_readwrite().get<FLOC,6>("dycore_ghost_y1");
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,hs,nx) ,
                                                  KOKKOS_LAMBDA (int l, int k, int jj, int i) {
            ghost_y1(icycle,istage,l,k,jj,i) = fields(l,hs+k,hs-1-jj,hs+i);
          });
        }
        if (py == nproc_y-1) {
          auto ghost_y2 = coupler.get_data_manager_readwrite().get<FLOC,6>("dycore_ghost_y2");
          yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<4>(num_state+num_tracers+1,nz,hs,nx) ,
                                                  KOKKOS_LAMBDA (int l, int k, int jj, int i) {
            ghost_y2(icycle,istage,l,k,jj,i) = fields(l,hs+k,hs+ny+jj,hs+i);
          });
        }
      }

      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("halo_boundary_conditions");
      #endif
    }



    // This computes the average column of the fields for ghost cell filling in idealized non-tubulent forcing simulations
    // coupler : reference to the coupler object
    // returns : average column of fields_loc from compute_tendencies
    real2d compute_average_ghost_column( core::Coupler & coupler ) {
      using yakl::SimpleBounds;
      auto nx_glob           = coupler.get_nx_glob();  // Global number of cells in x-direction
      auto ny_glob           = coupler.get_ny_glob();  // Global number of cells in y-direction
      auto nx                = coupler.get_nx();       // Local number of cells in x-direction (not including halos)
      auto ny                = coupler.get_ny();       // Local number of cells in y-direction (not including halos)
      auto nz                = coupler.get_nz();       // Number of cells in z-direction (not including halos)
      auto C0                = coupler.get_option<real>("C0"     );  // pressure = C0*pow(rho*theta,gamma)
      auto gamma             = coupler.get_option<real>("gamma_d");  // cp_dry / cv_dry (about 1.4)
      auto cs                = coupler.get_option<real>("dycore_cs",350); // Speed of sound
      auto num_tracers       = coupler.get_num_tracers();   // Number of tracer fields
      // Hydrostatic pressure, density, and potential temperature over cells with halos
      auto hy_pressure_cells = coupler.get_data_manager_readonly().get<real const,1>("hy_pressure_cells");
      auto hy_dens_cells     = coupler.get_data_manager_readonly().get<real const,1>("hy_dens_cells");
      auto hy_theta_cells    = coupler.get_data_manager_readonly().get<real const,1>("hy_theta_cells");
      real4d state("state",num_state,nz,ny,nx); // State variables
      real4d tracers;
      if (num_tracers > 0) tracers = real4d("tracers",num_tracers,nz,ny,nx);
      convert_coupler_to_dynamics( coupler , state , tracers ); // Convert coupler data to dynamics format
      real4d fields_loc("fields_loc",num_state+num_tracers+1,nz+2*hs,ny+2*hs,nx+2*hs); // Local fields with halos
      bool rsst = coupler.get_option<bool>("dycore_rsst",false) || (coupler.get_option<real>("dycore_cs",350) != 350);
      // Replicate the working array computation from compute_tendencies to get fields_loc populated
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        // Compute pressure perturbation if not using RSST
        if (!rsst) fields_loc(idP,hs+k,hs+j,hs+i) = C0*std::pow(state(idT,k,j,i),gamma) - hy_pressure_cells(hs+k);
        real r_r = 1._fp / state(idR,k,j,i); // Reciprocal of density
        fields_loc(idR,hs+k,hs+j,hs+i) = state(idR,k,j,i);
        // Store velocity, potential temperature, and tracers as specific quantities
        for (int l=1; l < num_state  ; l++) { fields_loc(            l,hs+k,hs+j,hs+i) = state  (l,k,j,i)*r_r; }
        for (int l=0; l < num_tracers; l++) { fields_loc(num_state+1+l,hs+k,hs+j,hs+i) = tracers(l,k,j,i)*r_r; }
        // Subtract hydrostatic contributions from density and potential temperature
        fields_loc(idR,hs+k,hs+j,hs+i) -= hy_dens_cells (hs+k);
        fields_loc(idT,hs+k,hs+j,hs+i) -= hy_theta_cells(hs+k);
        // If using RSST, compute perturbed pressure from perturbation density
        if (rsst) { fields_loc(idP,hs+k,hs+j,hs+i) = cs*cs*fields_loc(idR,hs+k,hs+j,hs+i); }
      });
      real2d ghost_col("ghost_col",num_state+num_tracers+1,nz); // Average column to return
      real r_nx_ny = 1./(nx_glob*ny_glob); // Reciprocal of global horizontal cell count
      // Compute average column for fields_loc
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<2>(num_state+num_tracers+1,nz) , KOKKOS_LAMBDA (int l, int k) {
        ghost_col(l,k) = 0;
        for (int j=0; j < ny; j++) {
          for (int i=0; i < nx; i++) {
            ghost_col(l,k) += fields_loc(l,hs+k,hs+j,hs+i)*r_nx_ny;
          }
        }
      });
      // Sum across all MPI ranks to get global average column
      coupler.get_parallel_comm().all_reduce( ghost_col , MPI_SUM , "" ).deep_copy_to(ghost_col);
      Kokkos::fence();
      return ghost_col;
    }



    // For simulations forced by a concurrent turbulent precursor, copy the ghost cell data from the precursor coupler to the main coupler
    // coupler_prec : reference to the precursor coupler object
    // coupler_main : reference to the main coupler object
    void copy_precursor_ghost_cells( core::Coupler & coupler_prec , core::Coupler & coupler_main ) {
      auto const prec_max_cycles = coupler_prec.get_option<int>("dycore_max_cycles");
      auto const main_max_cycles = coupler_main.get_option<int>("dycore_max_cycles");
      if (prec_max_cycles != main_max_cycles) {
        if (prec_max_cycles < main_max_cycles) {
          ensure_dycore_max_cycles(coupler_prec,main_max_cycles-1);
        } else {
          ensure_dycore_max_cycles(coupler_main,prec_max_cycles-1);
        }
      }
      int  px          = coupler_main.get_px();       // MPI rank in x-direction
      int  py          = coupler_main.get_py();       // MPI rank in y-direction
      int  npx         = coupler_main.get_nproc_x();  // Number of MPI ranks in x-direction
      int  npy         = coupler_main.get_nproc_y();  // Number of MPI ranks in y-direction
      auto &dm_prec    = coupler_prec.get_data_manager_readonly (); // Get precursor data manager as read-only
      auto &dm_main    = coupler_main.get_data_manager_readwrite(); // Get main data manager as read-write
      if (px == 0    ) dm_prec.get<FLOC const,6>("dycore_ghost_x1").deep_copy_to(dm_main.get<FLOC,6>("dycore_ghost_x1"));
      if (px == npx-1) dm_prec.get<FLOC const,6>("dycore_ghost_x2").deep_copy_to(dm_main.get<FLOC,6>("dycore_ghost_x2"));
      if (py == 0    ) dm_prec.get<FLOC const,6>("dycore_ghost_y1").deep_copy_to(dm_main.get<FLOC,6>("dycore_ghost_y1"));
      if (py == npy-1) dm_prec.get<FLOC const,6>("dycore_ghost_y2").deep_copy_to(dm_main.get<FLOC,6>("dycore_ghost_y2"));
    }



    // For simulations forced by a concurrent turbulent precursor, copy the ghost cell data from the precursor coupler to the main coupler
    // coupler_prec : reference to the precursor coupler object
    // coupler_main : reference to the main coupler object
    void copy_column_to_precursor_ghost_cells( core::Coupler & coupler , real2d const & col ) {
      using yakl::SimpleBounds;
      int  px          = coupler.get_px();       // MPI rank in x-direction
      int  py          = coupler.get_py();       // MPI rank in y-direction
      int  npx         = coupler.get_nproc_x();  // Number of MPI ranks in x-direction
      int  npy         = coupler.get_nproc_y();  // Number of MPI ranks in y-direction
      auto nx          = coupler.get_nx();
      auto ny          = coupler.get_ny();
      auto nz          = coupler.get_nz();
      auto num_tracers = coupler.get_num_tracers();
      auto num_stages  = coupler.get_option<int>("dycore_num_stages");
      auto max_cycles  = coupler.get_option<int>("dycore_max_cycles");
      if (px == 0) {
        auto ghost_x1 = coupler.get_data_manager_readwrite().get<FLOC,6>("dycore_ghost_x1");
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<6>(max_cycles,num_stages,num_state+num_tracers+1,nz,ny,hs) ,
                                                KOKKOS_LAMBDA (int icycle, int istage, int l, int k, int j, int ii) {
          ghost_x1(icycle,istage,l,k,j,ii) = col(l,k);
        });
      }
      if (px == npx-1) {
        auto ghost_x2 = coupler.get_data_manager_readwrite().get<FLOC,6>("dycore_ghost_x2");
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<6>(max_cycles,num_stages,num_state+num_tracers+1,nz,ny,hs) ,
                                                KOKKOS_LAMBDA (int icycle, int istage, int l, int k, int j, int ii) {
          ghost_x2(icycle,istage,l,k,j,ii) = col(l,k);
        });
      }
      if (py == 0) {
        auto ghost_y1 = coupler.get_data_manager_readwrite().get<FLOC,6>("dycore_ghost_y1");
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<6>(max_cycles,num_stages,num_state+num_tracers+1,nz,hs,nx) ,
                                                KOKKOS_LAMBDA (int icycle, int istage, int l, int k, int jj, int i) {
          ghost_y1(icycle,istage,l,k,jj,i) = col(l,k);
        });
      }
      if (py == npy-1) {
        auto ghost_y2 = coupler.get_data_manager_readwrite().get<FLOC,6>("dycore_ghost_y2");
        yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<6>(max_cycles,num_stages,num_state+num_tracers+1,nz,hs,nx) ,
                                                KOKKOS_LAMBDA (int icycle, int istage, int l, int k, int jj, int i) {
          ghost_y2(icycle,istage,l,k,jj,i) = col(l,k);
        });
      }
    }



    // Refresh the dycore immersed-mask field from the coupler and populate all halo cells.
    void create_immersed_mask_halos(core::Coupler &coupler) const {
      using ImmersedMaskType = core::Coupler::ImmersedMaskType;
      using ImmersedMask = core::Coupler::ImmersedMask;
      using yakl::SimpleBounds;
      auto nz     = coupler.get_nz();
      auto ny     = coupler.get_ny();
      auto nx     = coupler.get_nx();
      auto &dm    = coupler.get_data_manager_readwrite();

      if (! dm.entry_exists("dycore_immersed_mask_halos")) {
        dm.register_and_allocate<ImmersedMaskType>("dycore_immersed_mask_halos",{nz+2*hs,ny+2*hs,nx+2*hs});
      }

      auto immersed_mask       = dm.get<ImmersedMaskType const,3>("immersed_mask");
      auto immersed_mask_halos = dm.get<ImmersedMaskType,3>("dycore_immersed_mask_halos");
      immersed_mask_halos = ImmersedMask::reset_val;
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int k, int j, int i) {
        immersed_mask_halos(hs+k,hs+j,hs+i) = immersed_mask(k,j,i);
      });

      // Exchanging x before y propagates the physical-domain values into the horizontal corner halos.
      core::MultiField<ImmersedMaskType,3> fields_halos;
      fields_halos.add_field( immersed_mask_halos );
      coupler.halo_exchange( fields_halos , hs );
      modules::populate_immersed_boundary_halos(coupler,immersed_mask_halos,hs);

      // Compute the Chebyshev distance to the nearest immersed cell within 12 cells.
      if (! dm.entry_exists("dycore_immersed_distance")) {
        dm.register_and_allocate<real>("dycore_immersed_distance",{nz,ny,nx});
        coupler.register_output_variable<real>("dycore_immersed_distance",core::Coupler::DIMS_3D);
      }
      int constexpr hsnew = 12;
      auto immersed_mask_copy = immersed_mask.createDeviceCopy();
      core::MultiField<ImmersedMaskType,3> fields;
      fields.add_field( immersed_mask_copy );
      auto fields_halos_larger = coupler.create_and_exchange_halos( fields , hsnew );
      modules::populate_immersed_boundary_halos(coupler,fields_halos_larger.get_field(0),hsnew);
      auto immersed_distance = dm.get<real,3>("dycore_immersed_distance");
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) ,
                                              KOKKOS_LAMBDA (int k, int j, int i) {
        real distance = 1000;
        for (int kk=-hsnew; kk <= hsnew; kk++) {
          for (int jj=-hsnew; jj <= hsnew; jj++) {
            for (int ii=-hsnew; ii <= hsnew; ii++) {
              if (ImmersedMask{fields_halos_larger(0,hsnew+k+kk,hsnew+j+jj,hsnew+i+ii)}.all()) {
                int distance_loc = std::max(std::abs(kk),std::max(std::abs(jj),std::abs(ii)));
                distance = std::min(distance,static_cast<real>(std::max(1,distance_loc)));
              }
            }
          }
        }
        immersed_distance(k,j,i) = distance;
      });
    }



    // Initialize the class data as well as the state and tracers arrays and convert them back into the coupler state
    // coupler : reference to the coupler object
    // Make sure that all tracers are registered in the coupler before calling this function
    // This should be called after initializing the model data but before perturbing the initial conditions for
    //  things like thermals or initial potential temperature perturbations to initiate turbulence
    //  so that the hydrostatic profiles are accurately computed
    void init(core::Coupler &coupler) const {
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("init");
      #endif
      using yakl::SimpleBounds;
      auto nx             = coupler.get_nx();       // Local number of cells in x-direction (not including halos)
      auto ny             = coupler.get_ny();       // Local number of cells in y-direction (not including halos)
      auto nz             = coupler.get_nz();       // Local number of cells in z-direction (not including halos)
      auto dz             = coupler.get_dz();       // Cell thicknesses in z-direction (1-D array of length nz)
      auto zmid           = coupler.get_zmid();     // Cell-center heights in z-direction
      auto px             = coupler.get_px();       // MPI rank in x-direction
      auto py             = coupler.get_py();       // MPI rank in y-direction
      auto nproc_x        = coupler.get_nproc_x();  // Number of MPI ranks in x-direction
      auto nproc_y        = coupler.get_nproc_y();  // Number of MPI ranks in y-direction
      auto nx_glob        = coupler.get_nx_glob();  // Global number of cells in x-direction
      auto ny_glob        = coupler.get_ny_glob();  // Global number of cells in y-direction
      auto num_tracers    = coupler.get_num_tracers();  // Number of tracer fields
      auto gamma          = coupler.get_option<real>("gamma_d"); // cp_dry / cv_dry (about 1.4)
      auto C0             = coupler.get_option<real>("C0"     ); // pressure = C0*pow(rho*theta,gamma)
      auto grav           = coupler.get_option<real>("grav"   ); // Gravitational acceleration
      auto enable_gravity = coupler.get_option<bool>("enable_gravity",true); // Whether gravity is enabled
      auto &dm            = coupler.get_data_manager_readwrite(); // Get data manager as read-write
      auto tracer_names   = coupler.get_tracer_names();           // Get tracer names from coupler (std::vector<std::string>)
      // Get the time stepping scheme to set num_stages
      auto time_stepper   = coupler.get_option<std::string>("dycore_time_stepper","ssprk3");

      // Set the number of stages based on the time stepping scheme
      if      (time_stepper == "ssprk3") { coupler.set_option("dycore_num_stages",3);    }
      else if (time_stepper == "linrk3") { coupler.set_option("dycore_num_stages",3);    }
      else if (time_stepper == "linrk4") { coupler.set_option("dycore_num_stages",4);    }
      else                               { Kokkos::abort("Invalid dycore_time_stepper"); }
      coupler.set_option("dycore_max_cycles",4);

      // If the current coupler object is a precursor for another simulation, or the current coupler is using
      //  precursor BC's, then allocate ghost cell storage for exchanging data between the precursor and forced
      //  simulation. This storage is only needed on the MPI ranks at the domain boundaries where precursor BC's
      //  are applied.
      // We need storage for all variables, all Runge-Kutta stages, all sub-cycles, and the halo size in
      //  the horizontal directions.
      // The array that is halo exchanged has 5 state variables (num_state), all tracers (num_tracers),
      //  and a pressure variable, so num_state+num_tracers+1.
      if ( coupler.get_option<bool>("dycore_is_precursor",false)   ||
           coupler.get_option<std::string>("bc_x1") == "precursor" ||
           coupler.get_option<std::string>("bc_x2") == "precursor" ||
           coupler.get_option<std::string>("bc_y1") == "precursor" ||
           coupler.get_option<std::string>("bc_y2") == "precursor" ) {
        auto nstage     = coupler.get_option<int>("dycore_num_stages"); // Number of Runge-Kutta stages
        auto max_cycles = coupler.get_option<int>("dycore_max_cycles");
        if (px == 0) { // If we're at the west edge process of the domain
          dm.register_and_allocate<FLOC>("dycore_ghost_x1",{max_cycles,nstage,num_state+num_tracers+1,nz,ny,hs});
        }
        if (px == nproc_x-1) { // If we're at the east edge process of the domain
          dm.register_and_allocate<FLOC>("dycore_ghost_x2",{max_cycles,nstage,num_state+num_tracers+1,nz,ny,hs});
        }
        if (py == 0) { // If we're at the south edge process of the domain
          dm.register_and_allocate<FLOC>("dycore_ghost_y1",{max_cycles,nstage,num_state+num_tracers+1,nz,hs,nx});
        }
        if (py == nproc_y-1) { // If we're at the north edge process of the domain
          dm.register_and_allocate<FLOC>("dycore_ghost_y2",{max_cycles,nstage,num_state+num_tracers+1,nz,hs,nx});
        }
        if (dm.entry_exists("dycore_ghost_x1")) dm.get<FLOC,6>("dycore_ghost_x1") = 0;
        if (dm.entry_exists("dycore_ghost_x2")) dm.get<FLOC,6>("dycore_ghost_x2") = 0;
        if (dm.entry_exists("dycore_ghost_y1")) dm.get<FLOC,6>("dycore_ghost_y1") = 0;
        if (dm.entry_exists("dycore_ghost_y2")) dm.get<FLOC,6>("dycore_ghost_y2") = 0;
      }

      // Compute the metric jacobian (dz/dzeta) where zeta is the k interface index
      //
      // # Sagemath code
      // def coefs_1d(N,N0,lab) :
      //     return vector([ var(lab+'%s'%i) for i in range(N0,N0+N) ])
      // def poly_1d(N,coefs,x) :
      //     return sum( vector([ coefs[i]*x^i for i in range(N) ]) )
      // N      = 6
      // coefs  = coefs_1d(N,0,'a')
      // p      = poly_1d(N,coefs,x)
      // constr = vector([ p.subs(x=i-N/2+1) for i in range(N) ])
      // p      = poly_1d(N,jacobian(constr,coefs)^-1*coefs_1d(N,0,'s'),x)
      // print( vector([ i-N/2+1 for i in range(N) ]) )
      // print( 60*p.diff(x).subs(x=0) )
      // print( 60*p.diff(x).subs(x=1) )
      //
      dm.register_and_allocate<real>("dycore_metjac_edges",{nz+2,2});
      auto metjac_edges = dm.get<real,2>("dycore_metjac_edges");
      yakl::parallel_for( YAKL_AUTO_LABEL() , nz+2 , KOKKOS_LAMBDA (int k_in) {
        int k = k_in-1;
        SArray<real,6> s;
        s(0) = -dz(std::max(0,k-1))-dz(std::max(0,k-2));
        for (int kk=1; kk < 6; kk++) { s(kk) = s(kk-1) + dz(std::max(0,std::min(nz-1,k-3+kk))); }
        for (int kk=0; kk < 6; kk++) { s(kk) /= dz(std::max(0,std::min(nz-1,k))); }
        metjac_edges(k+1,0) = ( 3*s(0)-30*s(1)-20*s(2)+60*s(3)-15*s(4)+2*s(5))/60.;
        metjac_edges(k+1,1) = (-2*s(0)+15*s(1)-60*s(2)+20*s(3)+30*s(4)-3*s(5))/60.;
      });

      coupler.set_option<int>("dycore_hs",hs); // Let other modules know the dycore halo size

      // Accumulate arrays that determine whethe each tracer adds mass and whether each tracer is positive definite
      // Do this on the host at first since it involves std::string operations
      bool1d tracer_adds_mass("tracer_adds_mass",std::max(1,num_tracers));
      bool1d tracer_positive ("tracer_positive" ,std::max(1,num_tracers));
      auto tracer_adds_mass_host = tracer_adds_mass.createHostCopy();
      auto tracer_positive_host  = tracer_positive .createHostCopy();
      tracer_adds_mass_host = false;
      tracer_positive_host  = false;
      for (int tr=0; tr < num_tracers; tr++) {
        std::string tracer_desc;
        bool        tracer_found, positive, adds_mass, diffuse;
        coupler.get_tracer_info( tracer_names.at(tr) , tracer_desc, tracer_found , positive , adds_mass , diffuse );
        tracer_positive_host (tr) = positive;
        tracer_adds_mass_host(tr) = adds_mass;
      }
      // Copy to device, register in coupler data manager, and store in data manager memory
      tracer_positive_host .deep_copy_to(tracer_positive );
      tracer_adds_mass_host.deep_copy_to(tracer_adds_mass);
      dm.register_and_allocate<bool>("tracer_adds_mass",{std::max(1,num_tracers)});
      auto dm_tracer_adds_mass = dm.get<bool,1>("tracer_adds_mass");
      tracer_adds_mass.deep_copy_to(dm_tracer_adds_mass);
      dm.register_and_allocate<bool>("tracer_positive",{std::max(1,num_tracers)});
      auto dm_tracer_positive = dm.get<bool,1>("tracer_positive");
      tracer_positive.deep_copy_to(dm_tracer_positive);

      // Allocate state and tracer arrays, and convert coupler data to dynamics format for
      //  computing the initial hydrostatic profiles of density, potential temperature, and pressure
      real4d state("state",num_state,nz,ny,nx);
      real4d tracers;
      state = 0;
      if (num_tracers > 0) {
        tracers = real4d("tracers",num_tracers,nz,ny,nx);
        tracers = 0;
      }
      convert_coupler_to_dynamics( coupler , state , tracers );
      // Compute the average column of density, potential temperature, and pressure for use
      //  in initializing the hydrostatic profiles including halo cells
      // The computation being here is why init should be called after initializing initial data
      //  but before applying perturbations to the flow
      dm.register_and_allocate<real>("hy_dens_cells"    ,{nz+2*hs});
      dm.register_and_allocate<real>("hy_theta_cells"   ,{nz+2*hs});
      dm.register_and_allocate<real>("hy_pressure_cells",{nz+2*hs});
      auto r = dm.get<real,1>("hy_dens_cells"    );    r = 0;
      auto t = dm.get<real,1>("hy_theta_cells"   );    t = 0;
      auto p = dm.get<real,1>("hy_pressure_cells");    p = 0;
      // Local accumulations
      yakl::parallel_for( YAKL_AUTO_LABEL() , nz , KOKKOS_LAMBDA (int k) {
        for (int j = 0; j < ny; j++) {
          for (int i = 0; i < nx; i++) {
            r(hs+k) += state(idR,k,j,i);
            t(hs+k) += state(idT,k,j,i) / state(idR,k,j,i);
            p(hs+k) += C0 * std::pow( state(idT,k,j,i) , gamma );
          }
        }
      });
      // Global aggregations of sums
      coupler.get_parallel_comm().all_reduce( r , MPI_SUM ).deep_copy_to(r);
      coupler.get_parallel_comm().all_reduce( t , MPI_SUM ).deep_copy_to(t);
      coupler.get_parallel_comm().all_reduce( p , MPI_SUM ).deep_copy_to(p);
      // Computation of averages
      real r_nx_ny = 1./(nx_glob*ny_glob);
      yakl::parallel_for( YAKL_AUTO_LABEL() , nz , KOKKOS_LAMBDA (int k) {
        r(hs+k) *= r_nx_ny;
        t(hs+k) *= r_nx_ny;
        p(hs+k) *= r_nx_ny;
      });
      // Extend theta with the constant physical gradient from the nearest two interior cell centers.
      // For q = rho*theta, hydrostatic balance and p = C0*q^gamma give
      // d(q^(gamma-1))/dz = -grav*(gamma-1)/(gamma*C0*theta).
      // Integrating 1/theta exactly for linear theta keeps rho, theta, and pressure hydrostatically consistent.
      if (hs > 0 && nz < 2) {
        endrun("ERROR: Hydrostatic ghost-cell extension requires nz >= 2");
      }
      real const B = grav*(gamma-1)/(gamma*C0);
      yakl::parallel_for( YAKL_AUTO_LABEL(), hs,
                          KOKKOS_LAMBDA (int kk) {
        { // Extend below the first interior cell; boundary ghost cells retain the first-cell thickness.
          int  const k0         = hs;
          int  const k          = k0-1-kk;
          real const theta0     = t(k0);
          real const q0         = r(k0)*theta0;
          real const Q0         = std::pow(q0,gamma-1);
          real const delta_z    = -dz(0)*(kk+1);
          real const grad_theta = (t(k0+1)-theta0)/(zmid(1)-zmid(0));
          real const theta_g    = theta0 + grad_theta*delta_z;
          real const x          = (theta_g-theta0)/theta0;
          real fac;
          // log1p(x)/x evaluates the linear-theta integral; use its series near x=0.
          if (std::abs(x) < 1.e-6_fp) { fac = 1._fp - 0.5_fp*x + x*x/3._fp; }
          else                        { fac = std::log1p(x)/x;              }
          real const integral = delta_z/theta0*fac;
          real const Qg       = Q0 - B*integral;
          real const qg       = std::pow(Qg,1._fp/(gamma-1));
          t(k) = theta_g;
          r(k) = qg/theta_g;
          p(k) = C0*std::pow(qg,gamma);
        }
        { // Extend above the last interior cell; boundary ghost cells retain the last-cell thickness.
          int  const k0         = hs+nz-1;
          int  const k          = k0+1+kk;
          real const theta0     = t(k0);
          real const q0         = r(k0)*theta0;
          real const Q0         = std::pow(q0,gamma-1);
          real const delta_z    = dz(nz-1)*(kk+1);
          real const grad_theta = (theta0-t(k0-1))/(zmid(nz-1)-zmid(nz-2));
          real const theta_g    = theta0 + grad_theta*delta_z;
          real const x          = (theta_g-theta0)/theta0;
          real fac;
          // This expression also tends smoothly to delta_z/theta0 for zero theta gradient.
          if (std::abs(x) < 1.e-6_fp) { fac = 1._fp - 0.5_fp*x + x*x/3._fp; }
          else                        { fac = std::log1p(x)/x;              }
          real const integral = delta_z/theta0*fac;
          real const Qg       = Q0 - B*integral;
          real const qg       = std::pow(Qg,1._fp/(gamma-1));
          t(k) = theta_g;
          r(k) = qg/theta_g;
          p(k) = C0*std::pow(qg,gamma);
        }
      });

      // This lambda function is to interpolate hydrostatic profiles from cell centers to edges
      //  (linear for theta, and log-linear for rho and pressure)
      auto compute_hydrostasis_edges = [] (core::Coupler &coupler) {
        using yakl::SimpleBounds;;
        auto nz   = coupler.get_nz  (); // Number of cells in z-direction (not including halos)
        auto ny   = coupler.get_ny  (); // Number of cells in y-direction (not including halos)
        auto nx   = coupler.get_nx  (); // Number of cells in x-direction (not including halos)
        auto &dm  = coupler.get_data_manager_readwrite(); // Get data manager as read-write
        // Register edge hydrostatic values if they do not already exist
        if (! dm.entry_exists("hy_dens_edges"    )) dm.register_and_allocate<real>("hy_dens_edges"    ,{nz+1});
        if (! dm.entry_exists("hy_theta_edges"   )) dm.register_and_allocate<real>("hy_theta_edges"   ,{nz+1});
        if (! dm.entry_exists("hy_pressure_edges")) dm.register_and_allocate<real>("hy_pressure_edges",{nz+1});
        // Obtain the cells (with halos) and edges hydrostatic values
        auto hy_dens_cells     = dm.get<real const,1>("hy_dens_cells"    );
        auto hy_theta_cells    = dm.get<real const,1>("hy_theta_cells"   );
        auto hy_pressure_cells = dm.get<real const,1>("hy_pressure_cells");
        auto hy_dens_edges     = dm.get<real      ,1>("hy_dens_edges"    );
        auto hy_theta_edges    = dm.get<real      ,1>("hy_theta_edges"   );
        auto hy_pressure_edges = dm.get<real      ,1>("hy_pressure_edges");
        // Interpolate from cell centers to edges
        if (ord < 5) {
          yakl::parallel_for( YAKL_AUTO_LABEL() , nz+1 , KOKKOS_LAMBDA (int k) {
            hy_dens_edges    (k) = std::exp( 0.5_fp*std::log(hy_dens_cells(hs+k-1)) +
                                             0.5_fp*std::log(hy_dens_cells(hs+k  )) );
            hy_theta_edges   (k) =           0.5_fp*hy_theta_cells(hs+k-1) +
                                             0.5_fp*hy_theta_cells(hs+k  ) ;
            hy_pressure_edges(k) = std::exp( 0.5_fp*std::log(hy_pressure_cells(hs+k-1)) +
                                             0.5_fp*std::log(hy_pressure_cells(hs+k  )) );
          });
        } else {
          yakl::parallel_for( YAKL_AUTO_LABEL() , nz+1 , KOKKOS_LAMBDA (int k) {
            hy_dens_edges    (k) = std::exp( -1./12.*std::log(hy_dens_cells(hs+k-2)) +
                                              7./12.*std::log(hy_dens_cells(hs+k-1)) +
                                              7./12.*std::log(hy_dens_cells(hs+k  )) +
                                             -1./12.*std::log(hy_dens_cells(hs+k+1)) );
            hy_theta_edges   (k) =           -1./12.*hy_theta_cells(hs+k-2) +
                                              7./12.*hy_theta_cells(hs+k-1) +
                                              7./12.*hy_theta_cells(hs+k  ) +
                                             -1./12.*hy_theta_cells(hs+k+1);
            hy_pressure_edges(k) = std::exp( -1./12.*std::log(hy_pressure_cells(hs+k-2)) +
                                              7./12.*std::log(hy_pressure_cells(hs+k-1)) +
                                              7./12.*std::log(hy_pressure_cells(hs+k  )) +
                                             -1./12.*std::log(hy_pressure_cells(hs+k+1)) );
          });
        }
      };

      // Call the two lambda functions created above to set up immersed-mask halos,
      //  immersed-distance data, and compute hydrostatic edge values
      create_immersed_mask_halos( coupler );
      compute_hydrostasis_edges       ( coupler );

      // Create an output module to be called during coupler.write_output() to write hydrostatic profiles
      //   and write perturbations of potential temperature, pressure, and density to file
      // coupler : reference to the coupler object
      // nc      : reference to the FileIO object for writing output (open and not in define mode)
      coupler.register_write_output_module( [=] (core::Coupler &coupler, core::FileIO &nc) {
        auto i_beg = coupler.get_i_beg(); // Get local starting indices in x and y directions
        auto j_beg = coupler.get_j_beg(); // Get local starting indices in x and y directions
        auto nz    = coupler.get_nz();    // Get local number of cells in z-direction (not including halos)
        auto ny    = coupler.get_ny();    // Get local number of cells in y-direction (not including halos)
        auto nx    = coupler.get_nx();    // Get local number of cells in x-direction (not including halos)
        nc.redef();  // re-enter define mode to add new dimensions and variables
        nc.create_dim( "z_halo" , coupler.get_nz()+2*hs );         // Vertical dimension with halos
        nc.create_var<real>( "z_halo"             , {"z_halo"});    // Define haloed vertical coordinate
        nc.create_var<real>( "hy_dens_cells"     , {"z_halo"});    // Define hydrostatic density variable
        nc.create_var<real>( "hy_theta_cells"    , {"z_halo"});    // Define hydrostatic potential temperature variable
        nc.create_var<real>( "hy_pressure_cells" , {"z_halo"});    // Define hydrostatic pressure variable
        nc.writeVariableAttribute(std::string("m")       ,"z_halo"            ,"units");
        nc.writeVariableAttribute(std::string("z_halo")  ,"hy_dens_cells"     ,"coordinates");
        nc.writeVariableAttribute(std::string("kg/m^3")  ,"hy_dens_cells"     ,"units");
        nc.writeVariableAttribute(std::string("z_halo")  ,"hy_theta_cells"    ,"coordinates");
        nc.writeVariableAttribute(std::string("K")       ,"hy_theta_cells"    ,"units");
        nc.writeVariableAttribute(std::string("z_halo")  ,"hy_pressure_cells" ,"coordinates");
        nc.writeVariableAttribute(std::string("Pa")      ,"hy_pressure_cells" ,"units");
        nc.writeGlobalAttribute(hs,"dycore_hs");
        // nc.create_var<real>( "theta_pert"        , {"z","y","x"}); // Define potential temperature perturbation variable
        // nc.create_var<real>( "pressure_pert"     , {"z","y","x"}); // Define pressure perturbation variable
        // nc.create_var<real>( "density_pert"      , {"z","y","x"}); // Define density perturbation variable
        nc.enddef(); // Exit define mode to write data
        auto const zmid = coupler.get_zmid();
        auto const dz   = coupler.get_dz();
        real1d z_halo("z_halo_output",nz+2*hs);
        yakl::parallel_for(YAKL_AUTO_LABEL(),nz+2*hs,KOKKOS_LAMBDA (int k) {
          if      (k < hs   ) z_halo(k) = zmid(0    )-(hs-k)*dz(0   );
          else if (k >= hs+nz) z_halo(k) = zmid(nz-1)+(k-hs-nz+1)*dz(nz-1);
          else                  z_halo(k) = zmid(k-hs);
        });
        nc.begin_indep_data(); // Enter independent data mode to write 1-D arrays from main task only
        auto &dm = coupler.get_data_manager_readonly(); // Get data manager as read-only
        // Write hydrostatic profiles from main task only
        if (coupler.is_mainproc()) nc.write( z_halo                                      , "z_halo"           );
        if (coupler.is_mainproc()) nc.write_data_manager<real,1>(dm,"hy_dens_cells"    ,"hy_dens_cells"    );
        if (coupler.is_mainproc()) nc.write_data_manager<real,1>(dm,"hy_theta_cells"   ,"hy_theta_cells"   );
        if (coupler.is_mainproc()) nc.write_data_manager<real,1>(dm,"hy_pressure_cells","hy_pressure_cells");
        nc.end_indep_data(); // Exit independent data mode to write 3-D perturbation arrays
        // // Allocate state and tracer arrays, and convert coupler data to dynamics format to compute perturbations
        // real4d state  ("state"  ,num_state  ,nz,ny,nx);
        // real4d tracers("tracers",num_tracers,nz,ny,nx);
        // convert_coupler_to_dynamics( coupler , state , tracers );
        // // Define the offset for writing the 3-D perturbation arrays for this MPI rank
        // std::vector<MPI_Offset> start_3d = {0,(MPI_Offset)j_beg,(MPI_Offset)i_beg};
        // real3d data("data",nz,ny,nx); // Holds local 3-D perturbation data before writing
        // auto hy_dens_cells = dm.get<real const,1>("hy_dens_cells");
        // // Compute and write perturbation density
        // yakl::parallel_for( yakl::Bounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        //   data(k,j,i) = state(idR,k,j,i) - hy_dens_cells(hs+k);
        // });
        // nc.write_all(data,"density_pert",start_3d);
        // // Compute and write perturbation potential temperature
        // auto hy_theta_cells = dm.get<real const,1>("hy_theta_cells");
        // yakl::parallel_for( yakl::Bounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        //   data(k,j,i) = state(idT,k,j,i) / state(idR,k,j,i) - hy_theta_cells(hs+k);
        // });
        // nc.write_all(data,"theta_pert",start_3d);
        // // Compute and write perturbation pressure
        // auto hy_pressure_cells = dm.get<real const,1>("hy_pressure_cells");
        // yakl::parallel_for( yakl::Bounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        //   data(k,j,i) = C0 * std::pow( state(idT,k,j,i) , gamma ) - hy_pressure_cells(hs+k);
        // });
        // nc.write_all(data,"pressure_pert",start_3d);
      } );

      // Register a restart module to read in hydrostatic profiles from file
      // coupler : reference to the coupler object
      // nc      : reference to the FileIO object for reading restart data (opened)
      coupler.register_overwrite_with_restart_module( [=, this] (core::Coupler &coupler, core::FileIO &nc) {
        auto &dm = coupler.get_data_manager_readwrite();
        nc.read_all(dm.get<real,1>("hy_dens_cells"    ),"hy_dens_cells"    ,{0});
        nc.read_all(dm.get<real,1>("hy_theta_cells"   ),"hy_theta_cells"   ,{0});
        nc.read_all(dm.get<real,1>("hy_pressure_cells"),"hy_pressure_cells",{0});
        create_immersed_mask_halos( coupler );
        compute_hydrostasis_edges       ( coupler );
      } );
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("init");
      #endif
    }



    // Convert dynamics state and tracers arrays to the coupler state and write to the coupler's data
    // coupler : reference to the coupler object
    // state   : dynamics state array
    // tracers : dynamics tracers array
    void convert_dynamics_to_coupler( core::Coupler &coupler ,
                                      realConst4d    state   ,
                                      realConst4d    tracers ) const {
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("convert_dynamics_to_coupler");
      #endif
      using yakl::SimpleBounds;
      auto nx          = coupler.get_nx();  // Number of cells in x-direction (not including halos)
      auto ny          = coupler.get_ny();  // Number of cells in y-direction (not including halos)
      auto nz          = coupler.get_nz();  // Number of cells in z-direction (not including halos)
      auto R_d         = coupler.get_option<real>("R_d"    ); // Gas constant for dry air
      auto R_v         = coupler.get_option<real>("R_v"    ); // Gas constant for water vapor
      auto cp_d        = coupler.get_option<real>("cp_d"   ); // Gas constant for dry air
      auto gamma       = coupler.get_option<real>("gamma_d"); // Ratio of specific heats for dry air
      auto C0          = coupler.get_option<real>("C0"     ); // p = C0 * (rho*theta)^gamma
      auto p0          = coupler.get_option<real>("p0"     ); // p0
      auto num_tracers = coupler.get_num_tracers(); // Number of tracers
      auto &dm         = coupler.get_data_manager_readwrite(); // Get data manager as read-write
      auto dm_rho_d          = dm.get<real,3>("density_dry"); // Get coupler dry density array
      auto dm_uvel           = dm.get<real,3>("uvel"       ); // Get coupler u-velocity array
      auto dm_vvel           = dm.get<real,3>("vvel"       ); // Get coupler v-velocity array
      auto dm_wvel           = dm.get<real,3>("wvel"       ); // Get coupler w-velocity array
      auto dm_temp           = dm.get<real,3>("temperature"); // Get coupler temperature array
      auto hy_pressure_cells = dm.get<real const,1>("hy_pressure_cells");
      auto tracer_adds_mass  = dm.get<bool const,1>("tracer_adds_mass" );
      bool rsst = coupler.get_option<bool>("dycore_rsst",false) || (coupler.get_option<real>("dycore_cs",350) != 350);
      // Accrue the tracer fields from the coupler data manager
      core::MultiField<real,3> dm_tracers;
      auto tracer_names = coupler.get_tracer_names();
      int idWV = -1;
      for (int tr=0; tr < num_tracers; tr++) { if (tracer_names.at(tr) == "water_vapor") idWV = tr; }
      bool rho_v_exists = idWV >= 0;
      for (int tr=0; tr < num_tracers; tr++) { dm_tracers.add_field( dm.get<real,3>(tracer_names.at(tr)) ); }
      // Loop over all grid cells to compute dry density, velocities, temperature, and store in coupler arrays
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        real rho   = state(idR,k,j,i);        // Total density
        real u     = state(idU,k,j,i) / rho;  // u-velocity
        real v     = state(idV,k,j,i) / rho;  // v-velocity
        real w     = state(idW,k,j,i) / rho;  // w-velocity
        real theta = state(idT,k,j,i) / rho;  // Potential temperature
        real rho_v = rho_v_exists ? tracers(idWV,k,j,i) : 0; // Water vapor density
        real rho_d = rho;                     // Dry air density starting value
        // Subtract mass-adding tracers from total density to get dry air density
        for (int tr=0; tr < num_tracers; tr++) { if (tracer_adds_mass(tr)) rho_d -= tracers(tr,k,j,i); }
        // Use equation of state to compute temperature from pressure, dry density, and water vapor density
        real temp;
        real press = C0 * pow( rho*theta , gamma ); // Full pressure
        temp = press / ( rho_d * R_d + rho_v * R_v );
        dm_rho_d(k,j,i) = rho_d;  // Store dry air density in coupler array
        dm_uvel (k,j,i) = u;      // Store u-velocity in coupler array
        dm_vvel (k,j,i) = v;      // Store v-velocity in coupler array
        dm_wvel (k,j,i) = w;      // Store w-velocity in coupler array
        dm_temp (k,j,i) = temp;   // Store temperature in coupler array
        // Store tracer densities in coupler arrays
        for (int tr=0; tr < num_tracers; tr++) { dm_tracers(tr,k,j,i) = tracers(tr,k,j,i); }
      });
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("convert_dynamics_to_coupler");
      #endif
    }



    // Convert coupler's data to dynamics format of state and tracers arrays
    // coupler : reference to the coupler object
    // state   : dynamics state array
    // tracers : dynamics tracers array
    void convert_coupler_to_dynamics( core::Coupler const &coupler ,
                                      real4d              &state   ,
                                      real4d              &tracers ) const {
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_start("convert_coupler_to_dynamics");
      #endif
      using yakl::SimpleBounds;
      auto nx          = coupler.get_nx(); // Number of cells in x-direction (not including halos)
      auto ny          = coupler.get_ny(); // Number of cells in y-direction (not including halos)
      auto nz          = coupler.get_nz(); // Number of cells in z-direction (not including halos)
      auto R_d         = coupler.get_option<real>("R_d"    ); // Gas constant for dry air
      auto R_v         = coupler.get_option<real>("R_v"    ); // Gas constant for water vapor
      auto cp_d        = coupler.get_option<real>("cp_d"   ); // Gas constant for dry air
      auto gamma       = coupler.get_option<real>("gamma_d"); // Ratio of specific heats for dry air
      auto C0          = coupler.get_option<real>("C0"     ); // p = C0 * (rho*theta)^gamma
      auto p0          = coupler.get_option<real>("p0"     ); // p0
      auto num_tracers = coupler.get_num_tracers(); // Number of tracers
      auto &dm         = coupler.get_data_manager_readonly(); // Get data manager as read-only
      auto dm_rho_d         = dm.get<real const,3>("density_dry"); // Get coupler dry density array
      auto dm_uvel          = dm.get<real const,3>("uvel"       ); // Get coupler u-velocity array
      auto dm_vvel          = dm.get<real const,3>("vvel"       ); // Get coupler v-velocity array
      auto dm_wvel          = dm.get<real const,3>("wvel"       ); // Get coupler w-velocity array
      auto dm_temp          = dm.get<real const,3>("temperature"); // Get coupler temperature array
      auto tracer_adds_mass = dm.get<bool const,1>("tracer_adds_mass");
      bool rsst = coupler.get_option<bool>("dycore_rsst",false) || (coupler.get_option<real>("dycore_cs",350) != 350);
      realConst1d hy_pressure_cells;
      if (dm.entry_exists("hy_pressure_cells"))  hy_pressure_cells = dm.get<real const,1>("hy_pressure_cells");
      // Accrue the tracer fields from the coupler data manager
      core::MultiField<real const,3> dm_tracers;
      auto tracer_names = coupler.get_tracer_names(); // Get the tracer names
      int idWV = -1;
      for (int tr=0; tr < num_tracers; tr++) { if (tracer_names.at(tr) == "water_vapor") idWV = tr; }
      bool rho_v_exists = idWV >= 0;
      for (int tr=0; tr < num_tracers; tr++) { dm_tracers.add_field( dm.get<real const,3>(tracer_names.at(tr)) ); }
      // Loop over all grid cells to compute dynamics state and tracers arrays from coupler data
      yakl::parallel_for( YAKL_AUTO_LABEL() , SimpleBounds<3>(nz,ny,nx) , KOKKOS_LAMBDA (int k, int j, int i) {
        real rho_d = dm_rho_d(k,j,i); // Dry air density
        real u     = dm_uvel (k,j,i); // u-velocity
        real v     = dm_vvel (k,j,i); // v-velocity
        real w     = dm_wvel (k,j,i); // w-velocity
        real temp  = dm_temp (k,j,i); // Temperature
        real rho_v = rho_v_exists ? dm_tracers(idWV,k,j,i) : 0; // Water vapor density
        real rho   = rho_d;           // Total density starting value
        // Add mass-adding tracers to dry density to get total density
        for (int tr=0; tr < num_tracers; tr++) { if (tracer_adds_mass(tr)) rho += dm_tracers(tr,k,j,i); }
        // Compute potential temperature from pressure and total density
        real theta;
        real press = rho_d * R_d * temp + rho_v * R_v * temp; // Full pressure
        theta = std::pow( press/C0 , 1._fp / gamma ) / rho;
        state(idR,k,j,i) = rho;         // Store total density in dynamics state array
        state(idU,k,j,i) = rho * u;     // Store momentum in dynamics state array
        state(idV,k,j,i) = rho * v;     // Store momentum in dynamics state array
        state(idW,k,j,i) = rho * w;     // Store momentum in dynamics state array
        state(idT,k,j,i) = rho * theta; // Store total potential temperature in dynamics state array
        // Store tracer densities in dynamics tracers array
        for (int tr=0; tr < num_tracers; tr++) { tracers(tr,k,j,i) = dm_tracers(tr,k,j,i); }
      });
      #ifdef YAKL_AUTO_PROFILE
        yakl::timer_stop("convert_coupler_to_dynamics");
      #endif
    }


  };

}
