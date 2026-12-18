## Primary directory for compilation and running

It's in this directory that you'll be doing most of your compilation and simulation. There is a sample workflow on the main README.md of this repository demonstrating how this is typically done. Compilation is done through CMake.
* `cmakeclean.sh`: This executable script will clean your directory. If a `Makefile` is present, it'll run `make clean` and then remove the CMake files for a clean build to follow. Your output files will remain, but that should be about it.
* `cmakescript.sh`: This executable script will accept one parameter (the location of your experiments directory) and will build all dependencies as well as your experiment `.cpp` files for you to run later. It also links the `inputs` directory of your experiment folder to the current `build` directory so you have convenient access to your input files when running expeirments.
* `launchers`: This directory contains all of the HPC batch scripts for a few different machines as examples of how to launch your experiments.
* `machines`: This directory contains environment setup files for different HPC and laptop machines. In bash speak, you should `source` or `.` the appropriate file for your desired machine and configuration.
* `postproc`: This directory contains examples post processing files (mostly in python) for processing NetCDF output files.

On Kokkos HIP builds with `PORTURB_HIP_KERNEL_RESOURCE_REPORT=ON`, each executable link also writes
`<executable>.hip_kernel_resources.txt` in the executable directory. The fixed-width table reports the source file and line,
launch or autotune configuration, VGPR count and spills, SGPR spills, and private-segment bytes per thread for every embedded
AMD GPU kernel. This option defaults to `OFF`; set it to `ON` when configuring to enable reports. `build/cmakescript.sh`
passes the `PORTURB_HIP_KERNEL_RESOURCE_REPORT` environment variable through to CMake when it is set. The Frontier O1/O2/O3
environment profiles enable reports by default.

On Kokkos CUDA builds with `PORTURB_CUDA_KERNEL_RESOURCE_REPORT=ON`, each executable link also writes
`<executable>.cuda_kernel_resources.txt` in the executable directory. The report captures NVCC/ptxas register counts,
spill-store and spill-load bytes, stack-frame size, and source file/line per compiled kernel. Its register-limited
occupancy value is a static ceiling derived from register use and the target SM; it does not account for launch block
size or dynamic shared memory and is not runtime-measured occupancy. This option defaults to `OFF`; set it to `ON` when
configuring to enable reports. `build/cmakescript.sh` passes the `PORTURB_CUDA_KERNEL_RESOURCE_REPORT` environment
variable through to CMake when it is set.
