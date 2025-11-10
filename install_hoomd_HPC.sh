cd hoomd-blue

module purge
module load cmake
module load openmpi/4.1.5-gcc-8.5.0-2wx4wru 
module load cuda/12.1.0-gcc-8.5.0-uz47zxn
module load eigen/3.4.0-gcc-8.5.0-thopx7d
module load cereal/1.3.2-gcc-8.5.0-dugb3lj
module load hdf5

cmake -B build -S . -GNinja -DENABLE_GPU=on  -DENABLE_MPI=on

cd build

ninja