mkdir -p bs2048
pushd ./bs2048
cp ../*.sh ./
./run_all.sh 2 128
./run_all.sh 3 128
./run_all.sh 5 128
popd

mkdir -p bs4096
pushd ./bs4096
cp ../*.sh ./
./run_all.sh 2 256
./run_all.sh 3 256
./run_all.sh 5 256
popd

mkdir -p bs8192
pushd ./bs8192
cp ../*.sh ./
./run_all.sh 2 512
./run_all.sh 3 512
./run_all.sh 5 512
popd
