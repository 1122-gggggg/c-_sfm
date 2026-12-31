# Reproducible Build, Test, Sanitizer, and Benchmark Script (Windows PowerShell)
$ErrorActionPreference = "Stop"

cmd /c "`"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat`" && cmake -B build -G Ninja -DCMAKE_MAKE_PROGRAM=`"C:/Program Files/Microsoft Visual Studio/2022/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe`" -DCMAKE_BUILD_TYPE=Release -DCUBA_ENABLE_CUDA=ON -DCUBA_BUILD_TESTS=ON && cmake --build build -j"

ctest --test-dir build --output-on-failure
.\build\cuba_benchmark.exe results
