.PHONY: build build-cuda test bench serve clean

build:
	cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j$$(nproc)

build-cuda:
	cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRESCUESERVE_ENABLE_CUDA=ON
	cmake --build build -j$$(nproc)

test: build
	ctest --test-dir build --output-on-failure -V
	PYTHONPATH=python python3 -m pytest -v tests/python/

bench: build
	PYTHONPATH=python python3 benchmarks/roofline_and_cpu_bench.py

serve: build
	PYTHONPATH=python python3 -m rescueserve.cli serve --host 127.0.0.1 --port 8000 --kv-dtype INT4

clean:
	rm -rf build .pytest_cache python/rescueserve/_rescueserve_cpp*.so
