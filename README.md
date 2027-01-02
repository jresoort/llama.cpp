# llama.cpp

> [!NOTE]
> **About this fork (jresoort/llama.cpp)**
>
> This fork tracks [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and adds CPU-only work for large MoE models on older multi-socket x86 servers that have SSE4.2 but no AVX. The main target is Qwen4-35B-A3B Q8_0 on a 4-socket Xeon X7560 (Nehalem-EX, 4 NUMA nodes, 8 cores / 16 threads per node).
>
> The base is NUMA CPU tensor parallelism from [MonakaResearch/llama.cpp](https://github.com/MonakaResearch/llama.cpp): each NUMA node becomes its own CPU device with node-local weights and its own thread pool, and `-sm tensor` splits the tensors across the nodes. The changes below make that path work on current upstream and make it faster on SSE-only CPUs.
>
> See [the fork changes section](#fork-changes-and-performance) for the list of changes and their measured effect. The rest of this README is the upstream README.

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Fork changes and performance

### Usage

Build for an SSE4.2-only x86 CPU:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_SSE42=ON \
  -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF \
  -DGGML_BMI2=OFF -DGGML_OPENMP=ON -DGGML_BLAS=OFF \
  -DCMAKE_C_FLAGS="-DGGML_CPU_Q8_0_PREFETCH=32"
cmake --build build -j
```

Run with one CPU device per NUMA node and tensor split:

```sh
GGML_CPU_FTZ=1 GGML_CPU_NUMA_DEVICES=1 ./build/bin/llama-bench -hf unsloth/Qwen4-35B-A3B-GGUF:Q8_0 \
  -t 64 -sm tensor -ctk q8_0 -ctv q8_0 -lm dio
```

| Setting | Effect |
|---|---|
| `GGML_CPU_NUMA_DEVICES=1` | Expose one CPU device per NUMA node, needed for `-sm tensor` on CPU. `-t` is divided over the nodes. |
| `GGML_CPU_FTZ=1` | Turn on flush-to-zero and denormals-are-zero in the compute threads. Off by default. |
| `GGML_CPU_ALLREDUCE_RS_MIN=N` | All-reduces with at least N floats (default 262144) on more than 2 NUMA devices use reduce-scatter + all-gather. Set a very large N to turn it off. |
| `GGML_BARRIER_PROF=1` | Diagnostic only: print barrier wait per op, time per rank between all-reduces, and an all-reduce skew report per node. |
| `GGML_CPU_Q8_0_PREFETCH=N` | Compile-time prefetch distance in Q8_0 blocks for the SSSE3 Q8_0 dot product. Default 16, 0 turns it off. 32 was best on the X7560. |
| `-lm dio` | Read weights with direct I/O. This keeps the file cache from filling one node and swapping out the weights of another. |

### Changes

All numbers are `llama-bench` on the 4-socket X7560 with Qwen4-35B-A3B Q8_0, `-t 64 -sm tensor -ctk q8_0 -ctv q8_0`, in tokens/s (pp512 / tg128). Each change was measured against the build before it, so the gains are not independent. Other models and CPUs will see different results.

| Change | Commit | pp512 | tg128 | Effect |
|---|---|---:|---:|---|
| Port NUMA CPU tensor parallelism to current upstream | `9d3bec202` | - | - | Fixes `LLAMA_SPLIT_MODE_TENSOR needs >= 1 devices` with `GGML_CPU_NUMA_DEVICES=1`. |
| SSSE3 path for `ggml_vec_dot_q8_0_q8_0` | `f3bc515ca` | - | - | +15-17% pp, +26-27% tg. Q8_0 matmuls used scalar code without AVX. |
| Split the Qwen4 shared expert with `-sm tensor` | `a3ea55d9e` | - | - | Every node held and computed the full shared expert before. Not measured on its own; estimated +3-4% tg. |
| `GGML_BARRIER_PROF` barrier and all-reduce profiler | `441978f4a`, `8dd6eb41d` | - | - | Diagnostic only, no effect when off. |
| No index division in the DSV4 HC pre/post kernels | `0801b7820` | 27.90 -> 30.43 | 10.36 -> 10.75 | +9.1% pp, +3.8% tg. Output is bit-identical. Measured on its own branch; merged here after the SSE HC_PRE change below. |
| Opt-in FTZ/DAZ (`GGML_CPU_FTZ=1`) | `9456c9e7b` | 30.47 -> 32.00 | 10.71 -> 10.89 | +5.0% pp, +1.7% tg. Denormals cost about 110x more per step on this CPU. No measured KL divergence change. |
| SSE2 path for `ggml_vec_dot_bf16` | `10b47dbfd` | 32.00 -> 33.15 | 10.89 -> 11.01 | +3.6% pp, +1.1% tg (BF16 indexer projections). |
| SSE4.1 path for `quantize_row_q8_0` | `f7df274f8` | 33.15 -> 34.46 | 11.01 -> 11.20 | +4.0% pp, +1.7% tg. |
| Split the Qwen4 hyper-connections with `-sm tensor` | `292f22ea7` | 34.46 -> 35.68 | 11.20 -> 12.02 | +3.5% pp, +7.3% tg. |
| Weight prefetch in the SSSE3 Q8_0 dot product | `dbd7cbe21` | see below | see below | With 2x2 on: prefetch 0 gave 36.43 / 11.63, 32 gave 35.90 / 12.71 (-1.5% pp, +9.3% tg). |
| SSSE3 2x2 Q8_0 kernel for dense `MUL_MAT` | `364de923e` | 35.68 -> 35.92 | 12.02 -> 12.57 | Combined with prefetch 16. Each weight block is loaded once for two activation rows. |
| SSSE3 2x2 Q8_0 kernel for expert `MUL_MAT_ID` | `a2243e1ca` | 35.90 -> 38.40 | 12.71 -> 12.70 | +7.0% pp, no change in tg. |
| SSE2 sigmoid in gated HC_PRE | `33cc53f6d` | 38.40 -> 39.78 | 12.70 -> 12.88 | +3.6% pp, +1.4% tg. |
| Split gated delta net state rows across threads | `4948e3ac8` | 39.78 -> 40.51 | 12.88 -> 13.00 | +1.8% pp, +0.9% tg. Helps when a node has more threads than heads (8 heads, 16 threads per node here). |
| Even tensor split for the Qwen4 HC low-rank weights | `a10822187` | 45.62 -> 46.62 | 13.59 -> 14.26 | +2.2% pp, +4.9% tg. The 256 HC low-rank rows were split with 128-row granularity, so 2 of 4 nodes got no rows. |
| SSE2 2x2 BF16 kernel for `MUL_MAT` | `10d59788e` | 46.62 -> 47.58 | 14.26 -> 14.27 | +2.1% pp. `MUL_MAT:bf16` went from 394 to 182 ms per pp512 graph. |
| Reduce-scatter + all-gather for large NUMA all-reduces | `8d6d54021` | 47.53 -> 53.01 | 14.29 -> 14.26 | +11.5% pp, no change in tg. On 4 nodes, cross-socket writes drop from 3x to 1.5x the tensor size. Measured with `GGML_CPU_ALLREDUCE_RS_MIN` set very large to turn it off. |
| Split Qwen4 attention by Q heads over mirrored K/V | `100d618b5` | 53.01 -> 56.67 | 14.26 -> 14.84 | +6.9% pp, +4.1% tg. With 2 KV heads on 4 nodes, attention ran on only 2 nodes. Now K/V and the KV cache are mirrored and every node gets 4 Q heads. |
| Thread `RMS_NORM` over all rows | `512d49428` | 56.67 -> 57.34 | 14.84 -> 14.82 | +1.2% pp, no change in tg. The threads were split over dim 1 only, so the HC norm [n_embd, hc, T] used only hc threads per node. |

Last full measurement: **57.34 pp512 / 14.82 tg128**, against 35.68 / 12.02 before the prefetch and 2x2 changes. The HC index-division change and the upstream merge `68cef8f37` together moved the result from 40.51 / 13.00 to 45.62 / 13.59 (+12.6% pp, +4.5% tg). Their separate effects were not measured.

Notes:

- The SSE kernels are only used on x86 builds without AVX. AVX/AVX2 builds keep their existing code paths.
- For comparison, one CPU device with `numactl --interleave=all --numa numactl` (no tensor split) on the current build gave 65.91 / 3.36 at 32 threads and 69.70 / 2.95 at 64 threads. At 64 threads, tensor split is about 5.0x faster for decode, but the single device is about 22% faster for prompt processing (69.70 against 57.34). The single-device number was measured before the `RMS_NORM` change.
- To check correctness: `test-backend-ops -o MUL_MAT_ID`, `-o GATED_DELTA_NET`, `-o DSV4_HC_PRE` and `-o DSV4_HC_POST`, and `test-llama-archs -a qwen4exp`.

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
