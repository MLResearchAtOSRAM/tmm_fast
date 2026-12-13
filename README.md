# tmm_fast

tmm_fast or transfer-matrix-method_fast is a lightweight package to speed up optical planar multilayer thin-film device computation. 
Typically, one is interested in computing the Reflection and/or Transmission of light through a multilayer thin-film depending on the 
wavelength and angle of incidence of the incoming light. The package is build on the [original tmm package](https://github.com/sbyrnes321/tmm) from sjbyrnes but quite a lot faster. Depending on the number of layers, wavelength range and angular range speed-ups of ~100x are possible. The physics behind the transfer matrix method can be studied in any textbook on optical devices or in [Multilayer optical calculations](https://arxiv.org/abs/1603.02720)
from Steven J. Byrnes.
More detailed information about the package and its applications can be found in [TMM-Fast: A Transfer Matrix Computation Package for Multilayer Thin-Film Optimization](https://arxiv.org/abs/2111.13667).

![overview](https://user-images.githubusercontent.com/83709614/169793015-0e8b214d-b6f2-4da2-9030-fd8a1ed5ef71.svg)<br/>
Figure 1: Overview about what you can do with this package.

<!-- GETTING STARTED -->
## Getting Started

To get a local copy up and running follow these steps:

### Installation

`tmm-fast` package requires `pytorch`, therefore it is better to install it first following [official instructions](https://pytorch.org/get-started/locally/).

Stable version from [pipy.org](https://pypi.org/project/tmm-fast/):

```sh
pip install tmm-fast
```

### Quickstart

The public API uses metres for layer thicknesses and wavelengths, and radians for angles:

```python
import numpy as np

from tmm_fast import coh_tmm

wavelengths = np.linspace(400e-9, 800e-9, 201)
angles = np.deg2rad([0, 30, 60])

# One stack: air / absorbing film / glass.
N = np.empty((1, 3, wavelengths.size), dtype=complex)
N[:, 0, :] = 1.0
N[:, 1, :] = 2.1 + 0.02j
N[:, 2, :] = 1.5
T = np.array([[np.inf, 120e-9, np.inf]])

result = coh_tmm("s", N, T, angles, wavelengths)
print(result["R"].shape)  # (1, 3, 201)
```

`R` and `T` contain reflected and transmitted power. For batched input their axes are
`[stack, angle, wavelength]`; the example therefore evaluates one stack at three angles and
201 wavelengths.

### Thickness sweeps with shared refractive indices

When only the thicknesses vary, reuse the single row of `N` from the example above.
Both `coh_tmm` and `inc_tmm` accept shared indices of shape `[1, layers, wavelengths]`
or `[1, layers]` for dispersionless materials.

```python
T = np.full((1024, 3), np.inf)
T[:, 1] = np.linspace(80e-9, 180e-9, len(T))
result = coh_tmm("s", N, T, angles, wavelengths)
print(result["R"].shape)  # (1024, 3, 201)
```

With common angles, each call computes the Snell and Fresnel quantities once
and broadcasts them across thickness rows. Per-stack angle grids still work.
For Torch inputs, gradients from all stacks accumulate into the shared `N`.
Pass one row of `N` per stack for independently varying materials or separate
index gradients. The solvers use the batch shape to select the shared path.

Latest version from [github.com](https://github.com/MLResearchAtOSRAM/tmm_fast):

```sh
pip install git+https://github.com/MLResearchAtOSRAM/tmm_fast
```

To work on `tmm_fast` itself, create the conda environment defined in [environment.yml](environment.yml).
It installs the runtime dependencies and the package itself in editable mode. The test and notebook
requirements are a separate `dev` dependency group, so they never reach anyone installing the
released package:

```sh
conda env create -f environment.yml
conda activate tmmfast
pip install --group dev
```

Conda chooses a PyTorch build for your machine. On Windows, activate the environment
or use `conda run -n tmmfast` so CUDA can find its runtime libraries. To verify GPU
support with a complex operation used by the solvers, run

```sh
conda run -n tmmfast python -c "import torch; print(torch.cuda.get_device_name()); print(torch.ones(1, device='cuda', dtype=torch.complex128).sin())"
```

Without conda, the same from a checkout:

```sh
pip install -e . --group dev
```

`--group` needs pip >= 25.1. Either way, `pytest tests/` then runs the suite.

### Solver benchmarks

The `dev` group includes pytest-benchmark. Regular test runs skip the benchmarks.
Run these commands from the repository root to save a baseline and compare a later run
on the same machine.

```sh
python -m pytest tests/test_performance.py --benchmark-only --benchmark-save=baseline
python -m pytest tests/test_performance.py --benchmark-only --benchmark-compare
```

`--benchmark-compare` uses the latest saved run in `.benchmarks/`. Select a particular
run with its ID, e.g. `--benchmark-compare=0006`. To time a subset, add a filter such
as `-k "mixed-coherence and torch and cuda"`. The existing
`--run-performance` flag and `TMM_FAST_RUN_PERFORMANCE=1` also enable benchmarks
alongside the regular tests.

The suite covers four coherent workloads, an incoherent stack and a mixed-coherence
stack. CPU and CUDA both run batches of 1, 4, 16 and 64 stacks. CUDA also runs
**128, 256, 512, 1024, 2048 and 4096** when memory permits. Each case uses one Torch thread,
two warmups and five timed solves. Torch inputs stay on the selected device. NumPy
timings include conversion and, on CUDA, transfers in both directions. Each CUDA
solve finishes before the timer stops.

Each workload runs with three refractive-index inputs. The original cases repeat
identical index rows for baseline compatibility. Cases ending in `-shared` supply
one row for the same thickness sweep. Cases ending in `-varying` also vary the
first interior layer's refractive index across stacks. Use `-k "shared and cuda"`
to time just the shared cases or `-k "not varying"` to compare repeated and shared inputs.

For batches above 64 the suite estimates memory from the largest completed batch
for the same workload and input type, or budgets 16 complex128 layer grids for an
isolated case. If the estimate exceeds 80% of free CUDA memory, the suite releases
unused cached blocks before warmup and checks again. It skips the case if the
estimate still exceeds that limit or a CUDA allocation fails. Use `-rs` to see skip reasons.

The pytest-benchmark tables group timings by workload and batch size. Use
`--benchmark-columns=median,rounds` for compact tables. The plugin's OPS counts
solver calls per second. The terminal summary and `tests/render_output/performance_summary.txt`
give one table per batch size, using median time per call.

| Metric | Calculation |
| --- | --- |
| Stacks/s | Batch size divided by median seconds |
| Points/s | Stacks/s × wavelengths × angles |
| Saved | Saved median divided by current median for the same pytest case |
| Shared | Repeated median divided by shared median for the same workload, batch, input type and device |
| GPU | CPU median divided by CUDA median with the same input type |
| NumPy | Percentage change in median time relative to Torch on the same device |
| Gain | Stacks/s divided by stacks/s at batch 1 for the same workload, device and input type |
| Efficiency | Gain divided by batch size, expressed as a percentage |

A dash indicates no matching comparison. For each CUDA workload and input type,
the summary reports peak throughput and the first batch from which all measured
rates stay within 5% of that peak. This plateau estimate requires at least two
larger measured batches. The regression check uses the original sweep through 64
and requires the best batched rate to reach two thirds of the single-stack rate.

The same directory contains `performance_results.csv` with these metrics and peak
CUDA allocations in bytes, `performance_samples.csv` with individual timings, and
plots of runtime, throughput, NumPy overhead and GPU speedup. The plot filenames
use the same `-shared` and `-varying` suffixes as the benchmark cases.

## Unified functionality of tmm_fast: Sponge PyTorch functionality for free
Parallelized computation of reflection and transmission for coherent light spectra that traverse
a bunch of multilayer thin-films with dispersive materials.
This package is essentially build on Pytorch and its related functionalities such as GPU accelerations and Autograd.
It naturally allows for:
 - GPU accelerated computations
 - To compute gradients regarding the multilayer thin-film (i.e. N, T) thanks to Pytorch Autograd
 - Vectorized computations, i.e. using Einstein summation convention

In general, tmm_fast is a lightweight package to speed up the computations of reflection and transmission of optical planar multilayer thin-films by vectorization regarding
- a set of multilayer thin-films consisting of various layers of particular material and thickness,
- a set of wavelengths, and
- a set of incident angles.
 
### For old guards: Numpy is fully supported
All of the inputs can also be a numpy array format instead of torch tensors.
However, all internal computations are processed via PyTorch and thus the output data is converted back to numpy arrays again.
Hence, the use of numpy input may increase computation time due to data type conversions.

### Benefits and conducted sanity checks, backgrounds
Depending on the number of thin films an their number of layers as well as the considered wavelengths that irradiate the thin film under particular angles of incident, the computation time can be decreased by 2-3 orders of magnitude.
This claim is supported by several cross-checks (https://arxiv.org/abs/2111.13667), conducted with the code provided by Steven J. Byrnes (https://arxiv.org/abs/1603.02720). Of course, the checks covered both, computational time and physical outputs.

The physics behind the transfer matrix method can be studied in any textbook on optical devices or related papers, e.g.
- Chapter on thin films in Microphotonics (http://www.photonics.intec.ugent.be/download/ocs129.pdf) by Dries Van Thourhout, Roel Baets (UGent) and Heidi Ottevaere (VUB)
- Multilayer optical computations (https://arxiv.org/abs/1603.02720) by Steven J. Byrnes
- The Fresnel Coefficient of Thin Film Multilayer Using Transfer Matrix Method (https://iopscience.iop.org/article/10.1088/1757-899X/518/3/032026) by Zahraa Hummam Mohammed

# gym-multilayerthinfilm

The proposed OpenAI/Farama-Foundation gymnasium environment utilizes the parallelized transfer-matrix method (TMM-Fast) to implement the optimization of multi-layer thin films as parameterized Markov decision processes. A very intuitive example is provided in example_gym.py.
Whereas the contained physical methods are well-studied and known since decades, the contribution of this code lies the transfer to an OpenAI/Farama-Foundation gymnasium environment. The intention is to enable AI researchers without optical expertise to solve the corresponding parameterized Markov decision processes. Due to their structure, the solution of such problems is still an active field of research in the AI community.<br/>
The publication [Parameterized Reinforcement learning for Optical System Optimization](https://iopscience.iop.org/article/10.1088/1361-6463/abfddb) used a related environment.

## Getting started
To get started you can do the example py-files for tmm (example_tmm.py) or the gymnasium environment (example_gym.py)!

## Multi-layer thin films meet parameterized reinforcement learning
Reinforcement learning is an area of machine learning concerned with how intelligent agents ought to take actions in an environment in order to maximize the notion of reward. The code to be published implements such an environment for the optimization of multi-layer thin films.
In principle, the proposed code allows to execute actions taken by an agent. These actions determine which material and with which thickness to stack next, thereby consecutively forming a multi-layer thin film as illustrated in Figure 1. Such a multilayer thin-film exhibits optical characteristics. By comparison between the actual and user-defined desired characteristics, a notion of numeric reward is computed based on which the agent learns to distinguish between good and bad design choices. Due to its physical and mathematical structure, the optimization of multi-layer thin film remains a challenging and thus still active field of research in the scientific community. As such it gained recent attention in many publications. Therefore, naturally the need for a standardized environment arises to make the corresponding research more trustful, comparable and consistent.

![image](https://user-images.githubusercontent.com/83709614/127179171-bc7e8fe5-bd83-4125-a84f-12a9e16c3150.png)<br/> 
Figure 2: Principal idea of an OpenAI/Farama-Foundation gymnasium environment. The agent takes an action that specifies the material and thickness of the layer to stack next. The environment implements the multi-layer thin film generation as consecutive conduction of actions and assigns a reward to a proposed multi-layer thin film based on how close the actual (solid orange line) fulfils a desired (dashed orange line) characteristic. The made experience is used to adapt the taken actions made in order to increase the reward and thus generate more and more sophisticated multi-layer thin films.

### Description of key features
The environment can include<br/> 
•	cladding of the multi-layer thin film (e.g. substrate and ambient materials),<br/>
•	dispersive and dissipative materials,<br/>
•	spectral and angular optical behavior of multi-layer thin films (See figure 3),<br/>
•	… and many more.<br/>

The environment class allows to <br/>
•	conduct so-called parameterized actions (See publication) that define a multi-layer thin film,<br/>
•	evaluate the generated thin film given a desired optical response, and<br/>
•	render the results (See figure 3). <br/>

In general, the comprehensive optimization of multi-layer thin films in regards of optical response encompasses <br/>
•	the number of layers (integer),<br/>
•	the thickness of each layer (float),<br/>
•	the material of each layer (categorical, integer).<br/>

![image](https://user-images.githubusercontent.com/83709614/127179200-16aaf611-ad17-4082-a47f-d933ba7cbc83.png)<br/> 
Figure 3: Rendered output of the environment. Reflectivity (left) over angle of incidence and spectrum of a multi-layer thin film (right). Here, the stack features four layers and each layer’s material was chosen from a set of eight alternatives. The reward is computed based on a desired reflectivity, which is one for each angle and wavelength, but not displayed in this figure.


# Citing
If you use the code from this repository for your projects, please cite <br/>
[TMM-Fast: A Transfer Matrix Computation Package for Multilayer Thin-Film Optimization](https://doi.org/10.1364/JOSAA.450928) or/and<br/>
[Parameterized reinforcement learning for optical system optimization](https://iopscience.iop.org/article/10.1088/1361-6463/abfddb) in your publications.
