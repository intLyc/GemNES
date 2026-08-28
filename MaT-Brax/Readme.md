# MaT-Brax: Many-Task Brax Benchmark

**MaT-Brax** is designed for **Many-Task Reinforcement Learning (RL)** and **Evolutionary Multitasking**. It bridges the advanced global optimization capabilities of MATLAB-based Evolutionary Algorithms with **Google's Brax**, a differentiable physics engine powered by JAX.

This architecture allows for massive parallelization on hardware accelerators (GPUs/TPUs) while maintaining the flexibility of MATLAB for population management.

## 🚀 Key Features

* **JAX-Accelerated Physics**: Uses Brax to execute thousands of physics steps in parallel on a single GPU or CPU, offering orders-of-magnitude speedups over standard CPU simulators.
* **6 Continuous Control Tasks**: Includes high-dimensional locomotion environments: `Ant`, `Humanoid`, `HalfCheetah`, `Hopper`, `Walker2d`, and `Reacher`.
* **Welford’s Online Normalization**: Implements robust, real-time observation normalization (mean/std updates) within the JAX computation graph to ensure training stability.
* **Post-Training Pipeline**: Includes specialized Python scripts for:
    * **Fair Testing**: Evaluating agents on a global set of fixed seeds (`brax_final_test.py`).
    * **Visualization**: Rendering HTML/GIF animations of the learned behaviors (`brax_render.py`).

---

## 🛠️ Installation & Requirements

### 1. Python Environment
You must have a Python environment with JAX and Brax installed. **Python 3.10+** is recommended.

```bash
# Install JAX (CPU version shown; refer to JAX docs for CUDA/GPU support)
pip install --upgrade "jax[cpu]"

# Install Brax and data processing dependencies
pip install brax imageio scipy tqdm numpy
```

### 2. MATLAB Configuration (`pyenv`)

To enable MATLAB to call the JAX/Brax interface, you must configure the Python interpreter path within MATLAB.

Run the following in the MATLAB Command Window:

```matlab
% 1. Locate your Python executable (e.g., via 'where python' in terminal)
% Windows Example: 'C:\Users\Name\AppData\Local\Programs\Python\Python39\python.exe'
% Linux/Mac Example: '/usr/bin/python3'
py_path = '/usr/bin/python3'; 

% 2. Set the environment
pyenv('Version', py_path);

% 3. Verify loading
if count(py.sys.path, '') == 0
    insert(py.sys.path, int32(0), '');
end
disp('Python environment configured successfully.');

```

---

## Saving Trained Policies

The Python post-processing scripts (`brax_render.py` and `brax_final_test.py`) work independently from the training loop. They require `.mat` files containing the **Decision Variables (Weights)** and the **Normalizer Statistics (Mean/Std)** to reconstruct the agent.

The shared `HandlePolicySearchResult.m` utility under `MTO/Problems/Policy Search` performs this output for both `MaT_Brax` and `MaT_Gym`. The current MToP `Algorithm` base class already calls the utility. If you use an older or customized base class, add this call near the end of `notTerminated`, after updating the generation state and invoking the status callback:

```matlab
drawnow('limitrate');
Algo.Check_Status_Fn();

HandlePolicySearchResult(Algo, Prob);
```

Ensure that `MTO/Problems/Policy Search` is on the MATLAB path. The utility returns immediately for unrelated problems, prints the current best reward for every Brax task, and saves the final output once `Algo.FE >= Prob.maxFE`.

The generated files are:

* `<ProblemFolder>/Data/<AlgorithmName>/<AlgorithmName>_Dec_<timestamp>.mat`, containing the real-valued policy parameters as `Dec`.
* `<ProblemFolder>/Data/<AlgorithmName>/<AlgorithmName>_Normalizer_<timestamp>.mat`, containing observation mean/std and network architecture as `normalizer`.
