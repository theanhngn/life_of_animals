# Life of Animals

An agent-based Python simulation of rabbits, foxes and grass. The animation lets a viewer follow individual animals through successive generations and observe how a local encounter changes the population.

## Reading the model

Start in [alife.py](alife.py). The simulation maintains a shared habitat and updates its inhabitants over time. A useful experiment is to hold the initial populations fixed and vary grass growth, then compare when rabbits first run short of food across several runs.

## Original command-line interface

The seven positional inputs are grass growth rate, fox parameter k, habitat size, fox count, rabbit count, fox distance and rabbit distance. An illustrative invocation from the project root is shown below.


```bash
python -m pip install numpy matplotlib seaborn
python alife.py 0.1 10 50 5 25 2 1
```

**Reproduction status.** The submitted file contains copied footer text at the end that prevents Python from parsing it. Remove the footer in a working copy before running. Check the parameter assignments before comparing runs, since local assignments can leave the model defaults unchanged. The history attribute also shadows a method of the same name.

The intended output is an animated view of the habitat. Update order and random initialization can affect the trajectory. The rules are an exercise in simulation and visualization, with no calibration to wildlife data.

**Course project team** · Anh Nguyen, Ai Hsiao, Tung Giang and Aayush Joshipura. The model, animation and command-line interface are credited jointly.
