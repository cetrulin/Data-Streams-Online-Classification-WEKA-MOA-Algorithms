# iGNGSVM & OI-SVM (Legacy MOA 2012 / Weka)

[![CI](https://github.com/cetrulin/Data-Streams-Online-Classification-WEKA-MOA-Algorithms/actions/workflows/ci.yml/badge.svg)](https://github.com/cetrulin/Data-Streams-Online-Classification-WEKA-MOA-Algorithms/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Legacy MOA 2012 (`weka.core.Instance`, `moa.options.*`) and Weka 3.7 implementations used in:

> Andres L. Suarez-Cetrulo, Alejandro Cervantes. *Incremental online learning in non-stationary environments with Support Vector Machines and Growing Neural Gas*. Neurocomputing, 265:155-168, 2017. DOI: [10.1016/j.neucom.2016.12.093](https://doi.org/10.1016/j.neucom.2016.12.093).

For **MOA 2024.07** and **CapyMOA** (`com.yahoo.labs.samoa.instances.Instance`), use the maintained ports of `moa.classifiers.igngsvm.IGNGSVM` and `moa.clusterers.gng.GNG` in [cetrulin/groch-moa](https://github.com/cetrulin/groch-moa).

## Components

- **iGNGSVM** (`moa/classifiers/igngsvm/IGNGSVM.java`): Incremental Growing Neural Gas Support Vector Machine combining per-class GNG prototype reduction, optional SMOTE class balancing, Support Vector inheritance (`-e 0` post-GNG `iGNGSVM1`, `-e 1` pre-GNG `iGNGSVM2`), Wilson's Edited Nearest-Neighbor pruning, and Weka `LibSVM` (or `SMO`).
- **GNG** (`moa/classifiers/igngsvm/gng/{GNG,GUnit,GEdge}.java`): Growing Neural Gas topology learner ([Fritzke, 1995](https://papers.nips.cc/paper/893-a-growing-neural-gas-network-learns-topologies.pdf)) with cycle-free serialization.
- **WilsonEditing** (`weka/filters/supervised/instance/WilsonEditing.java`): Weka supervised instance filter implementing Wilson's Edited Nearest-Neighbor noise pruning ([Wilson, 1972](https://doi.org/10.1109/TSMC.1972.4309137)) in full-population (`-J 0`) and inherited-subpopulation (`-J 1`) modes.
- **OISVM** (`moa/classifiers/oisvm/OISVM.java`): Online Incremental Learning Support Vector Machine ([Zheng et al., ICANN 2010](https://doi.org/10.1007/978-3-642-15822-3_9)) backed by `moa/classifiers/ilvq/ILVQ.jar` and `libsvm.jar` (originally compared in [http://hdl.handle.net/10016/19258](http://hdl.handle.net/10016/19258)).
- **Evaluation Helpers**: `moa/tasks/EvaluateChunksTwoFiles.jar` and `run_example.sh` showing an `EvaluateInterleavedTestThenTrain` sweep with MOA's standard `WindowClassificationPerformanceEvaluator`. Third-party licensing details for `libsvm.jar` (BSD-3-Clause) are listed in `NOTICE`.
