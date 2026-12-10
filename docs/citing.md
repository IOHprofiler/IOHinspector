# Citing

If you use IOHinspector in your research, please cite the paper that introduces it:

> Diederick Vermetten, Jeroen Rook, Oliver L. Preuß, Jacob de Nobel, Carola Doerr, Manuel
> López-Ibáñez, Heike Trautmann, Thomas Bäck. MO-IOHinspector: Anytime Benchmarking of
> Multi-objective Algorithms Using IOHprofiler. In Evolutionary Multi-Criterion Optimization
> (EMO 2025), Lecture Notes in Computer Science, pages 242–256. Springer, 2025.
> <https://doi.org/10.1007/978-981-96-3506-1_17>

```bibtex
@inproceedings{vermetten2025moiohinspector,
  title     = {{MO-IOHinspector}: Anytime Benchmarking of Multi-objective Algorithms Using {IOHprofiler}},
  author    = {Vermetten, Diederick and Rook, Jeroen and Preu{\ss}, Oliver L. and de Nobel, Jacob and
               Doerr, Carola and L{\'o}pez-Ib{\'a}{\~n}ez, Manuel and Trautmann, Heike and B{\"a}ck, Thomas},
  booktitle = {Evolutionary Multi-Criterion Optimization},
  series    = {Lecture Notes in Computer Science},
  pages     = {242--256},
  publisher = {Springer},
  year      = {2025},
  doi       = {10.1007/978-981-96-3506-1_17}
}
```

Please also give the version you used; `iohinspector.__version__` gives it.

IOHinspector is part of the IOHprofiler framework, and implements the analyses of IOHanalyzer. When you
use those, please also cite IOHanalyzer:

> Hao Wang, Diederick Vermetten, Furong Ye, Carola Doerr, Thomas Bäck. IOHanalyzer: Detailed
> Performance Analyses for Iterative Optimization Heuristics. ACM Transactions on Evolutionary
> Learning and Optimization 2(1), 2022.

The [definitions](definitions/index.md) list the papers behind each metric
([references](definitions/references.md)); cite the ones you rely on, such as the Deep Statistical
Comparison for the DSC functions and the original EAF papers for the attainment functions.

## Acknowledgments

IOHinspector was established as a collaboration between Diederick Vermetten, Jeroen Rook, Oliver L.
Preuß, Jacob de Nobel, Carola Doerr, Manuel López-Ibáñez, Heike Trautmann and Thomas Bäck.
