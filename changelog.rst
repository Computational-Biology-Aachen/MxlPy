Changelog
=========

Unreleased
----------

Changed
~~~~~~~

- The default integrator is ``Auto``: ``Native`` (CVODE BDF) if it can compile
  the model, else Assimulo, Sundials or Scipy as before. With Native installed,
  events work with the default integrator, and derivatives with ``method="auto"``
  use compiled discrete adjoints. The first solve of each model structure
  compiles it.
- ``partial(DefaultIntegrator, maxncf=...)`` and other solver-specific options no
  longer work; name the integrator, e.g. ``partial(Sundials, maxncf=10)``.

Fixed
~~~~~

- ``Native`` gave wrong forward sensitivities for time points that are a view,
  e.g. ``times[::2]`` (llvm backend).
- ``Native``'s adjoints of scenarios and op trees gave a zero gradient for network
  weights of hidden-state blocks.
- ``Native`` rejected correct compiled derivatives of models with states close
  to zero, and fell back to much slower methods.
- With a discrete adjoint that fails, ``method="auto"`` now uses forward
  sensitivities for small problems instead of the continuous adjoint.
