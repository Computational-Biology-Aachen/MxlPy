# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Export model to latex."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import sympy
from wadler_lindig import pformat

from mxlpy.meta.sympy_tools import fn_to_sympy_expr, list_of_symbols
from mxlpy.types import Derived, InitialAssignment, Mechanism, RateFn

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mxlpy import KineticModelBuilder
    from mxlpy._hidden_states import HiddenStatesSummary

__all__ = [
    "TexExport",
    "TexReaction",
    "TexTerm",
    "apply_corrections",
    "default_init",
    "generate_latex_code",
    "get_model_tex_diff",
    "hidden_states_lhs_tex",
    "hidden_states_rhs_tex",
    "hidden_states_table_tex",
    "hidden_states_term_tex",
    "to_tex_export",
]

cdot = r"\cdot"
empty_set = r"\emptyset"
left_right_arrows = r"\xleftrightharpoons{}"
right_arrow = r"\xrightarrow{}"
newline = r"\\" + "\n"
floatbarrier = r"\FloatBarrier"


def default_init[T1, T2](d: dict[T1, T2] | None) -> dict[T1, T2]:
    """Return empty dict if d is None.

    Parameters
    ----------
    d
        Dictionary to check

    Returns
    -------
    dict
        Original dictionary if not None, otherwise an empty dictionary

    Examples
    --------
    >>> default_init(None)
    {}
    >>> default_init({"key": "value"})
    {'key': 'value'}

    """
    return {} if d is None else d


def _gls_short_and_full(s: str) -> str:
    return rf"\acrfull{{{s}}}"


def _rename_latex(s: str) -> str:
    if s[0].isdigit():
        s = s[1:]
        if s[0] == "-":
            s = s[1:]
    return (
        s.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace("*", "")
    )


def _escape_non_math(s: str) -> str:
    return s.replace("_", r"\_")


def _name_to_latex(s: str) -> str:
    return _escape_non_math(_rename_latex(s))


def _sympy_to_latex(
    expr: sympy.Expr, symbol_names: Mapping[sympy.Symbol, str] | None = None
) -> str:
    return sympy.latex(
        expr,
        fold_frac_powers=True,
        fold_func_brackets=True,
        fold_short_frac=True,
        mul_symbol="dot",
        symbol_names={} if symbol_names is None else dict(symbol_names),
    )


def _fn_to_expr(
    fn: Callable,
    *,
    origin: str,
    arg_names: list[str],
    long_name_cutoff: int,
) -> tuple[sympy.Expr | None, dict[str, str]]:
    tex_names = [_mathrm(_name_to_latex(i)) for i in arg_names]
    long_names = (
        k
        for k, k_orig in zip(tex_names, arg_names, strict=True)
        if len(k_orig) >= long_name_cutoff
    )
    replacements = {k: _name_to_latex(f"_x{i}") for i, k in enumerate(long_names)}

    expr = fn_to_sympy_expr(
        fn,
        origin=origin,
        model_args=list_of_symbols([replacements.get(k, k) for k in tex_names]),
    )
    return expr, replacements


def _fn_to_latex(
    fn: Callable,
    *,
    origin: str,
    arg_names: list[str],
    long_name_cutoff: int,
) -> tuple[str, dict[str, str]]:
    expr, replacements = _fn_to_expr(
        fn, origin=origin, arg_names=arg_names, long_name_cutoff=long_name_cutoff
    )
    if expr is None:
        return rf"\textcolor{{red}}{{{origin}}}", replacements
    return _sympy_to_latex(expr), replacements


###############################################################################
# Terms and hidden-state blocks
###############################################################################


def apply_corrections(
    base: sympy.Expr,
    corrections: Sequence[tuple[sympy.Expr, Mechanism]],
    *,
    origin: str,
) -> sympy.Expr:
    """`base` with the terms acting on it, in order.

    `"additive"` adds the term, `"relative"` multiplies by `1 + term`, a
    callable mechanism is written out symbolically (a red placeholder if it
    can't be parsed).

    Parameters
    ----------
    base
        The mechanistic value, e.g. a rate or a sum of stoichiometric fluxes
    corrections
        `(term, mechanism)` pairs, each acting on the value so far
    origin
        Name of the target, for error messages

    Returns
    -------
    sympy.Expr
        The corrected value

    """
    for term, mechanism in corrections:
        if mechanism.name == "additive":
            base = cast(sympy.Expr, base + term)
        elif mechanism.name == "relative":
            base = cast(sympy.Expr, base * (1 + term))
        else:
            combined = fn_to_sympy_expr(
                mechanism.fn, origin=f"{origin} mechanism", model_args=[base, term]
            )
            base = (
                sympy.Symbol(rf"\textcolor{{red}}{{{_name_to_latex(origin)}}}")
                if combined is None
                else combined
            )
    return base


def _block_tex(name: str) -> str:
    return _mathrm(_name_to_latex(name))


def hidden_states_term_tex(summary: HiddenStatesSummary, target: str) -> str:
    """Term of a hidden-state block on one target.

    `s^b_x (W_b h_b)_x`, `s^b_x NN_b(u_b / s^b_u)_x` without hidden states,
    times the block's scale parameter if it has one.
    """
    b, t = _block_tex(summary.name), _block_tex(target)
    if summary.n_hidden > 0:
        readout = rf"\left(W_{{{b}}}\, h_{{{b}}}\right)_{{{t}}}"
    else:
        readout = (
            rf"\mathrm{{NN}}_{{{b}}}\left(u_{{{b}}} / s^{{{b}}}_{{u}}\right)_{{{t}}}"
        )
    scale = "" if summary.scale is None else rf"{_block_tex(summary.scale)} \cdot "
    return rf"{scale}s^{{{b}}}_{{{t}}}\, {readout}"


def hidden_states_lhs_tex(summary: HiddenStatesSummary) -> str:
    """`dh_b/dt`."""
    return rf"\frac{{d h_{{{_block_tex(summary.name)}}}}}{{dt}}"


def hidden_states_rhs_tex(summary: HiddenStatesSummary) -> str:
    """`NN_b(u_b / s^b_u, h_b)`: the block's network as one function."""
    b = _block_tex(summary.name)
    return (
        rf"\mathrm{{NN}}_{{{b}}}\left(u_{{{b}}} / s^{{{b}}}_{{u}},\, h_{{{b}}}\right)"
    )


def _numbers(values: Sequence[float]) -> str:
    return ", ".join(f"{v:.4g}" for v in values)


def _names(names: Sequence[str]) -> str:
    return ", ".join(_block_tex(i) for i in names)


def hidden_states_table_tex(summary: HiddenStatesSummary) -> str:
    """Structure of a hidden-state block as a `tabular`, without its weights."""
    b = _block_tex(summary.name)
    mechanism = summary.mechanism.name or "custom"
    activations = ", ".join(a or "linear" for a in summary.activations)
    h0 = [
        r"\text{assigned}" if isinstance(v, InitialAssignment) else f"{v:.4g}"
        for v in summary.h0.values()
    ]
    rows = [
        (rf"Inputs $u_{{{b}}}$", f"${_names(summary.inputs)}$"),
        (
            rf"Input scales $s^{{{b}}}_{{u}}$",
            f"${_numbers(list(summary.input_scales.values()))}$",
        ),
        ("Targets", f"${_names(summary.targets)}$"),
        (
            rf"Output scales $s^{{{b}}}$",
            f"${_numbers(list(summary.output_scales.values()))}$",
        ),
        ("Mechanism", mechanism),
    ]
    if summary.scale is not None:
        rows.append(("Scale", f"${_block_tex(summary.scale)}$"))
    if summary.n_hidden > 0:
        rows[:0] = [(rf"Hidden states $h_{{{b}}}$", f"${_names(summary.states)}$")]
        rows.append((rf"$h_{{{b}}}(0)$", f"${', '.join(h0)}$"))
    rows.extend(
        [
            (
                "Layer sizes",
                "$" + r" \to ".join(str(i) for i in summary.layer_sizes) + "$",
            ),
            ("Activations", activations),
            ("Weights", str(summary.n_weights)),
        ]
    )
    body = "\n".join(rf"    {k} & {v} \\" for k, v in rows)
    return (
        "\\begin{tabular}{ll}\n"
        rf"    \multicolumn{{2}}{{l}}{{Hidden-state block ${b}$}} \\"
        "\n"
        "    \\hline\n"
        f"{body}\n"
        "\\end{tabular}"
    )


def _table(
    headers: list[str],
    rows: list[list[str]],
    n_columns: int,
    label: str,
    short_desc: str,
    long_desc: str,
) -> str:
    columns = "|".join(["c"] * n_columns)
    tab = "    "

    return "\n".join(
        [
            r"\begin{longtable}" + f"{{{columns}}}",
            tab + " & ".join(headers) + r" \\",
            tab + r"\hline",
            tab + r"\endhead",
        ]
        + [tab + " & ".join(i) + r" \\" for i in rows]
        + [
            tab + rf"\caption[{short_desc}]{{{long_desc}}}",
            tab + rf"\label{{table:{label}}}",
            r"\end{longtable}",
        ]
    )


def _label(content: str) -> str:
    return rf"\label{{{content}}}"


def _subsection_(s: str) -> str:
    # depth = 2
    return floatbarrier + rf"\subsection*{{{s}}}"


def _subsubsection(s: str) -> str:
    # depth = 3
    return floatbarrier + rf"\subsubsection{{{s}}}"


def _mathrm(s: str) -> str:
    return rf"\mathrm{{{s}}}"


def _clearpage() -> str:
    return r"\clearpage"


def _latex_align(items: list[str]) -> str:
    return rf"""\begin{{align*}}
{"\n".join(items)}
\end{{align*}}"""


def _latex_list_as_sections(
    rows: list[tuple[str, str]], sec_fn: Callable[[str], str]
) -> str:
    return "\n\n".join(
        [
            "\n".join(
                (
                    sec_fn(_name_to_latex(name)),
                    content,
                )
            )
            for name, content in rows
        ]
    )


def _replacements_in_align(replacements: dict[str, str]) -> str:
    reps = "\n".join(rf"&\qquad {v} :: {k} \\" for k, v in replacements.items())

    return rf"""&\quad \mathrm{{with}}\\
{reps}\\"""


def _diff_eq(name: str) -> str:
    return rf"\frac{{d{name}}}{{dt}}"


def _stoichs_to_expr(
    stoichs: Mapping[str, float | Derived],
    long_name_cutoff: int,
) -> tuple[sympy.Expr, dict[str, str]]:
    replacements = {}
    expr = sympy.Integer(0)

    for rxn_name, rxn_stoich in stoichs.items():
        rxn_name = _name_to_latex(rxn_name)  # noqa: PLW2901

        if isinstance(rxn_stoich, Derived):
            arg_names = [_mathrm(_name_to_latex(i)) for i in rxn_stoich.args]
            long_names = (
                k
                for k, k_orig in zip(arg_names, rxn_stoich.args, strict=True)
                if len(k_orig) >= long_name_cutoff
            )
            replacements.update(
                {
                    k: _name_to_latex(f"_x{i}")
                    for i, k in enumerate(long_names, len(replacements))
                }
            )
            sympy_fn = fn_to_sympy_expr(
                rxn_stoich.fn,
                origin=rxn_name,
                model_args=list_of_symbols([replacements.get(k, k) for k in arg_names]),
            )
            expr = expr + sympy_fn * sympy.Symbol(rxn_name)  # type: ignore
        else:
            expr = expr + rxn_stoich * sympy.Symbol(rxn_name)  # type: ignore

    return cast(sympy.Expr, expr.subs(1.0, 1).simplify()), replacements


def _fns_align(fns: Mapping[str, Derived | TexTerm], *, long_name_cutoff: int) -> str:
    rows = []
    for k, v in sorted(fns.items()):
        fn_str, repls = _fn_to_latex(
            v.fn,
            origin=k,
            arg_names=v.args,
            long_name_cutoff=long_name_cutoff,
        )
        rows.append(f"    {_mathrm(_name_to_latex(k))} &= {fn_str} \\\\")
        if repls:
            rows.append(_replacements_in_align(repls))
    return _latex_align(rows)


@dataclass
class TexReaction:
    """Collection for reaction.

    Parameters
    ----------
    fn
        Rate function for the reaction
    args
        List of argument names for the rate function

    Examples
    --------
    >>> def rate_fn(k, s): return k * s
    >>> reaction = TexReaction(fn=rate_fn, args=["k1", "S"])
    >>> reaction.fn(0.1, 1.0)
    0.1

    """

    fn: RateFn
    args: list[str]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass
class TexTerm:
    """Collection for a term.

    Parameters
    ----------
    fn
        Function of the term value
    args
        Argument names of `fn`
    target
        Variable or reaction the term acts on
    mechanism
        How the term combines with its target

    """

    fn: RateFn
    args: list[str]
    target: str
    mechanism: Mechanism

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass
class TexExport:
    """Container for LaTeX export.

    This class handles the conversion of model components to LaTeX format
    for exporting models as LaTeX documents.

    Parameters
    ----------
    parameters
        Dictionary of parameter names and their values
    variables
        Dictionary of variable names and their initial values
    derived
        Dictionary of derived variables and their definitions
    reactions
        Dictionary of reaction names and their rate functions
    diff_eqs
        Stoichiometry of every reaction on each variable, by variable
    terms
        Terms by name, shown with their mechanism on their target
    hidden_states
        Hidden-state blocks, shown as one network each

    Examples
    --------
    >>> parameters = {"k1": 0.1, "k2": 0.2}
    >>> variables = {"S": 1.0, "P": 0.0}
    >>> derived = {"total": Derived(fn=lambda s, p: s + p, args=["S", "P"])}
    >>> reactions = {"v1": TexReaction(fn=lambda k, s: k*s, args=["k1", "S"])}
    >>> stoich = {"v1": {"S": -1, "P": 1}}
    >>> tex = TexExport(parameters, variables, derived, reactions, stoich)
    >>> latex_doc = tex.export_document(author="User", title="My Model")

    """

    parameters: dict[str, float]
    variables: dict[str, float]
    derived: dict[str, Derived]
    reactions: dict[str, TexReaction]
    diff_eqs: dict[str, Mapping[str, float | Derived]]
    terms: dict[str, TexTerm] = field(default_factory=dict)
    hidden_states: list[HiddenStatesSummary] = field(default_factory=list)

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    @staticmethod
    def _diff_parameters(
        p1: dict[str, float],
        p2: dict[str, float],
    ) -> dict[str, float]:
        return {k: v for k, v in p2.items() if k not in p1 or p1[k] != v}

    @staticmethod
    def _diff_variables(p1: dict[str, float], p2: dict[str, float]) -> dict[str, float]:
        return {k: v for k, v in p2.items() if k not in p1 or p1[k] != v}

    @staticmethod
    def _diff_derived(
        p1: dict[str, Derived],
        p2: dict[str, Derived],
    ) -> dict[str, Derived]:
        return {k: v for k, v in p2.items() if k not in p1 or p1[k] != v}

    @staticmethod
    def _diff_reactions(
        p1: dict[str, TexReaction],
        p2: dict[str, TexReaction],
    ) -> dict[str, TexReaction]:
        return {k: v for k, v in p2.items() if k not in p1 or p1[k] != v}

    def __sub__(self, other: object) -> TexExport:
        """Return difference of two tex exports.

        Parameters
        ----------
        other
            Another TexExport instance to compare with

        Returns
        -------
        TexExport
            A new TexExport containing only the elements that differ

        Examples
        --------
        >>> tex1 = TexExport({"k": 1.0}, {}, {}, {}, {})
        >>> tex2 = TexExport({"k": 2.0}, {}, {}, {}, {})
        >>> diff = tex1 - tex2
        >>> diff.parameters
        {'k': 2.0}

        """
        if not isinstance(other, TexExport):
            raise TypeError

        return TexExport(
            parameters=self._diff_parameters(self.parameters, other.parameters),
            variables=self._diff_variables(self.variables, other.variables),
            derived=self._diff_derived(self.derived, other.derived),
            reactions=self._diff_reactions(self.reactions, other.reactions),
            diff_eqs={
                k: v for k, v in other.diff_eqs.items() if self.diff_eqs.get(k, {}) != v
            },
            terms={
                k: v
                for k, v in other.terms.items()
                if k not in self.terms or self.terms[k] != v
            },
            hidden_states=[
                b for b in other.hidden_states if b not in self.hidden_states
            ],
        )

    def rename_with_glossary(self, gls: dict[str, str]) -> TexExport:
        """Rename all elements according to glossary.

        Parameters
        ----------
        gls
            Dictionary mapping original names to glossary names

        Returns
        -------
        TexExport
            A new TexExport with renamed elements

        Examples
        --------
        >>> tex = TexExport({"k": 1.0}, {"S": 1.0}, {}, {}, {})
        >>> renamed = tex.rename_with_glossary({"k": "rate", "S": "substrate"})
        >>> renamed.parameters
        {'rate': 1.0}
        >>> renamed.variables
        {'substrate': 1.0}

        """

        def _add_gls_if_found(k: str) -> str:
            if (new := gls.get(k)) is not None:
                return _gls_short_and_full(new)
            return k

        return TexExport(
            parameters={gls.get(k, k): v for k, v in self.parameters.items()},
            variables={gls.get(k, k): v for k, v in self.variables.items()},
            derived={
                gls.get(k, k): Derived(fn=v.fn, args=[gls.get(i, i) for i in v.args])
                for k, v in self.derived.items()
            },
            reactions={
                _add_gls_if_found(k): TexReaction(
                    fn=v.fn,
                    args=[gls.get(i, i) for i in v.args],
                )
                for k, v in self.reactions.items()
            },
            diff_eqs={
                _add_gls_if_found(k): {gls.get(k2, k2): v2 for k2, v2 in v.items()}
                for k, v in self.diff_eqs.items()
            },
            terms={
                gls.get(k, k): TexTerm(
                    fn=v.fn,
                    args=[gls.get(i, i) for i in v.args],
                    target=_add_gls_if_found(v.target),
                    mechanism=v.mechanism,
                )
                for k, v in self.terms.items()
            },
            hidden_states=[
                replace(
                    b,
                    states=[gls.get(i, i) for i in b.states],
                    inputs=[gls.get(i, i) for i in b.inputs],
                    input_scales={gls.get(k, k): v for k, v in b.input_scales.items()},
                    # matched against the renamed reactions and diff_eqs
                    targets=[_add_gls_if_found(i) for i in b.targets],
                    output_scales={
                        _add_gls_if_found(k): v for k, v in b.output_scales.items()
                    },
                    scale=None if b.scale is None else gls.get(b.scale, b.scale),
                    h0={gls.get(k, k): v for k, v in b.h0.items()},
                )
                for b in self.hidden_states
            ],
        )

    def _corrections(
        self, target: str
    ) -> tuple[list[tuple[sympy.Expr, Mechanism]], dict[sympy.Symbol, str]]:
        """Terms acting on `target` in order: user terms, then blocks."""
        corrections: list[tuple[sympy.Expr, Mechanism]] = [
            (sympy.Symbol(_mathrm(_name_to_latex(k))), v.mechanism)
            for k, v in self.terms.items()
            if v.target == target
        ]
        names: dict[sympy.Symbol, str] = {}
        for block in self.hidden_states:
            if target in block.targets:
                sym = sympy.Symbol(f"__hidden_states_{block.name}_{target}")
                names[sym] = hidden_states_term_tex(block, target)
                corrections.append((sym, block.mechanism))
        return corrections, names

    def export_variables(self) -> str:
        """Export variables as LaTeX table.

        Returns
        -------
        str
            LaTeX code for variables table

        Examples
        --------
        >>> tex = TexExport({}, {"S": 1.0, "P": 0.5}, {}, {}, {})
        >>> latex = tex.export_variables()
        >>> "Model variables" in latex
        True

        """
        return _table(
            headers=["Model name", "Initial concentration"],
            rows=[
                [
                    _name_to_latex(k),
                    f"{v:.2e}",
                ]
                for k, v in self.variables.items()
            ],
            n_columns=2,
            label="model-vars",
            short_desc="Model variables",
            long_desc="Model variables",
        )

    def export_parameters(self) -> str:
        """Export parameters as LaTeX table.

        Returns
        -------
        str
            LaTeX code for parameters table

        Examples
        --------
        >>> tex = TexExport({"k1": 0.1, "k2": 0.2}, {}, {}, {}, {})
        >>> latex = tex.export_parameters()
        >>> "Model parameters" in latex
        True

        """
        return _table(
            headers=["Parameter name", "Parameter value"],
            rows=[
                [_name_to_latex(k), f"{v:.2e}"]
                for k, v in sorted(self.parameters.items())
            ],
            n_columns=2,
            label="model-pars",
            short_desc="Model parameters",
            long_desc="Model parameters",
        )

    def export_derived(
        self,
        long_name_cutoff: int = 10,
    ) -> str:
        """Export derived quantities as LaTeX equations.

        Parameters
        ----------
        long_name_cutoff
            Maximum length of argument names before they are shortened

        Returns
        -------
        str
            LaTeX code with derived quantity equations

        Examples
        --------
        >>> def sum_fn(x, y): return x + y
        >>> derived = {"total": Derived(fn=sum_fn, args=["S", "P"])}
        >>> tex = TexExport({}, {}, derived, {}, {})
        >>> latex = tex.export_derived()
        >>> "total" in latex
        True

        """
        return _fns_align(self.derived, long_name_cutoff=long_name_cutoff)

    def export_reactions(
        self,
        long_name_cutoff: int = 10,
    ) -> str:
        """Export reactions as LaTeX equations.

        Parameters
        ----------
        long_name_cutoff
            Maximum length of argument names before they are shortened

        Returns
        -------
        str
            LaTeX code with reaction rate equations

        Examples
        --------
        >>> def rate_fn(k, s): return k * s
        >>> reactions = {"v1": TexReaction(fn=rate_fn, args=["k1", "S"])}
        >>> tex = TexExport({}, {}, {}, reactions, {})
        >>> latex = tex.export_reactions()
        >>> "v1" in latex
        True

        """
        rows = []
        for k, v in sorted(self.reactions.items()):
            expr, repls = _fn_to_expr(
                v.fn,
                origin=k,
                arg_names=v.args,
                long_name_cutoff=long_name_cutoff,
            )
            corrections, names = self._corrections(k)
            fn_str = (
                rf"\textcolor{{red}}{{{k}}}"
                if expr is None
                else _sympy_to_latex(
                    apply_corrections(expr, corrections, origin=k), names
                )
            )
            rows.append(f"    {_mathrm(_name_to_latex(k))} &= {fn_str} \\\\")
            if repls:
                rows.append(_replacements_in_align(repls))
        return _latex_align(rows)

    def export_diff_eqs(
        self,
        long_name_cutoff: int = 10,
    ) -> str:
        """Export stoichiometries as LaTeX table.

        Parameters
        ----------
        long_name_cutoff
            Maximum length of argument names before they are shortened

        Returns
        -------
        str
            LaTeX code for stoichiometries table

        Examples
        --------
        >>> stoich = {"v1": {"S": -1, "P": 1}}
        >>> tex = TexExport({}, {}, {}, {}, stoich)
        >>> latex = tex.export_stoichiometries()
        >>> "Model stoichiometries" in latex
        True

        """
        rows = []
        for var_name, stoich in sorted(self.diff_eqs.items()):
            dxdt = _diff_eq(_mathrm(_name_to_latex(var_name)))
            expr, repls = _stoichs_to_expr(
                stoich,
                long_name_cutoff=long_name_cutoff,
            )
            corrections, names = self._corrections(var_name)
            stoich_str = _sympy_to_latex(
                apply_corrections(expr, corrections, origin=var_name), names
            )

            rows.append(f"    {dxdt} &= {stoich_str} \\\\")
            if repls:
                rows.append(_replacements_in_align(repls))
        return _latex_align(rows)

    def export_terms(
        self,
        long_name_cutoff: int = 10,
    ) -> str:
        """Export the values of the terms as LaTeX equations.

        How each term acts on its target is shown in the reactions and
        differential equations.

        Parameters
        ----------
        long_name_cutoff
            Maximum length of argument names before they are shortened

        Returns
        -------
        str
            LaTeX code with term equations

        """
        return _fns_align(self.terms, long_name_cutoff=long_name_cutoff)

    def export_hidden_states(self) -> str:
        """Export hidden-state blocks: one network equation and a table each.

        Returns
        -------
        str
            LaTeX code with the network equations and block tables

        """
        rows = [
            f"    {hidden_states_lhs_tex(b)} &= {hidden_states_rhs_tex(b)} \\\\"
            for b in self.hidden_states
            if b.n_hidden > 0
        ]
        parts = [_latex_align(rows)] if rows else []
        parts.extend(hidden_states_table_tex(b) for b in self.hidden_states)
        return "\n\n".join(parts)

    def export_all(
        self,
        long_name_cutoff: int = 10,
    ) -> str:
        """Export all model parts as a complete LaTeX document section.

        Returns
        -------
        str
            LaTeX code containing all model components

        Examples
        --------
        >>> tex = TexExport({"k": 1.0}, {"S": 1.0}, {}, {}, {})
        >>> latex = tex.export_all()
        >>> "Parameters" in latex and "Variables" in latex
        True

        """
        sections = []
        if len(self.variables) > 0:
            sections.append(
                (
                    "Variables",
                    self.export_variables(),
                )
            )
        if len(self.parameters) > 0:
            sections.append(
                (
                    "Parameters",
                    self.export_parameters(),
                )
            )
        if len(self.derived) > 0:
            sections.append(
                (
                    "Derived",
                    self.export_derived(
                        long_name_cutoff=long_name_cutoff,
                    ),
                )
            )
        if len(self.terms) > 0:
            sections.append(
                ("Terms", self.export_terms(long_name_cutoff=long_name_cutoff))
            )
        if len(self.hidden_states) > 0:
            sections.append(("Hidden-state blocks", self.export_hidden_states()))
        if len(self.reactions) > 0:
            sections.append(
                (
                    "Reactions",
                    self.export_reactions(
                        long_name_cutoff=long_name_cutoff,
                    ),
                )
            )
        if len(self.diff_eqs) > 0:
            sections.append(
                (
                    "Differential equations",
                    self.export_diff_eqs(
                        long_name_cutoff=long_name_cutoff,
                    ),
                )
            )
        return _latex_list_as_sections(sections, _subsection_)

    def export_document(
        self,
        author: str = "mxlpy",
        title: str = "Model construction",
        long_name_cutoff: int = 10,
    ) -> str:
        r"""Export complete LaTeX document with all model components.

        Parameters
        ----------
        author
            Name of the author for the document
        title
            Title for the document
        long_name_cutoff
            length of function argument names before they are shortened

        Returns
        -------
        str
            Complete LaTeX document as a string

        Examples
        --------
        >>> tex = TexExport({"k": 1.0}, {"S": 1.0}, {}, {}, {})
        >>> doc = tex.export_document(author="Jane Doe", title="My Model")
        >>> "\\title{My Model}" in doc and "\\author{Jane Doe}" in doc
        True

        """
        content = self.export_all(long_name_cutoff=long_name_cutoff)
        return rf"""\documentclass[fleqn]{{article}}
\usepackage[english]{{babel}}
\usepackage[a4paper,top=2cm,bottom=2cm,left=2cm,right=2cm,marginparwidth=1.75cm]{{geometry}}
\usepackage{{amsmath, amssymb, array, booktabs,
            breqn, caption, longtable, mathtools, placeins,
            ragged2e, tabularx, titlesec, titling, xcolor}}
\newcommand{{\sectionbreak}}{{\clearpage}}
\setlength{{\parindent}}{{0pt}}
\allowdisplaybreaks

\title{{{title}}}
\date{{}} % clear date
\author{{{author}}}
\begin{{document}}
\maketitle
{content}
\end{{document}}
"""


def to_tex_export(model: KineticModelBuilder) -> TexExport:
    """Create TexExport object from a model.

    Parameters
    ----------
    model
        Model to convert to a TexExport

    Returns
    -------
    TexExport
        LaTeX export object containing all model components

    """
    reactions = model.get_raw_reactions()
    hidden_states = [
        v.summary(k) for k, v in model.get_raw_hidden_states(as_copy=False).items()
    ]
    terms = {
        k: TexTerm(fn=v.fn, args=v.args, target=v.target, mechanism=v.mechanism)
        for k, v in model.get_raw_terms().items()
    }
    diff_eqs: dict[str, dict[str, float | Derived]] = {}
    for rxn_name, rxn in reactions.items():
        for var_name, factor in rxn.stoichiometry.items():
            diff_eqs.setdefault(var_name, {})[rxn_name] = factor
    targets = [t.target for t in terms.values()]
    targets.extend(t for b in hidden_states for t in b.targets)
    for target in targets:
        if target not in reactions:
            diff_eqs.setdefault(target, {})
    # FIXME: think about surrogates here

    hidden = {h for b in hidden_states for h in b.states}
    return TexExport(
        parameters=model.get_parameter_values(),
        variables={  # FIXME: think about this later
            k: v for k, v in model.get_initial_conditions().items() if k not in hidden
        },
        derived=model.get_raw_derived(),
        reactions={k: TexReaction(v.fn, v.args) for k, v in reactions.items()},
        diff_eqs=dict(diff_eqs.items()),
        terms=terms,
        hidden_states=hidden_states,
    )


def generate_latex_code(
    model: KineticModelBuilder,
    gls: dict[str, str] | None = None,
    long_name_cutoff: int = 10,
) -> str:
    """Export model as LaTeX document.

    Parameters
    ----------
    model
        The model to export
    gls
        Optional glossary mapping for renaming model components
    long_name_cutoff
        length of function argument names before they are shortened

    Returns
    -------
    str
        Complete LaTeX document as string

    Examples
    --------
    >>> from mxlpy import Model
    >>> model = Model()
    >>> model.add_parameter("k1", 0.1)
    >>> model.add_variable("S", 1.0)
    >>> latex = generate_latex_code(model)
    >>> "Model parameters" in latex and "Model variables" in latex
    True
    >>> # With glossary
    >>> latex = generate_latex_code(model, {"k1": "rate", "S": "substrate"})

    """
    gls = default_init(gls)
    return (
        to_tex_export(model)
        .rename_with_glossary(gls)
        .export_document(long_name_cutoff=long_name_cutoff)
    )


def get_model_tex_diff(
    m1: KineticModelBuilder,
    m2: KineticModelBuilder,
    gls: dict[str, str] | None = None,
    long_name_cutoff: int = 10,
) -> str:
    """Create LaTeX diff showing changes between two models.

    Parameters
    ----------
    m1
        First model (considered as base model)
    m2
        Second model (compared against the base)
    gls
        Optional glossary mapping for renaming model components
    long_name_cutoff
        length of function argument names before they are shortened

    Returns
    -------
    str
        LaTeX document section showing differences between models

    Examples
    --------
    >>> from mxlpy import Model
    >>> m1 = Model().add_parameter("k1", 0.1)
    >>> m2 = Model().add_parameter("k1", 0.2)
    >>> diff = get_model_tex_diff(m1, m2)
    >>> "Model changes" in diff and "Parameters" in diff
    True

    """
    gls = default_init(gls)
    section_label = "sec:model-diff"

    return f"""{" start autogenerated ":%^60}
{_clearpage()}
{_subsubsection("Model changes")}{_label(section_label)}
{((to_tex_export(m1) - to_tex_export(m2)).rename_with_glossary(gls).export_all(long_name_cutoff=long_name_cutoff))}
{_clearpage()}
{" end autogenerated ":%^60}
"""
