# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import Simulator
from mxlpy.integrators._native.backends import problem
from mxlpy.integrators._native.lower import NativeLoweringError
from mxlpy.integrators.int_native import Native
from mxlpy.integrators.int_scipy import Scipy
from mxlpy.sbml import read

if TYPE_CHECKING:
    from mxlpy._kinetic_builder import KineticModelBuilder

try:
    import assimulo  # type: ignore  # noqa: F401

    ASSIMULO_FLAG = True
except ImportError:
    ASSIMULO_FLAG = False

ASSET_PATH = Path("tests") / "sbml" / "assets"


def get_simulation_settings(path: Path, prefix: str) -> dict:
    sim_settings = {}
    settings_file = path / f"{prefix}-settings.txt"
    with settings_file.open() as f:
        for line in f:
            i = line.strip().split(": ", 1)
            if i[0] == "absolute":
                sim_settings["atol"] = float(i[1])
            elif i[0] == "relative":
                sim_settings["rtol"] = float(i[1])
            elif i[0] == "amount":
                sim_settings["amount-ids"] = [
                    j.strip() for j in i[1].split(",") if j.strip()
                ]
            elif i[0] == "concentration":
                sim_settings["conc-ids"] = [
                    j.strip() for j in i[1].split(",") if j.strip()
                ]
    return sim_settings


def add_constant_species_to_results(
    model: KineticModelBuilder, expected: pd.DataFrame, result: pd.DataFrame
) -> pd.DataFrame:
    """Adds constant species from the expected DataFrame to the result DataFrame.

    This function iterates over the columns in the expected DataFrame that are not present in the result DataFrame.
    For each missing column, it retrieves the corresponding species value from the model and creates a new Series
    with that constant value, matching the length of the expected DataFrame. The new Series is then concatenated
    to the result DataFrame.

    Args:
        model: The model from which to retrieve the constant species values.
        expected: The DataFrame containing the expected results, including constant species.
        result: The DataFrame to which the constant species will be added.

    Returns:
        pd.DataFrame: The updated result DataFrame with the constant species added.

    """
    args = model.get_args()
    for name in expected.columns.difference(result.columns):
        species = args[name]
        species = pd.Series(
            np.ones(len(expected.index)) * species,
            index=expected.index,
            name=name,
        )
        result = pd.concat([result, species], axis=1)
    return result


def get_files(
    test: int, *, via_temp_file: bool = False
) -> tuple[KineticModelBuilder, dict, pd.DataFrame]:
    prefix = f"{test:05d}"
    path = ASSET_PATH / prefix
    sim_settings = get_simulation_settings(path=path, prefix=prefix)
    expected = pd.read_csv(path / f"{prefix}-results.csv", index_col=0).astype(float)
    expected.columns = [i.strip() for i in expected.columns]
    return (
        read(file=path / f"{prefix}-sbml-l3v2.xml", via_temp_file=via_temp_file),
        sim_settings,
        expected,
    )


def routine(test: int, integrator: type = Scipy) -> None:
    # Native reads the functions' source, so it needs them in a file
    m, sim_settings, expected = get_files(
        test=test, via_temp_file=integrator is not Scipy
    )

    # Make them a bit harder, such that we guarantee we are getting the required ones
    result = (
        (
            Simulator(
                m,
                integrator=partial(
                    integrator,
                    atol=sim_settings["atol"] / 100,
                    rtol=sim_settings["rtol"] / 100,
                ),  # type: ignore
            )
            .simulate_time_course(expected.index)  # type: ignore
            .get_result()
        )
        .unwrap_or_err()
        .get_combined()
    )

    if result is None:
        pytest.fail("Simulation failed")

    # Events add rows at their firing times (pre- and post-event value at the
    # same time); the reference reports the post-event value at its own points.
    result = cast(
        pd.DataFrame,
        result[~result.index.duplicated(keep="last")].reindex(expected.index),
    )

    result = add_constant_species_to_results(m, expected, result)

    for k in sim_settings.get("conc-ids", []):
        k_conc = f"{k}_conc"
        if k in result.columns and k_conc in result.columns:
            result = result.drop(columns=[k]).rename(columns={k_conc: k})
        elif k_conc in result.columns:
            result = result.rename(columns={k_conc: k})

    args = m.get_args()
    for k in sim_settings.get("amount-ids", []):
        k_amount = f"{k}_amount"
        if k in result.columns and k_amount in result.columns:
            result = result.drop(columns=[k]).rename(columns={k_amount: k})
        elif k_amount in result.columns:
            result = result.rename(columns={k_amount: k})
        elif k_amount in args:
            # Constant species held at a fixed amount while their concentration
            # derives from a dynamic compartment (SBML spec section 4.6.4): the amount
            # lives in a constant parameter, not a simulated column, so it never
            # shows up in `result`. Overwrite the (derived, non-constant) `k`
            # column with the constant amount instead.
            result[k] = args[k_amount]

    common = list(expected.columns.intersection(result.columns))
    np.testing.assert_allclose(
        result.loc[:, common],
        expected.loc[:, common],
        rtol=max(sim_settings["rtol"], 1e-2),
        atol=max(sim_settings["atol"], 1e-4),
    )


# Tests excluded from the parametrized suite with reasons.
# Justified: each group represents a known, well-scoped limitation rather than a
# silent wrong answer.  Fixing one group at a time is safer than hiding failures.
_SKIP: dict[int, str] = {
    # --- Stiff ODE / solver timeout ---
    # The model itself transforms correctly; the issue is scipy's RK45 stiffness.
    # Fix: switch to LSODA or set a stiffer solver before removing from this list.
    885: "stiff ODE timeout",
    966: "stiff ODE timeout",
    # --- Complex multi-compartment models with unsupported patterns ---
    999: "complex multi-compartment model: unsupported pattern",
    1000: "complex multi-compartment model: unsupported pattern",
    1121: "complex multi-compartment model: unsupported pattern",
    # --- Narrow-range AND trigger not detectable by scipy event detection ---
    # The trigger (0.18 < S1_conc < 0.19) spans a range narrower than the adaptive
    # integrator step; scipy sees the same sign at both endpoints of the step and
    # misses the zero-crossing.
    1511: "narrow-range AND trigger missed by scipy adaptive step",
    # --- Events: simulation slower than 90 s ---
    1588: "event simulation timeout",
    1590: "event simulation timeout",
    1591: "event simulation timeout",
    1599: "event simulation timeout",
    1605: "event simulation timeout",
    1626: "event simulation timeout",
    # --- Events: import or initialisation error ---
    1589: "event model error: ValueError",
    1627: "event model error: KeyError",
    # --- Events: results differ from the reference ---
    # Not yet diagnosed per case (candidates: random tie order, which mxlpy
    # resolves in declaration order; narrow triggers; event-dependent algebraic
    # rules).
    399: "event results differ from reference",
    400: "event results differ from reference",
    401: "event results differ from reference",
    402: "event results differ from reference",
    403: "event results differ from reference",
    404: "event results differ from reference",
    456: "event results differ from reference",
    457: "event results differ from reference",
    458: "event results differ from reference",
    459: "event results differ from reference",
    460: "event results differ from reference",
    461: "event results differ from reference",
    846: "event results differ from reference",
    849: "event results differ from reference",
    929: "event results differ from reference",
    936: "event results differ from reference",
    952: "event results differ from reference",
    964: "event results differ from reference",
    965: "event results differ from reference",
    978: "event results differ from reference",
    979: "event results differ from reference",
    980: "event results differ from reference",
    1046: "event results differ from reference",
    1049: "event results differ from reference",
    1119: "event results differ from reference",
    1270: "event results differ from reference",
    1466: "event results differ from reference",
    1505: "event results differ from reference",
    1525: "event results differ from reference",
    1575: "event results differ from reference",
    1580: "event results differ from reference",
    1594: "event results differ from reference",
    1660: "event results differ from reference",
    1675: "event results differ from reference",
    1676: "event results differ from reference",
    1677: "event results differ from reference",
    1703: "event results differ from reference",
    1710: "event results differ from reference",
    1717: "event results differ from reference",
    1780: "event results differ from reference",
    # --- No ODE state variables ---
    # Models contain only parameters / assignment rules with no dynamic species.
    # There is nothing to integrate; pysbml correctly declines to simulate them.
    9: "no ODE state variables",
    13: "no ODE state variables",
    29: "no ODE state variables",
    30: "no ODE state variables",
    118: "no ODE state variables",
    174: "no ODE state variables",
    213: "no ODE state variables",
    228: "no ODE state variables",
    579: "no ODE state variables",
    920: "no ODE state variables",
    921: "no ODE state variables",
    922: "no ODE state variables",
    923: "no ODE state variables",
    924: "no ODE state variables",
    925: "no ODE state variables",
    937: "no ODE state variables",
    940: "no ODE state variables",
    941: "no ODE state variables",
    942: "no ODE state variables",
    943: "no ODE state variables",
    949: "no ODE state variables",
    950: "no ODE state variables",
    951: "no ODE state variables",
    954: "no ODE state variables",
    955: "no ODE state variables",
    956: "no ODE state variables",
    957: "no ODE state variables",
    958: "no ODE state variables",
    959: "no ODE state variables",
    960: "no ODE state variables",
    961: "no ODE state variables",
    1112: "no ODE state variables",
    1113: "no ODE state variables",
    1114: "no ODE state variables",
    1115: "no ODE state variables",
    1116: "no ODE state variables",
    1124: "no ODE state variables",
    1125: "no ODE state variables",
    1126: "no ODE state variables",
    1128: "no ODE state variables",
    1129: "no ODE state variables",
    1130: "no ODE state variables",
    1131: "no ODE state variables",
    1132: "no ODE state variables",
    1133: "no ODE state variables",
    1134: "no ODE state variables",
    1135: "no ODE state variables",
    1136: "no ODE state variables",
    1137: "no ODE state variables",
    1138: "no ODE state variables",
    1146: "no ODE state variables",
    1147: "no ODE state variables",
    1149: "no ODE state variables",
    1153: "no ODE state variables",
    1154: "no ODE state variables",
    1162: "no ODE state variables",
    1171: "no ODE state variables",
    1173: "no ODE state variables",
    1174: "no ODE state variables",
    1186: "no ODE state variables",
    1187: "no ODE state variables",
    1188: "no ODE state variables",
    1189: "no ODE state variables",
    1190: "no ODE state variables",
    1191: "no ODE state variables",
    1192: "no ODE state variables",
    1193: "no ODE state variables",
    1194: "no ODE state variables",
    1195: "no ODE state variables",
    1196: "no ODE state variables",
    1197: "no ODE state variables",
    1209: "no ODE state variables",
    1210: "no ODE state variables",
    1216: "no ODE state variables",
    1217: "no ODE state variables",
    1218: "no ODE state variables",
    1234: "no ODE state variables",
    1235: "no ODE state variables",
    1236: "no ODE state variables",
    1237: "no ODE state variables",
    1238: "no ODE state variables",
    1239: "no ODE state variables",
    1240: "no ODE state variables",
    1244: "no ODE state variables",
    1245: "no ODE state variables",
    1247: "no ODE state variables",
    1248: "no ODE state variables",
    1249: "no ODE state variables",
    1271: "no ODE state variables",
    1272: "no ODE state variables",
    1273: "no ODE state variables",
    1274: "no ODE state variables",
    1275: "no ODE state variables",
    1276: "no ODE state variables",
    1277: "no ODE state variables",
    1278: "no ODE state variables",
    1279: "no ODE state variables",
    1280: "no ODE state variables",
    1281: "no ODE state variables",
    1282: "no ODE state variables",
    1283: "no ODE state variables",
    1289: "no ODE state variables",
    1291: "no ODE state variables",
    1292: "no ODE state variables",
    1300: "no ODE state variables",
    1301: "no ODE state variables",
    1306: "no ODE state variables",
    1310: "no ODE state variables",
    1311: "no ODE state variables",
    1312: "no ODE state variables",
    1313: "no ODE state variables",
    1314: "no ODE state variables",
    1315: "no ODE state variables",
    1316: "no ODE state variables",
    1317: "no ODE state variables",
    1318: "no ODE state variables",
    1319: "no ODE state variables",
    1323: "no ODE state variables",
    1341: "no ODE state variables",
    1342: "no ODE state variables",
    1343: "no ODE state variables",
    1353: "no ODE state variables",
    1354: "no ODE state variables",
    1359: "no ODE state variables",
    1362: "no ODE state variables",
    1363: "no ODE state variables",
    1368: "no ODE state variables",
    1371: "no ODE state variables",
    1372: "no ODE state variables",
    1377: "no ODE state variables",
    1390: "no ODE state variables",
    1391: "no ODE state variables",
    1392: "no ODE state variables",
    1393: "no ODE state variables",
    1394: "no ODE state variables",
    1461: "no ODE state variables",
    1467: "no ODE state variables",
    1479: "no ODE state variables",
    1485: "no ODE state variables",
    1486: "no ODE state variables",
    1487: "no ODE state variables",
    1488: "no ODE state variables",
    1489: "no ODE state variables",
    1490: "no ODE state variables",
    1491: "no ODE state variables",
    1494: "no ODE state variables",
    1495: "no ODE state variables",
    1496: "no ODE state variables",
    1497: "no ODE state variables",
    1502: "no ODE state variables",
    1503: "no ODE state variables",
    1600: "no ODE state variables",
    1602: "no ODE state variables",
    1606: "no ODE state variables",
    1607: "no ODE state variables",
    1608: "no ODE state variables",
    1609: "no ODE state variables",
    1610: "no ODE state variables",
    1611: "no ODE state variables",
    1612: "no ODE state variables",
    1613: "no ODE state variables",
    1614: "no ODE state variables",
    1615: "no ODE state variables",
    1616: "no ODE state variables",
    1617: "no ODE state variables",
    1618: "no ODE state variables",
    1619: "no ODE state variables",
    1620: "no ODE state variables",
    1621: "no ODE state variables",
    1622: "no ODE state variables",
    1623: "no ODE state variables",
    1624: "no ODE state variables",
    1625: "no ODE state variables",
    1628: "no ODE state variables",
    1629: "no ODE state variables",
    1630: "no ODE state variables",
    1638: "no ODE state variables",
    1641: "no ODE state variables",
    1781: "no ODE state variables",
    1782: "no ODE state variables",
    1785: "no ODE state variables",
    1786: "no ODE state variables",
    1787: "no ODE state variables",
    1788: "no ODE state variables",
    1789: "no ODE state variables",
    1790: "no ODE state variables",
    1791: "no ODE state variables",
    1792: "no ODE state variables",
    1793: "no ODE state variables",
    1794: "no ODE state variables",
    1796: "no ODE state variables",
    1803: "no ODE state variables",
    1804: "no ODE state variables",
    1805: "no ODE state variables",
    1806: "no ODE state variables",
    1810: "no ODE state variables",
    1811: "no ODE state variables",
    1812: "no ODE state variables",
    1813: "no ODE state variables",
    1814: "no ODE state variables",
    1815: "no ODE state variables",
    1816: "no ODE state variables",
    1817: "no ODE state variables",
    1818: "no ODE state variables",
    1819: "no ODE state variables",
    1820: "no ODE state variables",
    1821: "no ODE state variables",
    # --- Delay differential equations (DDE) not supported ---
    # The SBML delay() csymbol introduces DDEs.  pysbml does not implement a DDE
    # solver; removing from this list requires adding one (e.g. ddeint, JiTCDDE).
    938: "DDE (delay) not supported",
    939: "DDE (delay) not supported",
    981: "DDE (delay) not supported",
    982: "DDE (delay) not supported",
    983: "DDE (delay) not supported",
    984: "DDE (delay) not supported",
    985: "DDE (delay) not supported",
    1142: "DDE (delay) not supported",
    1320: "DDE (delay) not supported",
    1400: "DDE (delay) not supported",
    1401: "DDE (delay) not supported",
    1403: "DDE (delay) not supported",
    1404: "DDE (delay) not supported",
    1406: "DDE (delay) not supported",
    1407: "DDE (delay) not supported",
    1409: "DDE (delay) not supported",
    1410: "DDE (delay) not supported",
    1411: "DDE (delay) not supported",
    1412: "DDE (delay) not supported",
    1413: "DDE (delay) not supported",
    1414: "DDE (delay) not supported",
    1415: "DDE (delay) not supported",
    1416: "DDE (delay) not supported",
    1417: "DDE (delay) not supported",
    1418: "DDE (delay) not supported",
    1419: "DDE (delay) not supported",
    1454: "DDE (delay) not supported",
    1480: "DDE (delay) not supported",
    1481: "DDE (delay) not supported",
    1518: "DDE (delay) not supported",
    1519: "DDE (delay) not supported",
    1520: "DDE (delay) not supported",
    1521: "DDE (delay) not supported",
    1523: "DDE (delay) not supported",
    1524: "DDE (delay) not supported",
    1534: "DDE (delay) not supported",
    1535: "DDE (delay) not supported",
    1536: "DDE (delay) not supported",
    1537: "DDE (delay) not supported",
    1538: "DDE (delay) not supported",
    1592: "DDE (delay) not supported",
    1593: "DDE (delay) not supported",
    # --- Fast reactions: QSS implementation partial ---
    # 870, 872-875, 986, 987, 1051-1053 now pass with QSS reduction.
    # Remaining cases require unsupported QSS variants:
    871: "QSS: small trajectory divergence from reference (unresolved)",
    988: "QSS: fast reaction interleaved with slow reactions not supported",
    # QSS: sympy cannot solve the fast-subsystem flux algebraically
    1396: "QSS: cannot solve algebraically",
    1397: "QSS: cannot solve algebraically",
    1398: "QSS: cannot solve algebraically",
    1539: "QSS: cannot solve algebraically",
    1544: "QSS: cannot solve algebraically",
    1545: "QSS: cannot solve algebraically",
    1546: "QSS: cannot solve algebraically",
    1547: "QSS: cannot solve algebraically",
    1548: "QSS: cannot solve algebraically",
    1549: "QSS: cannot solve algebraically",
    1550: "QSS: cannot solve algebraically",
    1551: "QSS: cannot solve algebraically",
    1558: "QSS: cannot solve algebraically",
    1559: "QSS: cannot solve algebraically",
    1560: "QSS: cannot solve algebraically",
    1565: "QSS: cannot solve algebraically",
    1567: "QSS: cannot solve algebraically",
    # QSS: piecewise kinetics produce nan solution branches
    1568: "QSS: piecewise kinetics not supported",
    1570: "QSS: piecewise kinetics not supported",
    # QSS: all species in fast reactions → no ODE state variables remain
    1399: "QSS: all-fast system produces no ODE state variables",
    1569: "QSS: all-fast system produces no ODE state variables",
    1571: "QSS: all-fast system produces no ODE state variables",
    1572: "QSS: all-fast system produces no ODE state variables",
    # --- BooleanAtom in kinetic law not supported ---
    # sympy raises TypeError when a bare True/False appears in an arithmetic
    # expression.  Fix: add a BooleanAtom→{0,1} rewrite pass in mathml2sympy.
    1288: "BooleanAtom in kinetic law not supported",
    1290: "BooleanAtom in kinetic law not supported",
    # --- SBML comp package not supported ---
    # pysbml raises NotImplementedError for the SBML Level 3 'comp' plugin.
    1165: "SBML comp package not supported",
    1167: "SBML comp package not supported",
    1168: "SBML comp package not supported",
    1471: "SBML comp package not supported",
    1472: "SBML comp package not supported",
    1473: "SBML comp package not supported",
    1475: "SBML comp package not supported",
    1476: "SBML comp package not supported",
    1477: "SBML comp package not supported",
    1778: "SBML comp package not supported",
    # --- Algebraic rule unsolvable: NaN initial state ---
    # pysbml cannot identify the floating variable and skips the rule,
    # leaving the species with a NaN initial condition.
    1386: "algebraic rule unsolvable: NaN initial state",
    1501: "algebraic rule unsolvable: NaN initial state",
}


TEST_IDS = sorted(
    int(path.name)
    for path in ASSET_PATH.iterdir()
    if path.is_dir() and path.name.isdigit() and int(path.name) not in _SKIP
)


@pytest.mark.parametrize("test", TEST_IDS)
def test_import_case(test: int) -> None:
    routine(test=test)


# Event models ################################################################

# Fail with Scipy only: it follows a trigger as a whole and misses two crossings
# within a step, Native has a root for every relation in it
_NATIVE_PASSES = {
    929, 1511, 1525, 1575, 1580, 1594, 1660, 1675, 1676, 1677, 1703, 1710, 1717
}  # fmt: skip
# Conditions, values, priorities or delays Native can't parse
_NATIVE_CANT_LOWER = {1211, 1284, 1285, 1286, 1287, 1527, 1663}


def _has_events(test: int) -> bool:
    prefix = f"{test:05d}"
    return "<event " in (ASSET_PATH / prefix / f"{prefix}-sbml-l3v2.xml").read_text()


@pytest.mark.skipif(problem("llvm") is not None, reason="needs mxlpy-native")
@pytest.mark.parametrize(
    "test", [i for i in sorted({*TEST_IDS, *_NATIVE_PASSES}) if _has_events(i)]
)
def test_events_native(test: int) -> None:
    if test in _NATIVE_CANT_LOWER:
        with pytest.raises(NativeLoweringError, match="event"):
            routine(test, Native)
        return
    routine(test, Native)
