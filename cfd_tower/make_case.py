"""Writes the OpenFOAM case of the cooling tower.

    python3 make_case.py geometry QUALITY   STL surfaces, system/ and constant/ dictionaries, 0.orig-like templates
    python3 make_case.py fields QUALITY     needs the mesh: zone thickness, fvOptions, 0/ fields, setExprFieldsDict

Local frame: x' downwind (toward `ambient.wind_toward_deg`), y' crosswind, z above grade, origin on the tower axis.
"""
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CASE, CPD, CPV, GRAV, HERE, L0, P, PL, RD, TZERO, Ambient, Tower, heat_duty, tower_radius)  # noqa: E402

HEADER = """FoamFile
{
    version     2.0;
    format      ascii;
    class       %s;
    object      %s;
}
"""


def write(rel, text, cls="dictionary"):
    path = os.path.join(CASE, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    name = os.path.basename(rel)
    body = text if text.startswith("FoamFile") else HEADER % (cls, name) + "\n" + text
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)


# ------------------------------------------------------------------------------------------------
# STL surfaces
def write_stl(path, tris):
    with open(path, "w") as fh:
        fh.write("solid s\n")
        for a, b, c in tris:
            n = np.cross(b - a, c - a)
            nn = np.linalg.norm(n)
            n = n / nn if nn > 0 else n
            fh.write("facet normal %g %g %g\n outer loop\n" % tuple(n))
            for v in (a, b, c):
                fh.write("  vertex %.5f %.5f %.5f\n" % tuple(v))
            fh.write(" endloop\nendfacet\n")
        fh.write("endsolid s\n")


def revolve(zs, rs, nseg=96, closed=False):
    """Triangles of the surface of revolution r(z), normals outward; `closed` adds the two flat caps."""
    ang = np.linspace(0, 2 * math.pi, nseg, endpoint=False)
    ring = lambda z, r: np.stack([r * np.cos(ang), r * np.sin(ang), np.full(nseg, z)], axis=1)
    rings = [ring(z, r) for z, r in zip(zs, rs)]
    tris = []
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        for i in range(nseg):
            j = (i + 1) % nseg
            tris.append((a[i], a[j], b[j]))
            tris.append((a[i], b[j], b[i]))
    if closed:
        c0 = np.array([0, 0, zs[0]]); c1 = np.array([0, 0, zs[-1]])
        for i in range(nseg):
            j = (i + 1) % nseg
            tris.append((c0, rings[0][j], rings[0][i]))
            tris.append((c1, rings[-1][i], rings[-1][j]))
    return tris


def zone_radius(tw, z):
    return tw.R0 if z <= tw.h0 else tower_radius(z)


def make_stls(tw):
    d = os.path.join(CASE, "constant", "triSurface")
    os.makedirs(d, exist_ok=True)
    zs = tw.shell_height_levels(1.0)
    write_stl(os.path.join(d, "shell.stl"), revolve(zs, [tower_radius(z) for z in zs], nseg=180))


# ------------------------------------------------------------------------------------------------
def domain():
    dm = P("domain")
    return dm


def block_mesh(dm):
    cell = dm["base_cell"]
    nx = int(round((dm["x_up"] + dm["x_down"]) / cell))
    ny = int(round(2 * dm["half_width"] / cell))
    nz = int(round(dm["height"] / cell))
    x0, x1 = -dm["x_up"], -dm["x_up"] + nx * cell
    y0, y1 = -dm["half_width"], -dm["half_width"] + ny * cell
    z1 = nz * cell
    txt = f"""convertToMeters 1;
vertices
(
    ({x0} {y0} 0) ({x1} {y0} 0) ({x1} {y1} 0) ({x0} {y1} 0)
    ({x0} {y0} {z1}) ({x1} {y0} {z1}) ({x1} {y1} {z1}) ({x0} {y1} {z1})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
edges ();
boundary
(
    inlet   {{ type patch; faces ((0 4 7 3)); }}
    outlet  {{ type patch; faces ((1 2 6 5)); }}
    lateral {{ type patch; faces ((0 1 5 4) (3 7 6 2)); }}
    top     {{ type patch; faces ((4 5 6 7)); }}
    ground  {{ type wall;  faces ((0 3 2 1)); }}
);
mergePatchPairs ();
"""
    write("system/blockMeshDict", txt)
    return (x0, x1, y0, y1, z1)


def snappy(tw, quality, ext):
    lv = P("mesh")[quality]
    box = P("refine_boxes")
    x0, x1, y0, y1, z1 = ext
    ztop = tw.H + 25.0
    rmax = max(tw.R0, tw.Rthroat, tw.Rtop) + 10.0
    ring_top = tw.zones["eliminator"][1] + 6.0
    near, far = box["near"], box["far"]
    geom = f"""
    shell {{ type triSurfaceMesh; file "shell.stl"; }}
    ringCyl {{ type searchableCylinder; point1 (0 0 -5); point2 (0 0 {ring_top}); radius {tw.R0 + 8.0}; }}
    towerCyl {{ type searchableCylinder; point1 (0 0 -5); point2 (0 0 {ztop}); radius {rmax}; }}
    nearBox {{ type searchableBox; min ({near['x'][0]} {-near['y']} -5); max ({near['x'][1]} {near['y']} {near['z']}); }}
    farBox {{ type searchableBox; min ({far['x'][0]} {-far['y']} -5); max ({far['x'][1]} {far['y']} {far['z']}); }}
"""
    txt = f"""castellatedMesh true;
snap            true;
addLayers       false;
geometry {{ {geom} }}
castellatedMeshControls
{{
    maxLocalCells 4000000;
    maxGlobalCells 8000000;
    minRefinementCells 0;
    maxLoadUnbalance 0.2;
    nCellsBetweenLevels 3;
    features ();
    refinementSurfaces
    {{
        shell {{ level ({lv['shell']} {lv['shell']}); faceZone shell; }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        ringCyl  {{ mode inside; levels ((1e15 {lv['ring']})); }}
        towerCyl {{ mode inside; levels ((1e15 {lv['tower']})); }}
        nearBox  {{ mode inside; levels ((1e15 {lv['near']})); }}
        farBox   {{ mode inside; levels ((1e15 {lv['far']})); }}
    }}
    locationInMesh ({x0 + 40.0} 90 60);
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 60;
    nRelaxIter 5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap false;
    multiRegionFeatureSnap false;
}}
addLayersControls
{{
    relativeSizes true;
    layers {{ }}
    expansionRatio 1.2;
    finalLayerThickness 0.5;
    minThickness 0.1;
    nGrow 0;
    featureAngle 60;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}
meshQualityControls
{{
    #include "meshQualityDict"
}}
mergeTolerance 1e-6;
debug 0;
"""
    write("system/snappyHexMeshDict", txt)


def mesh_dicts(tw, quality):
    dm = domain()
    ext = block_mesh(dm)
    snappy(tw, quality, ext)
    write("system/meshQualityDict", '#includeEtc "caseDicts/mesh/generation/meshQualityDict.cfg"\n')
    write("system/createBafflesDict", """internalFacesOnly true;
baffles
{
    shell
    {
        type        faceZone;
        zoneName    shell;
        patches
        {
            master { name tower_shell;      type wall; }
            slave  { name tower_shell_back; type wall; }
        }
    }
}
""")
    return ext


def decomposition():
    np_ = int(os.environ.get("NP", "24"))
    write("system/decomposeParDict", f"numberOfSubdomains {np_};\nmethod scotch;\n")


def numerics(quality, iters):
    write("system/fvSchemes", """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,Hm)     bounded Gauss limitedLinear 1;
    div(phi,qt)     bounded Gauss limitedLinear 1;
    div(phi,K)      bounded Gauss upwind;
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited corrected 0.5; }
wallDist { method meshWave; }
""")
    write("system/fvSolution", """solvers
{
    p_rgh { solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.01; }
    "(U|Hm|qt|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.1; }
}
SIMPLE
{
    momentumPredictor no;
    nNonOrthogonalCorrectors 1;
    pRefCell 0;
    pRefValue 0;
    residualControl { p_rgh 1e-4; U 1e-4; Hm 1e-6; qt 1e-6; "(k|omega)" 1e-4; }
}
relaxationFactors
{
    fields { rho 0.7; p_rgh 0.4; }
    equations { U 0.5; Hm 0.5; qt 0.5; "(k|omega)" 0.6; }
}
""")


def controldict(tw, quality, iters):
    h = tw.H
    probes = [(0, 0, 2), (0, 0, tw.fill_top + 5), (0, 0, h - 5), (0, 0, h + 20), (-40, 0, 5), (300, 0, 100)]
    pr = " ".join("(%g %g %g)" % p for p in probes)
    write("system/controlDict", f"""application towerFoam;
startFrom latestTime;
startTime 0;
stopAt endTime;
endTime {iters};
deltaT 1;
writeControl timeStep;
writeInterval {max(iters // 5, 100)};
purgeWrite 2;
writeFormat binary;
writePrecision 8;
runTimeModifiable false;
libs (atmosphericModels);
functions
{{
    flows
    {{
        type surfaceFieldValue; libs (fieldFunctionObjects);
        operation sum; regionType patch; fields (phi); writeFields no; log no;
        name inlet;
    }}
    flowOut {{ type surfaceFieldValue; libs (fieldFunctionObjects); operation sum; regionType patch; fields (phi); writeFields no; log no; name outlet; }}
    flowLat {{ type surfaceFieldValue; libs (fieldFunctionObjects); operation sum; regionType patch; fields (phi); writeFields no; log no; name lateral; }}
    flowTop {{ type surfaceFieldValue; libs (fieldFunctionObjects); operation sum; regionType patch; fields (phi); writeFields no; log no; name top; }}
    probes
    {{
        type probes; libs (sampling); fields (U T ql); probeLocations ({pr});
        writeControl timeStep; writeInterval 10;
    }}
}}
""")


def thermo_files():
    write("constant/thermophysicalProperties", """thermoType
{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleEnthalpy;
}
mixture
{
    specie { molWeight 28.96; }
    thermodynamics { Cp 1005; Hf 0; }
    transport { mu 1.8e-5; Pr 0.71; }
}
""")
    write("constant/turbulenceProperties", "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }\n")
    write("constant/g", "dimensions [0 1 -2 0 0 0 0];\nvalue (0 0 -9.81);\n", "uniformDimensionedVectorField")


def stage_geometry(quality):
    tw = Tower(quality)
    iters = P("iterations")[quality]
    os.makedirs(CASE, exist_ok=True)
    make_stls(tw)
    mesh_dicts(tw, quality)
    decomposition()
    numerics(quality, iters)
    controldict(tw, quality, iters)
    thermo_files()
    print("geometry and case dictionaries written (%s)" % quality)


# ------------------------------------------------------------------------------------------------
def read_cell_field(path):
    raw = open(path, "rb").read()
    m = re.search(rb"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", raw)
    width = 3 if m.group(1) == b"vector" else 1
    cnt = int(m.group(2))
    start = m.end()
    if re.search(rb"format\s+binary", raw[:2000]):
        data = np.frombuffer(raw[start:start + 8 * cnt * width], dtype="<f8")
    else:
        body = raw[start:start + 60 * cnt * width + 1000].replace(b"(", b" ").replace(b")", b" ")
        data = np.array(body.split()[:cnt * width], dtype=float)
    return data.reshape(cnt, width) if width == 3 else data


def stage_zones(quality):
    """Cell zones from the cell centres (rain, fill, spray, eliminator): inside the shell and in the layer of the zone."""
    tw = Tower(quality)
    C = read_cell_field(os.path.join(CASE, "0", "C"))
    V = read_cell_field(os.path.join(CASE, "0", "V"))
    r = np.hypot(C[:, 0], C[:, 1])
    rz = np.array([zone_radius(tw, z) for z in np.clip(C[:, 2], 0, tw.H)])
    sets = os.path.join(CASE, "constant", "polyMesh", "sets")
    os.makedirs(sets, exist_ok=True)
    acts, store = [], {}
    for name, (z0, z1) in tw.zones.items():
        idx = np.where((r < rz) & (C[:, 2] >= z0) & (C[:, 2] < z1))[0]
        store[name + "_idx"] = idx
        with open(os.path.join(sets, "zone_" + name), "w") as fh:
            fh.write("FoamFile\n{\n version 2.0;\n format ascii;\n class cellSet;\n location \"constant/polyMesh/sets\";\n object zone_%s;\n}\n\n" % name)
            fh.write("%d\n(\n%s\n)\n" % (len(idx), "\n".join(map(str, idx))))
        acts.append("    { name %s; type cellZoneSet; action new; source setToCellZone; set zone_%s; }" % (name, name))
    write("system/topoSetDict", "actions\n(\n" + "\n".join(acts) + "\n);\n")
    np.savez(os.path.join(CASE, "zones.npz"), C=C, V=V, **store)
    print({k: len(store[k + "_idx"]) for k in tw.zones})


def zone_geometry(tw):
    z = np.load(os.path.join(CASE, "zones.npz"))
    return {name: (z["C"][z[name + "_idx"]], z["V"][z[name + "_idx"]]) for name in tw.zones}


def fvoptions(tw, zg):
    zs = P("zone_share")
    kv = P("loss_k_vertical")
    kl = P("loss_lateral_ratio")
    duty = float(PL("condenser.duty_w"))
    fc = heat_duty()
    f_lat = P("latent_fraction")
    lat_h = P("latent_heat_j_kg")
    if fc and isinstance(fc, dict):
        d = fc.get("heat_duty_w") or fc.get("duty_w")
        if d:
            duty = float(d)
        lat = fc.get("latent_w")
        sens = fc.get("sensible_w")
        if lat and sens:
            f_lat = lat / (lat + sens)
            duty = lat + sens
    vapor = f_lat * duty / lat_h
    ramp = P("source_ramp_iterations")
    zs = P("zone_share")
    entries = []
    info = {"duty_w": duty, "latent_fraction": f_lat, "vapor_kg_s": vapor, "zones": {}}
    for name, (z0, z1) in tw.zones.items():
        c, v = zg[name]
        zmid = 0.5 * (z0 + z1)
        area = math.pi * (zone_radius(tw, zmid) ** 2)
        t_eff = float(v.sum() / area)
        fz = kv[name] / t_eff
        fx = kl[name] * fz
        info["zones"][name] = {"cells": int(len(v)), "volume_m3": float(v.sum()), "t_eff_m": t_eff, "thickness_nominal_m": z1 - z0,
                               "K": kv[name], "f_z": fz, "f_lat": fx}
        entries.append(f"""{name}_drag
{{
    type            explicitPorositySource;
    active          yes;
    explicitPorositySourceCoeffs
    {{
        selectionMode   cellZone;
        cellZone        {name};
        type            DarcyForchheimer;
        DarcyForchheimerCoeffs
        {{
            d   d [0 -2 0 0 0 0 0] (0 0 0);
            f   f [0 -1 0 0 0 0 0] ({fx:.6g} {fx:.6g} {fz:.6g});
            coordinateSystem {{ origin (0 0 0); e1 (1 0 0); e2 (0 1 0); }}
        }}
    }}
}}
""")

    blocks = "\n".join("    %s { heat %.8g; vapor %.8g; }" % (n, zs[n] * duty, zs[n] * vapor) for n in zs if zs[n] > 0)
    write("constant/towerProperties", "rampIterations %d;\nzones\n{\n%s\n}\n" % (ramp, blocks))
    write("system/fvOptions", "\n".join(entries))
    return info


def vec_table(f, zmax):
    zs = np.unique(np.concatenate([np.arange(0, zmax + 1e-6, 8.0), [1.0, 2.0, 4.0]]))
    return zs


def bc_files(tw, am, zmax):
    zs = vec_table(None, zmax)
    tab = lambda fn: "table (" + " ".join("(%g %.8g)" % (z, fn(z)) for z in zs) + ")"
    vtab = "table (" + " ".join("(%g (%.8g 0 0))" % (z, am.U(z)) for z in zs) + ")"
    prof = lambda t: f"type fixedProfile; profile {t}; direction (0 0 1); origin 0; value $internalField;"
    walls = ["tower_shell", "tower_shell_back"]
    wall_each = lambda txt: "\n".join(f"    {w} {{ {txt} }}" for w in walls)
    Uini = "uniform (0 0 0)"

    def field(name, cls, dims, internal, inlet, outlet, lateral, top, ground, shell, extra=""):
        write(f"0/{name}", f"""dimensions {dims};
internalField {internal};
boundaryField
{{
    inlet   {{ {inlet} }}
    outlet  {{ {outlet} }}
    lateral {{ {lateral} }}
    top     {{ {top} }}
    ground  {{ {ground} }}
{wall_each(shell)}
}}
""", cls)

    zg0 = "type zeroGradient;"
    slip = "type slip;"
    field("U", "volVectorField", "[0 1 -1 0 0 0 0]", Uini,
          prof(vtab), "type pressureInletOutletVelocity; value uniform (0 0 0);", slip, slip, "type noSlip;", "type noSlip;")
    field("p", "volScalarField", "[1 -1 -2 0 0 0 0]", f"uniform {am.p0}", *(["type calculated; value $internalField;"] * 7))
    field("p_rgh", "volScalarField", "[1 -1 -2 0 0 0 0]", f"uniform {am.p0}",
          "type fixedFluxPressure; value $internalField;", prof(tab(am.p_rgh)), *(["type fixedFluxPressure; value $internalField;"] * 5))
    field("T", "volScalarField", "[0 0 0 1 0 0 0]", f"uniform {am.T0}",
          prof(tab(am.T)), zg0, zg0, zg0, zg0, zg0)
    field("Hm", "volScalarField", "[0 2 -2 0 0 0 0]", "uniform 0",
          prof(tab(am.Hm)), zg0, zg0, zg0, zg0, zg0)
    field("qt", "volScalarField", "[0 0 0 0 0 0 0]", f"uniform {am.q0}",
          f"type fixedValue; value uniform {am.q0};", zg0, zg0, zg0, zg0, zg0)
    kp = lambda z: am.k
    field("k", "volScalarField", "[0 2 -2 0 0 0 0]", f"uniform {am.k}",
          prof(tab(kp)), zg0, zg0, zg0, "type kqRWallFunction; value $internalField;", "type kqRWallFunction; value $internalField;")
    field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", "uniform 1",
          prof(tab(am.omega)), zg0, zg0, zg0, "type omegaWallFunction; value $internalField;", "type omegaWallFunction; value $internalField;")
    field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", "uniform 0",
          "type calculated; value uniform 0;", "type calculated; value uniform 0;", "type calculated; value uniform 0;",
          "type calculated; value uniform 0;", f"type atmNutkWallFunction; z0 uniform {am.z0}; value uniform 0;",
          "type nutkWallFunction; value uniform 0;")
    field("alphat", "volScalarField", "[1 -1 -1 0 0 0 0]", "uniform 0",
          *(["type calculated; value uniform 0;"] * 5), "type compressible::alphatWallFunction; Prt 0.85; value uniform 0;")


def set_expr(am):
    g = GRAV
    T = f"({am.T0} - {am.gamma}*pos().z())"
    e = {
        "T": ("[0 0 0 1 0 0 0]", f"{T}"),
        "Hm": ("[0 2 -2 0 0 0 0]",
               f"((1-{am.q0})*{CPD} + {am.q0}*{CPV})*({T} - {TZERO}) + {am.q0}*{L0}"),
        "p": ("[1 -1 -2 0 0 0 0]", f"{am.p0}*pow({T}/{am.T0}, {am.expo})"),
        "U": ("[0 1 -1 0 0 0 0]", f"vector({am.U10}*pow(max(pos().z(), 1)/10, {am.alpha}), 0, 0)"),
        "omega": ("[0 0 -1 0 0 0 0]", f"{am.ustar**3}/(0.41*(pos().z() + {am.z0})*0.09*{am.k})"),
    }
    blocks = []
    for name, (dims, ex) in e.items():
        blocks.append(f"""    {name}
    {{
        field {name};
        dimensions {dims};
        expression #{{ {ex} #}};
    }}""")
    write("system/setExprFieldsDict", "expressions\n(\n" + "\n".join(blocks) + "\n);\n")


def stage_fields(quality):
    tw = Tower(quality)
    am = Ambient()
    zg = zone_geometry(tw)
    info = fvoptions(tw, zg)
    zmax = P("domain")["height"]
    bc_files(tw, am, zmax)
    set_expr(am)
    info["ambient"] = {"T0_k": am.T0, "q0": am.q0, "U10": am.U10, "alpha": am.alpha, "p0": am.p0}
    json.dump(info, open(os.path.join(CASE, "case_info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    stage, quality = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "fine")
    {"geometry": stage_geometry, "zones": stage_zones, "fields": stage_fields}[stage](quality)
