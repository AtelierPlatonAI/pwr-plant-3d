#!/usr/bin/env python3
"""Write docs/viewer/equipment.json, the data of the equipment cards of the 3D viewer.

Every number on a card is read from a file key: data/plant.json, data/geometry.json,
data/primary/loop1d.json, or the model outputs out/*.json (git-ignored, read from the main tree).
The script prints, for each number, the file and key it came from.
Only the CFD tower values, which are written in a markdown summary and in no JSON file, are
constants (CONSTANTS below). Standard library only. Deterministic: same inputs, same bytes.

Run from anywhere: python3 tools/viewer_cards.py
"""
import json
import math
import os
from decimal import Decimal, ROUND_HALF_UP

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Model outputs are git-ignored: they live in the main tree of the project (read only).
MODEL_OUT = os.environ.get("PWR_MODEL_OUT", "/home/user/Projects/pwr-plant-3d/out")

# Values that are in no JSON file. Origin: out/cfd_tower/summary.md, section "Key numbers"
# (OpenFOAM tower run). main() checks that each text below is really in that file.
CFD_SUMMARY = os.path.join("cfd_tower", "summary.md")
CONSTANTS = {
    "CFD_EXIT_SPEED_MS": (5.92, "5.92 m/s"),
    "CFD_AIR_MASS_FLOW_KG_S": (32162, "32,162 kg/s"),
    "CFD_PLUME_EXTENT_M": (638, "horizontal extent 638 m"),
}

FILES = {
    "plant": ("data/plant.json", os.path.join(REPO, "data", "plant.json")),
    "geometry": ("data/geometry.json", os.path.join(REPO, "data", "geometry.json")),
    "loop": ("data/primary/loop1d.json", os.path.join(REPO, "data", "primary", "loop1d.json")),
    "fuel": ("out/fuel1d.json", os.path.join(MODEL_OUT, "fuel1d.json")),
    "sec": ("out/secondary1d.json", os.path.join(MODEL_OUT, "secondary1d.json")),
    "ter": ("out/tertiary1d.json", os.path.join(MODEL_OUT, "tertiary1d.json")),
}

CIRCUITS = {
    "primary": {"name": "Primary circuit", "color": "#F08A4B"},
    "secondary": {"name": "Secondary circuit", "color": "#E9C46A"},
    "cooling": {"name": "Cooling circuit", "color": "#5BC0C8"},
    "site": {"name": "Buildings and grid", "color": "#9AA7B6"},
}

EQUIP_IDS = [
    "reactor_vessel", "steam_generators", "reactor_coolant_pumps", "pressurizer", "primary_piping",
    "main_steam_lines", "hp_turbine", "moisture_separator_reheaters", "lp_turbines", "generator",
    "condenser", "feedwater", "circulating_water", "pumphouse", "cooling_tower",
    "containment", "turbine_hall", "auxiliary_buildings", "switchyard",
]

_cache = {}


def load(alias):
    if alias not in _cache:
        with open(FILES[alias][1], encoding="utf-8") as fh:
            _cache[alias] = json.load(fh)
    return _cache[alias]


def lookup(alias, key):
    """Return (value, source text) for a dotted key. Leaves {v, st, src} give v."""
    if alias == "const":
        value, _ = CONSTANTS[key]
        return value, "constant %s (%s)" % (key, CFD_SUMMARY.replace(os.sep, "/"))
    node = load(alias)
    for part in key.split("."):
        node = node[part]
    if isinstance(node, dict) and "v" in node and "st" in node:
        node = node["v"]
    return node, "%s:%s" % (FILES[alias][0], key)


# Formatting: English style, half up rounding, no typed numbers.
def rnd(x, nd=0):
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def fmt(x, nd=0):
    return "{:,}".format(rnd(x, nd))


def sig2(x):
    """Two significant figures, thousands separators (50,952 -> 51,000)."""
    e = math.floor(math.log10(abs(x)))
    rounded = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(e - 1), rounding=ROUND_HALF_UP)
    return "{:,}".format(int(rounded))


SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def sci(x):
    e = math.floor(math.log10(abs(x)))
    mantissa = rnd(x / 10 ** e, 1)
    return "%s × 10%s" % (mantissa, str(e).translate(SUPERSCRIPT))


def num(label, refs, render, expect=None):
    return {"label": label, "refs": refs, "render": render, "expect": expect}


def pa_to_bar(p, nd=0):
    return fmt(p / 1e5, nd) + " bar"


def sec_to_s_from_ms(ms):
    return fmt(ms / 1000.0, 3) + " s"


EQUIPMENT = [
    {
        "id": "reactor_vessel", "name": "Reactor vessel and core", "circuit": "primary",
        "blurb": "Fuel rods heat the primary water as it flows up through the core; the water leaves the vessel hot "
                 "and goes round the loop.",
        "source": "Wolf Creek USAR ch. 5; fuel rod 1D model",
        "numbers": [
            num("pellet center, average", [("fuel", "headline.pellet_centerline_avg_c")],
                lambda t: fmt(t) + " °C", "1,253 °C"),
            num("cladding outer surface", [("fuel", "headline.clad_outer_avg_c")],
                lambda t: fmt(t) + " °C", "339 °C"),
            num("fuel rods", [("plant", "fuel.rod_count")], sig2, "51,000"),
            num("fissions per second", [("fuel", "headline.fissions_per_s_core")], sci, "1.1 × 10²⁰"),
        ],
    },
    {
        "id": "steam_generators", "name": "Steam generators", "circuit": "primary",
        "blurb": "Hot primary water flows inside the tubes and boils the secondary water outside them, making the "
                 "steam for the turbines.",
        "source": "Wolf Creek USAR ch. 10; secondary 1D model; geometry",
        "numbers": [
            num("steam per steam generator", [("sec", "headline.steam_flow_per_sg_kg_s")],
                lambda s: fmt(s) + " kg/s", "502 kg/s"),
            num("secondary water boils at", [("sec", "cycle.state_points.sg_outlet.t_c")],
                lambda t: fmt(t) + " °C", "283 °C"),
            num("U-tubes in each steam generator", [("geometry", "steam_generator.tube_count")], lambda n: fmt(n)),
        ],
    },
    {
        "id": "reactor_coolant_pumps", "name": "Reactor coolant pumps", "circuit": "primary",
        "blurb": "Pumps push the primary water around its loop, through the reactor vessel and the steam generator.",
        "source": "Wolf Creek USAR ch. 5; primary 1D model",
        "numbers": [
            num("primary water per loop", [("geometry", "thermal_hydraulics.mass_flow_loop")],
                lambda m: fmt(m) + " kg/s"),
            num("pump speed", [("geometry", "pump.speed_rpm")], lambda r: fmt(r) + " rpm"),
            num("pump heat put into the water", [("sec", "cycle.powers_mw.primary_pump_heat")],
                lambda p: fmt(p) + " MW"),
        ],
    },
    {
        "id": "pressurizer", "name": "Pressurizer", "circuit": "primary",
        "blurb": "Keeps the primary water under pressure, so it stays liquid at the outlet temperature of the core.",
        "source": "Wolf Creek USAR ch. 5; primary 1D model",
        "numbers": [
            num("primary pressure", [("geometry", "thermal_hydraulics.pressure")], pa_to_bar, "155 bar"),
            num("water in the primary circuit, pressurizer included", [("geometry", "thermal_hydraulics.rcs_volume")],
                lambda v: fmt(v) + " m³"),
        ],
    },
    {
        "id": "primary_piping", "name": "Primary loops", "circuit": "primary",
        "blurb": "Pipes of each loop carry the primary water between the reactor vessel and its steam generator.",
        "source": "Wolf Creek USAR ch. 5; primary 1D model",
        "numbers": [
            num("cold leg", [("geometry", "thermal_hydraulics.t_cold")],
                lambda t: fmt(t) + " °C", "291 °C"),
            num("hot leg", [("geometry", "thermal_hydraulics.t_hot")],
                lambda t: fmt(t) + " °C", "327 °C"),
            num("time for one loop", [("loop", "loop_time_s")], lambda t: fmt(t) + " s", "10 s"),
        ],
    },
    {
        "id": "main_steam_lines", "name": "Main steam lines", "circuit": "secondary",
        "blurb": "Steam leaves each steam generator through a steam line, with isolation valves, and flows to the turbines.",
        "source": "Wolf Creek USAR ch. 10; secondary 1D model",
        "numbers": [
            num("steam speed in the main steam line", [("sec", "headline.main_steam_velocity_ms")],
                lambda v: fmt(v) + " m/s", "46 m/s"),
            num("steam pressure at the turbine inlet", [("sec", "cycle.state_points.hp_inlet.p_pa")], pa_to_bar),
            num("main steam lines, one per steam generator", [("plant", "main_steam.line_count")], lambda n: fmt(n)),
        ],
    },
    {
        "id": "hp_turbine", "name": "High-pressure turbine", "circuit": "secondary",
        "blurb": "Steam expands through the stages of the high-pressure turbine, and the shaft turns from the force on the blades.",
        "source": "Wolf Creek USAR ch. 10; secondary 1D model",
        "numbers": [
            num("time for the steam to cross it", [("sec", "headline.hp_turbine_transit_ms")],
                sec_to_s_from_ms, "0.062 s"),
            num("power on the shaft", [("sec", "cycle.powers_mw.hp_shaft")], lambda p: fmt(p) + " MW", "459 MW"),
            num("stages on each side of the double flow", [("plant", "turbine.hp.stages_per_flow")], lambda n: fmt(n),
                "9"),
        ],
    },
    {
        "id": "moisture_separator_reheaters", "name": "Moisture separator reheaters", "circuit": "secondary",
        "blurb": "Removes the water droplets from the steam leaving the high-pressure turbine, and reheats it.",
        "source": "Wolf Creek USAR ch. 10; secondary 1D model",
        "numbers": [
            num("moisture separator reheaters", [("plant", "msr.count")], lambda n: fmt(n)),
            num("steam temperature after reheating", [("sec", "cycle.state_points.after_second_reheater.t_c")],
                lambda t: fmt(t) + " °C", "255 °C"),
            num("time the steam stays in them", [("sec", "headline.msr_residence_s")],
                lambda s: fmt(s, 1) + " s"),
        ],
    },
    {
        "id": "lp_turbines", "name": "Low-pressure turbines", "circuit": "secondary",
        "blurb": "Low-pressure turbines take the reheated steam, expand it further and turn the same shaft.",
        "source": "Wolf Creek USAR ch. 10; secondary 1D model",
        "numbers": [
            num("time for the steam to cross them", [("sec", "headline.lp_turbine_transit_ms")],
                sec_to_s_from_ms, "0.088 s"),
            num("power on the shaft", [("sec", "cycle.powers_mw.lp_shaft")], lambda p: fmt(p) + " MW", "851 MW"),
            num("stages on each side of the double flow", [("plant", "turbine.lp.stages_per_flow")], lambda n: fmt(n),
                "7"),
        ],
    },
    {
        "id": "generator", "name": "Generator", "circuit": "secondary",
        "blurb": "The shaft turns the generator rotor inside a magnetic field, which makes the electricity sent to the grid.",
        "source": "Wolf Creek USAR ch. 10; secondary 1D model",
        "numbers": [
            num("electric output, gross", [("sec", "headline.gross_power_mw")], lambda p: fmt(p) + " MW",
                "1,255 MW"),
            num("efficiency, gross", [("sec", "headline.gross_efficiency_percent")],
                lambda e: fmt(e, 1) + " %", "35.2 %"),
            num("generator rating", [("plant", "turbine.generator.rating_mva")], lambda m: fmt(m) + " MVA"),
        ],
    },
    {
        "id": "condenser", "name": "Condenser", "circuit": "secondary",
        "blurb": "Steam gives its heat to the circulating water in tube bundles and turns back into liquid water.",
        "source": "Wolf Creek USAR ch. 10; secondary 1D model",
        "numbers": [
            num("steam pressure", [("sec", "cycle.state_points.lp_exhaust.p_pa")],
                lambda p: "%s bar" % fmt(p / 1e5, 3), "0.088 bar"),
            num("steam temperature", [("sec", "cycle.state_points.lp_exhaust.t_c")],
                lambda t: fmt(t) + " °C", "43 °C"),
            num("condenser shells, one under each low-pressure turbine", [("plant", "condenser.shell_count")], lambda n: fmt(n), "3"),
            num("heat given to the water", [("sec", "headline.condenser_duty_mw")], lambda q: fmt(q) + " MW"),
        ],
    },
    {
        "id": "feedwater", "name": "Feedwater train", "circuit": "secondary",
        "blurb": "Pumps and heaters send the condensed water back to the steam generators, heated on the way.",
        "source": "Wolf Creek USAR ch. 10; secondary 1D model",
        "numbers": [
            num("feedwater temperature", [("plant", "sg_secondary.feedwater_temperature")],
                lambda t: fmt(t) + " °C", "230 °C"),
            num("feedwater pumps", [("plant", "condensate_feedwater.feedwater_pump_count")],
                lambda n: fmt(n)),
            num("pump speed", [("plant", "condensate_feedwater.feedwater_pump_speed_rpm")],
                lambda r: fmt(r) + " rpm"),
        ],
    },
    {
        "id": "circulating_water", "name": "Circulating water pipes", "circuit": "cooling",
        "blurb": "Pipes carry cold water from the cooling tower to the condenser and warm water back, most of them buried.",
        "source": "Callaway FSAR ch. 10; tertiary 1D model",
        "numbers": [
            num("cooling water flow", [("ter", "headline.cw_flow_m3_s")], lambda q: fmt(q, 1) + " m³/s",
                "33.4 m³/s"),
            num("cold water", [("plant", "circulating_water.cold_temperature")],
                lambda t: fmt(t, 1) + " °C", "26.7 °C"),
            num("warm water, after the condenser",
                [("plant", "circulating_water.cold_temperature"), ("plant", "circulating_water.temperature_rise")],
                lambda c, r: fmt(c + r, 1) + " °C", "43.4 °C"),
        ],
    },
    {
        "id": "pumphouse", "name": "Circulating water pump house", "circuit": "cooling",
        "blurb": "The pumps that push the circulating water through the condenser and up to the cooling tower are in this building.",
        "source": "Callaway FSAR ch. 10; tertiary 1D model; layout estimate",
        "numbers": [
            num("circulating water pumps", [("plant", "circulating_water.pump_count")],
                lambda n: fmt(n)),
            num("pump head", [("ter", "tower.pump.head_m")], lambda h: fmt(h, 1) + " m"),
            num("pump power", [("ter", "tower.pump.power_mw")], lambda p: fmt(p, 1) + " MW"),
        ],
    },
    {
        "id": "cooling_tower", "name": "Cooling tower", "circuit": "cooling",
        "blurb": "Warm water falls through the fill, and part of it evaporates into the air that rises through the tower.",
        "source": "Callaway FSAR ch. 10; tertiary 1D model; cooling tower CFD",
        "numbers": [
            num("of the water evaporates per pass", [("ter", "headline.evaporation_percent")],
                lambda e: fmt(e, 1) + " %", "2.2 %"),
            num("air through the tower", [("const", "CFD_AIR_MASS_FLOW_KG_S")],
                lambda a: sig2(a / 1000.0) + " t/s", "32 t/s"),
            num("air speed at the exit", [("const", "CFD_EXIT_SPEED_MS")], lambda v: fmt(v, 1) + " m/s",
                "5.9 m/s"),
            num("visible plume length", [("const", "CFD_PLUME_EXTENT_M")],
                lambda d: "about " + sig2(d) + " m", "about 640 m"),
        ],
    },
    {
        "id": "containment", "name": "Containment building", "circuit": "site",
        "blurb": "Concrete shell with a steel liner around the reactor, the steam generators and the primary loops.",
        "source": "Estimates for a four-loop PWR containment (Callaway FSAR 1.2.5 for its type)",
        "numbers": [
            num("inner radius, estimate", [("plant", "containment.inner_radius")], lambda r: fmt(r, 1) + " m"),
            num("concrete wall, estimate", [("plant", "containment.wall_thickness")],
                lambda t: fmt(t, 2) + " m"),
            num("free volume, estimate", [("plant", "containment.free_volume")],
                lambda v: fmt(v) + " m³"),
        ],
    },
    {
        "id": "turbine_hall", "name": "Turbine hall", "circuit": "site",
        "blurb": "Houses the turbines, the generator and the operating floor, next to the containment.",
        "source": "Layout estimate (integrator), not from a plot plan",
        "numbers": [
            num("long, along the shaft, estimate", [("plant", "site.turbine_building.length")],
                lambda v: fmt(v) + " m"),
            num("wide, estimate", [("plant", "site.turbine_building.width")], lambda v: fmt(v) + " m"),
            num("high above grade, estimate", [("plant", "site.turbine_building.height_above_grade")],
                lambda v: fmt(v) + " m"),
        ],
    },
    {
        "id": "auxiliary_buildings", "name": "Auxiliary, control, fuel and diesel buildings", "circuit": "site",
        "blurb": "Support buildings: auxiliary systems, control room, fuel handling and the diesel generators.",
        "source": "Layout estimate (integrator), simple boxes",
        "numbers": [
            num("buildings: auxiliary, control, fuel, diesel", [("plant", "site.other_buildings")], lambda b: fmt(len(b))),
            num("tallest, estimate", [("plant", "site.other_buildings")],
                lambda b: fmt(max(x["h"] for x in b)) + " m"),
        ],
    },
    {
        "id": "switchyard", "name": "Switchyard and grid lines", "circuit": "site",
        "blurb": "Transformers and switchyard that connect the plant to the high-voltage lines of the grid.",
        "source": "Wolf Creek USAR ch. 10; layout estimate",
        "numbers": [
            # Own load = USAR gross rating minus the estimated net output (both plant.json); grid = model gross minus it.
            num("sent to the grid, estimate",
                [("sec", "headline.gross_power_mw"), ("plant", "turbine.gross_power"), ("plant", "turbine.net_power")],
                lambda g, r, n: "about " + fmt(round(g - (r - n) / 1e6, -1)) + " MW"),
            num("used by the plant itself, estimate", [("plant", "turbine.gross_power"), ("plant", "turbine.net_power")],
                lambda r, n: fmt((r - n) / 1e6) + " MW"),
        ],
    },
]


def check_constants():
    path = os.path.join(MODEL_OUT, CFD_SUMMARY)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    for key, (_, quote) in CONSTANTS.items():
        assert quote in text, "constant %s not found in %s" % (key, path)


def main():
    check_constants()
    assert [e["id"] for e in EQUIPMENT] == EQUIP_IDS, "equipment ids or order differ from the contract"
    out_equipment = []
    for spec in EQUIPMENT:
        blurb = spec["blurb"]
        assert len(blurb) <= 140, (spec["id"], len(blurb))
        assert not any(c.isdigit() for c in blurb), (spec["id"], "blurb must not type numbers")
        assert "—" not in blurb and "–" not in blurb, spec["id"]
        numbers = []
        for n in spec["numbers"]:
            pairs = [lookup(alias, key) for alias, key in n["refs"]]
            text = n["render"](*[value for value, _ in pairs])
            if n["expect"] is not None:
                assert text == n["expect"], (spec["id"], n["label"], text, n["expect"])
            print("%-26s %-28s %-22s <- %s" % (spec["id"], n["label"], text,
                                              " + ".join(src for _, src in pairs)))
            numbers.append({"value": text, "label": n["label"]})
        assert 2 <= len(numbers) <= 4, spec["id"]
        out_equipment.append({
            "id": spec["id"], "name": spec["name"], "circuit": spec["circuit"],
            "blurb": blurb, "numbers": numbers, "source": spec["source"],
        })
    doc = {"version": 1, "circuits": CIRCUITS, "equipment": out_equipment}
    path = os.path.join(REPO, "docs", "viewer", "equipment.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
