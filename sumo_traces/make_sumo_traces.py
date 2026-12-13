"""Generate realistic vehicular traces with SUMO for FogAgentSim (mobility = "trace").

Typical use (real city map exported from openstreetmap.org -> Export):
    python make_sumo_traces.py --osm map.osm --out city_traces.csv

Quick self-test without a map (irregular random road network):
    python make_sumo_traces.py --demo --out demo_traces.csv

What it does
  1. netconvert : OSM -> SUMO road network (cars only, real traffic lights).
  2. randomTrips: inserts N vehicles during the first 200 s.
  3. generateContinuousRerouters: vehicles never leave the map; at every junction they
     pick the next road at random (default turn probabilities right/straight/left =
     25/50/25, as in 3GPP TR 25.942), so every vehicle drives for the whole run.
  4. sumo       : microscopic simulation (car following, lane changes, signals),
     floating-car-data (FCD) every 1 s.
  5. FCD -> CSV : columns t,veh,x,y,speed (metres, m/s).

Requirements: SUMO >= 1.15 (Windows installer from https://eclipse.dev/sumo, or
`pip install eclipse-sumo`). SUMO_HOME must point to the installation, or the
`sumo` Python package must be importable.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


# MoST (Monaco SUMO Traffic) scenario, L. Codeca and J. Haerri, IEEE VNC 2017 (GPLv3)
MOST_URL = "https://raw.githubusercontent.com/lcodeca/MoSTScenario/master/scenario/in/most.net.xml"
MONACO_BOX = "7.4118,43.7289,7.4342,43.7451"   # about 1.8 km x 1.8 km around Monaco / Monte Carlo


def sumo_home():
    h = os.environ.get("SUMO_HOME")
    if h and os.path.isdir(os.path.join(h, "tools")):
        return h
    try:
        import sumo  # pip install eclipse-sumo
        return sumo.SUMO_HOME
    except ImportError:
        sys.exit("SUMO not found: install SUMO and set SUMO_HOME (see the guide).")


def binary(name, home):
    for cand in (os.path.join(home, "bin", name), os.path.join(home, "bin", name + ".exe")):
        if os.path.exists(cand):
            return cand
    p = shutil.which(name)
    if p:
        return p
    sys.exit(f"cannot find SUMO program '{name}'")


def largest_scc_edges(netfile, tools):
    """Edges of the largest strongly connected component for cars (vehicles can never get stuck)."""
    sys.path.append(tools)
    import sumolib
    net = sumolib.net.readNet(netfile)
    edges = [e for e in net.getEdges() if e.allows("passenger") and e.getFunction() != "internal"]
    ids = {e.getID() for e in edges}
    succ = {e.getID(): [t.getID() for t in e.getOutgoing() if t.getID() in ids] for e in edges}
    index, low, on, stack, comps, counter = {}, {}, set(), [], [], [0]
    for root in succ:                                  # iterative Tarjan
        if root in index:
            continue
        work = [(root, iter(succ[root]))]
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on.add(root)
        while work:
            v, it = work[-1]
            pushed = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(succ[w])))
                    pushed = True
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            if pushed:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                comps.append(comp)
    best = max(comps, key=len)
    print(f"largest strongly connected component: {len(best)} of {len(ids)} car edges", flush=True)
    return best


def keep_scc(net, home, tools, work):
    for _ in range(3):
        best = largest_scc_edges(net, tools)
        lst = os.path.join(work, "scc_edges.txt")
        with open(lst, "w") as f:
            f.write("\n".join(best))
        tmp = net + ".tmp.xml"
        run([binary("netconvert", home), "-s", net, "-o", tmp, "--keep-edges.input-file", lst])
        os.replace(tmp, net)
        if len(largest_scc_edges(net, tools)) == len(best):
            break


def run(cmd):
    print(">>", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit(f"command failed: {cmd[0]}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm", help="OpenStreetMap file (.osm) exported from openstreetmap.org")
    ap.add_argument("--demo", action="store_true", help="use a random irregular network (self-test)")
    ap.add_argument("--monaco", action="store_true",
                    help="real map without OpenStreetMap access: road network of the published MoST "
                         "scenario (Monaco, Codeca & Haerri 2017), downloaded from GitHub and cropped")
    ap.add_argument("--net", help="existing SUMO network (.net.xml) instead of --osm")
    ap.add_argument("--crop-geo", help="keep only minlon,minlat,maxlon,maxlat of the network")
    ap.add_argument("--vehicles", type=int, default=400, help="number of vehicles (agents + predictor data)")
    ap.add_argument("--end", type=float, default=4600.0, help="simulated seconds")
    ap.add_argument("--turns", default="25,50,25,0", help="right,straight,left,u-turn percentages")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work", default="sumo_work", help="folder for intermediate SUMO files")
    ap.add_argument("--out", default="city_traces.csv")
    a = ap.parse_args()
    if not (a.osm or a.demo or a.monaco or a.net):
        sys.exit("give --osm map.osm, --monaco, --net file.net.xml (or --demo for a self-test)")

    home = sumo_home()
    tools = os.path.join(home, "tools")
    os.makedirs(a.work, exist_ok=True)
    net = os.path.join(a.work, "net.net.xml")
    trips = os.path.join(a.work, "trips.trips.xml")
    routes = os.path.join(a.work, "routes.rou.xml")
    rer = os.path.join(a.work, "rerouters.add.xml")
    fcd = os.path.join(a.work, "fcd.xml")

    # 1. road network
    if a.demo:
        run([binary("netgenerate", home), "--rand", "--rand.iterations", "400", "--rand.min-distance", "80",
             "--rand.max-distance", "250", "--default.lanenumber", "1", "--default.speed", "13.9",
             "--tls.guess", "true", "--seed", a.seed, "-o", net])
    elif a.monaco or a.net:
        src = a.net
        if a.monaco:
            src = os.path.join(a.work, "most.net.xml")
            if not os.path.exists(src):
                import urllib.request
                url = MOST_URL
                print("downloading", url, flush=True)
                urllib.request.urlretrieve(url, src)
            a.crop_geo = a.crop_geo or MONACO_BOX
        cmd = [binary("netconvert", home), "-s", src, "-o", net, "--keep-edges.by-vclass", "passenger",
               "--remove-edges.isolated", "true", "--keep-edges.components", "1", "--tls.default-type", "static"]
        if a.crop_geo:
            cmd += ["--keep-edges.in-geo-boundary", a.crop_geo]
        run(cmd)
    else:
        run([binary("netconvert", home), "--osm-files", a.osm, "-o", net,
             "--keep-edges.by-vclass", "passenger", "--remove-edges.isolated", "true",
             "--geometry.remove", "true", "--ramps.guess", "true", "--junctions.join", "true",
             "--tls.guess-signals", "true", "--tls.discard-simple", "true", "--tls.join", "true",
             "--tls.default-type", "static", "--keep-edges.components", "1"])

    # keep only roads from which every other road can be reached (no dead ends at the map border)
    keep_scc(net, home, tools, a.work)

    # 2. vehicles inserted during the first 200 s
    period = 200.0 / a.vehicles
    run([sys.executable, os.path.join(tools, "randomTrips.py"), "-n", net, "-o", trips, "-r", routes,
         "-b", "0", "-e", "200", "-p", f"{period:.4f}", "--seed", a.seed, "--min-distance", "200",
         "--validate", "--vehicle-class", "passenger"])

    # 3. continuous random re-routing so that no vehicle leaves the map
    run([sys.executable, os.path.join(tools, "generateContinuousRerouters.py"), "-n", net, "-o", rer,
         "-T", a.turns, "--vclass", "passenger", "-b", "0", "-e", a.end + 100])

    # 4. microscopic simulation with FCD output every second
    run([binary("sumo", home), "-n", net, "-r", routes, "-a", rer, "--begin", "0", "--end", a.end,
         "--step-length", "1", "--fcd-output", fcd, "--seed", a.seed, "--no-step-log", "true",
         "--ignore-route-errors", "true", "--time-to-teleport", "300", "--duration-log.statistics", "true"])

    # 5. FCD -> CSV (streaming parse: the XML can be a few hundred MB)
    n_rows, vehs, spd = 0, set(), 0.0
    xs, ys = [], []
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "veh", "x", "y", "speed"])
        t = None
        for ev, el in ET.iterparse(fcd, events=("start", "end")):
            if ev == "start" and el.tag == "timestep":
                t = float(el.get("time"))
            elif ev == "end" and el.tag == "vehicle":
                x, y, v = float(el.get("x")), float(el.get("y")), float(el.get("speed"))
                w.writerow([f"{t:.1f}", el.get("id"), f"{x:.2f}", f"{y:.2f}", f"{v:.2f}"])
                n_rows += 1
                vehs.add(el.get("id"))
                spd += v
                if n_rows % 50 == 0:
                    xs.append(x)
                    ys.append(y)
                el.clear()
            elif ev == "end" and el.tag == "timestep":
                el.clear()
    print(f"\nwrote {a.out}: {n_rows} rows, {len(vehs)} vehicles, mean speed {spd / max(n_rows, 1):.1f} m/s")
    if xs:
        print(f"area: {max(xs) - min(xs):.0f} m x {max(ys) - min(ys):.0f} m "
              f"(fog cells of 300 m: about {int((max(xs) - min(xs)) // 300 + 1)} x {int((max(ys) - min(ys)) // 300 + 1)})")


if __name__ == "__main__":
    main()
