"""Minimal SUMO/TraCI integration test.

Creates a simple network, runs a short simulation, and verifies TraCI communication works.
"""

import os
import sys
import tempfile
import subprocess

# Ensure SUMO_HOME is set
if "SUMO_HOME" not in os.environ:
    os.environ["SUMO_HOME"] = r"C:\Program Files (x86)\Eclipse\Sumo"

import traci
import sumolib


def create_minimal_network(tmpdir: str) -> str:
    """Create a minimal SUMO network with one road and one vehicle."""
    # Node file
    nodes = os.path.join(tmpdir, "test.nod.xml")
    with open(nodes, "w") as f:
        f.write("""<?xml version="1.0" encoding="UTF-8"?>
<nodes>
    <node id="A" x="0.0" y="0.0"/>
    <node id="B" x="500.0" y="0.0"/>
</nodes>
""")

    # Edge file
    edges = os.path.join(tmpdir, "test.edg.xml")
    with open(edges, "w") as f:
        f.write("""<?xml version="1.0" encoding="UTF-8"?>
<edges>
    <edge id="AB" from="A" to="B" numLanes="2" speed="13.89"/>
</edges>
""")

    # Build network
    net_file = os.path.join(tmpdir, "test.net.xml")
    subprocess.run(
        ["netconvert", "-n", nodes, "-e", edges, "-o", net_file],
        check=True,
        capture_output=True,
    )

    # Route file with one vehicle
    routes = os.path.join(tmpdir, "test.rou.xml")
    with open(routes, "w") as f:
        f.write("""<?xml version="1.0" encoding="UTF-8"?>
<routes>
    <vType id="car" accel="2.6" decel="4.5" length="5.0" maxSpeed="13.89"/>
    <route id="route0" edges="AB"/>
    <vehicle id="veh0" type="car" route="route0" depart="0"/>
</routes>
""")

    # SUMO config
    cfg = os.path.join(tmpdir, "test.sumocfg")
    with open(cfg, "w") as f:
        f.write(f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="{net_file}"/>
        <route-files value="{routes}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="100"/>
    </time>
</configuration>
""")
    return cfg


def test_traci_connection():
    """Test that we can start SUMO, connect via TraCI, and read vehicle data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = create_minimal_network(tmpdir)

        # Start SUMO (headless)
        traci.start(["sumo", "-c", cfg, "--no-warnings"])

        try:
            vehicle_seen = False
            for step in range(50):
                traci.simulationStep()
                vehicles = traci.vehicle.getIDList()
                if vehicles:
                    vehicle_seen = True
                    pos = traci.vehicle.getPosition("veh0")
                    speed = traci.vehicle.getSpeed("veh0")
                    if step == 0 or step % 10 == 0:
                        print(f"  Step {step}: veh0 pos=({pos[0]:.1f}, {pos[1]:.1f}) speed={speed:.2f} m/s")

            assert vehicle_seen, "Vehicle was never seen in simulation"
            print("TraCI connection test PASSED")

        finally:
            traci.close()


if __name__ == "__main__":
    test_traci_connection()
