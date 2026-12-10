import json
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
FROST_CLIENT_ID = os.getenv("FROST_CLIENT_ID")

stations = [
    "SN94800",
    "SN93700",
    "SN90450",
    "SN89350",
    "SN83300",
    "SN77850",
    "SN71550",
    "SN73800",
    "SN63420",
    "SN66850",
    "SN50540",
    "SN54600",
    "SN47300",
    "SN25540",
    "SN5350",
    "SN1650",
    "SN18700",
    "SN14550",
    "SN42650",
    "SN38600",
]

r = requests.get(
    "https://frost.met.no/sources/v0.jsonld",
    params={"ids": ",".join(stations)},
    auth=(FROST_CLIENT_ID, ""),
    timeout=120,
)
r.raise_for_status()
with open("data/stations.json", "w") as f:
    json.dump(r.json(), f, indent=2, ensure_ascii=False)
print(f"Saved {len(r.json()['data'])} stations to stations.json")


URL = "https://frost.met.no/observations/v0.jsonld"

periods = ["1957-07-01/1990-07-01", "1990-07-01/2026-07-01"]

rows = []

for station in stations:
    station_rows = []
    for period in periods:
        params = {
            "sources": station,
            "elements": "surface_snow_thickness",
            "referencetime": period,
            "timeoffsets": "PT6H",
            "timeresolutions": "P1D",
        }
        r = requests.get(URL, params=params, auth=(FROST_CLIENT_ID, ""), timeout=120)

        if r.status_code != 200:
            print(f"{station} {period}: error {r.status_code} {r.text[:200]}")
            continue

        for item in r.json()["data"]:
            for obs in item["observations"]:
                station_rows.append(
                    {
                        "station_id": station,
                        "date": item["referenceTime"][:10],
                        "snow_depth_cm": obs["value"],
                    }
                )
        time.sleep(1)

    print(f"{station}: {len(station_rows)} days")
    rows.extend(station_rows)

dataset = pd.DataFrame(rows)
dataset.to_csv("data/snow_daily.csv", index=False)
print(f"\nSaved {len(dataset)} rows to snow_daily.csv")
