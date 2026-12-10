# Norway Snow Depth Visualisation

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python vis.py
```

## Re-fetching the data

To re-fetch the data, get a client ID from the [Frost API](https://frost.met.no/howto.html) and add it to a `.env` file in the project folder:

```
FROST_CLIENT_ID=your-client-id
```

Then run `python snow_script.py`.

```bash
python snow_script.py
```
