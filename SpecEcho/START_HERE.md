# Start Here — SpecEcho 4.3.2

## Run the application

### Windows

1. Extract the project folder.
2. Double-click `start_windows.bat`.
3. Wait for dependency installation and Flask startup.
4. Open <http://127.0.0.1:5000>.

### macOS / Linux

```bash
chmod +x start_macos_linux.sh
./start_macos_linux.sh
```

### Manual launch

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

## First dashboard session

1. Select the camera and microphone you want to use.
2. Wait for both devices to report a live state.
3. Place a known item in the camera region and perform a scan using the live workflow.
4. Review the acoustic, optical, fusion, decision, and virtual-route panels.
5. Use verification controls to record independently known material labels.
6. Export diagnostic or batch records when you need to review a session.

## Preserve your local records

The application creates `data/` automatically. It stores calibration, verified samples, audit history, and benchmark state. Back up this directory before replacing or moving the project. It is intentionally not included in the public repository package.

## Run the software test suite

```bash
python tests/run_portable_tests.py
```

The portable suite is hardware-independent. Passing tests validate software paths and generated fixtures, not real-material accuracy or live device performance.

For the full system story, see `README.md` and the `docs/` folder.
