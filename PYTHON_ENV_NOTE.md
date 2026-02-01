# IMPORTANT: Python Environment Note

## Issue Detected

You have multiple Python installations on your system:
- Python 3.11 at `/opt/local/bin/python3` (MacPorts)
- Python 3.13 at `/usr/local/bin/python3` (Homebrew or official installer)

When you run `python3`, your system uses Python 3.11 from MacPorts.

## Solution Applied

Installing all packages to Python 3.11 using:
```bash
python3 -m pip install [packages] --user
```

## Alternative: Use Specific Python Version

If you want to use Python 3.13 instead:
```bash
/usr/local/bin/python3.13 run_all_models.py
```

## Current Status

Installing packages to Python 3.11... This will take a few minutes.

## Once Installation Completes

Just run:
```bash
python3 run_all_models.py
```

Everything should work correctly!
