"""SAM 2 tracking variants: the arguments of scripts/sam2_pure.py and the tag of their output files.

"looks" (the default) uses robot appearance, plate looks and snapping; "looksv" is the same without the off-field
check, plate looks and snapping. No imports, so the cloud driver can read it without the analysis packages.
"""
VARIANTS = {"looks": (["--non-overlap", "mem", "--reprompt", "--strict", "--looks"], "_rp_looks"),
            "looksv": (["--non-overlap", "mem", "--reprompt", "--strict", "--looks", "--no-off-field", "--no-plate-looks",
                        "--no-snap"], "_rp_looksv")}
VARIANT = "looks"
