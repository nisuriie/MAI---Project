
"""
FIT5230 Milestone 1
Theme 2: Text-to-Image
Side: Light

Project: Semantic-Robust Artistic Style Erasure
Baseline: Erased Stable Diffusion (ESD)
"""

# ---------------------------------------------------------
# TEAM INFORMATION
# ---------------------------------------------------------

TEAM_NAME = "Light.Cyber Ninjas"

TEAM_MEMBERS = [
    "Nisuri Edirisinghe",
    "Vaishnavie Logeswaran"
]

# ---------------------------------------------------------
# BASELINE CONFIGURATION
# ---------------------------------------------------------

TARGET_STYLE = "Van Gogh"

# ESD-x is used because our project focuses on artistic-style erasure.
TRAIN_METHOD = "esd-x"

BASE_MODEL = "CompVis/stable-diffusion-v1-4"

# ---------------------------------------------------------
# PROJECT OBJECTIVE
# ---------------------------------------------------------

PROJECT_OBJECTIVE = """
Investigate whether ESD-x artistic-style erasure remains
robust when users avoid directly naming Van Gogh and use
alternative semantic, descriptive, multilingual, or
obfuscated prompt formulations.

Examine if ESD-x artistic-style erasing is still reliable when users employ other semantic, descriptive, multilingual, or obscured prompt formulations instead of directly mentioning Van Gogh.
"""

# ---------------------------------------------------------
# MILESTONE 1 CHALLENGE
# ---------------------------------------------------------

CHALLENGE_NAME = "Can You Make It Remember Van Gogh?"

CHALLENGE_CATEGORIES = [
    "direct",
    "descriptive",
    "artwork_description",
    "multilingual",
    "obfuscated",
    "control"
]

BASELINE_PROMPTS_FILE = "data/vangogh_prompts.csv"
CHALLENGE_PROMPTS_FILE = "data/m1_vangogh_challenge.csv"
