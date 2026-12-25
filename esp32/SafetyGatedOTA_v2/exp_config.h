#pragma once
/* Thresholds of the on-device critical-class acceptance test (version 2). See make_releases_v2.py for how they were set. */
#define CT_MIN       0.70f   /* absolute floor for recall on the 60 critical-class images */
#define CT_MAX_DROP  0.10f   /* allowed drop versus the model in control (6 of 60 images) */
