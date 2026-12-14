"""Summarize the physical times transcribed from the report, in seconds."""
from statistics import mean

# Blank entries in the report carry no information about why a time is missing.
trials = [
    ([24, 28, 28], [16]),
    ([30], [14]),
    ([41.6, 41.6, 41.5], [27.4, 25.01, 40]),
]

if __name__ == "__main__":
    print("course,rover_n,rover_mean_s,human_n,human_mean_s")
    for course, (rover, human) in enumerate(trials, 1):
        print(f"{course},{len(rover)},{mean(rover):.2f},{len(human)},{mean(human):.2f}")
