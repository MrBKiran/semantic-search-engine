"""A tiny original collection for tests and the demo."""
import pandas as pd

NOTES = [
    ("Storing fresh bread", "Keep a loaf in a paper bag at room temperature. A fridge makes the crumb firm sooner."),
    ("Storing fresh bread dough", "Raw dough can rest in a fridge overnight. The cold slows the yeast."),
    ("Bicycle tyre pressure", "Narrow road tyres need more air than wide ones. Check them every week."),
    ("Fixing a flat wheel", "Remove the inner tube, find the hole, roughen the rubber and glue on a patch."),
    ("Watering house plants", "Wait until the top of the soil is dry. Too much water rots the roots."),
    ("Repotting a cactus", "Use gritty soil and leave it unwatered for a week after the move."),
    ("Reading a rain gauge", "Look at the bottom of the curved surface and note the depth in millimetres."),
    ("Why leaves turn yellow", "Overwatering, poor light or a lack of nitrogen can all drain the green."),
    ("Choosing a hiking boot", "Try boots late in the day, when feet are slightly larger, and wear thick socks."),
    ("Cleaning a cast iron pan", "Wipe it, rinse with hot water, dry it on the stove and rub in a little oil."),
    ("Setting up a tent in wind", "Peg the windward side first and keep the doors zipped while you raise the poles."),
    ("Keeping a sourdough starter", "Feed it flour and water daily, or weekly if it lives in the fridge."),
]
QUERIES = {"q1": "how do I repair a puncture", "q2": "bread in the fridge", "q3": "my plant is losing its colour",
           "q4": "tyre pressure"}
RELEVANT = {"train": {"q1": {"n03"}, "q2": {"n00", "n01"}}, "test": {"q3": {"n07"}, "q4": {"n02"}}}


def docs():
    return pd.DataFrame([{"_id": f"n{i:02d}", "title": t, "text": b} for i, (t, b) in enumerate(NOTES)])
