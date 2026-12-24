"""The modeling expert: reads what HEC-HMS and HEC-RAS did, says what went wrong or looks wrong, and proposes what to do about it.

case.py      measures a finished HEC-RAS plan or HEC-HMS run (any project, not only OpenEAP's)
signs.py     turns the measurements into named numbers that can be judged (water balance, breach against formulas, wave speed, ...)
problems.py  the list of known HEC errors and mistakes: how each shows itself, its cause, the manual's page, the ways to fix it
"""
