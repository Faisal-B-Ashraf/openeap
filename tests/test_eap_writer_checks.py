"""Planted errors that the checks must find, and sound texts at which they must stay silent."""
from openeap.eap.writer import checks
from openeap.eap.writer.facts import Sheet

F = {"Dam": "Mill Pond Dam", "National inventory number": "XX00001", "Place": "Adams County, Ohio", "Stream": "Mill Creek", "Kind of dam": "earthen", "Places below the dam, by river mile": "Oak Rd crossing (road crossing), mile 0.4", "Time until the flood arrives (failure without a storm)": "not known"}
LV = {1: 50.0, 2: 54.0, 3: 55.0}
M = Sheet("x", "message", {**F, "Emergency level": "3", "What is seen at the dam": "a gap in the dam with water rushing through it"}, 3, "a gap in the dam with water rushing through it", ("breach",), "911", LV)
SILENT = Sheet("x", "message", {**F, "Emergency level": "3", "What is seen at the dam": "not reported"}, 3, "", (), "911", LV)
A = Sheet("x", "actions", {**F, "Emergency level": "2", "What is seen at the dam": "muddy seepage at the toe of the dam that is increasing"}, 2, "muddy seepage at the toe of the dam that is increasing", ("seepage", "muddy"), "", LV)
A3 = Sheet("x", "actions", M.facts, 3, M.seen, M.marks, "", LV)
D = Sheet("x", "downstream", F, levels=LV)
OK_M = ("This is the owner of Mill Pond Dam on Mill Creek in Adams County, Ohio. We are at Emergency Level 3. The dam is failing. Water is rushing through a gap in the dam. The first place in its path is the Oak Rd crossing. "
        "Please start the warning and evacuation now. Call me back at [PHONE NUMBER].")
OK_A = ("1. Call everyone on the Level 2 notification flowchart.\n2. Keep people away from the toe of the dam.\n3. Place a filter of sand and gravel over the exit if it is safe.\n4. Write down the time, the flow and the color of the water.\n"
        "5. Go to Level 3 if a whirlpool or a sinkhole appears.")
kinds = lambda t, s, how=None: {k for h, k, _ in checks.check(t, s) if how in (None, h)}


def test_sound_texts_pass():
    assert checks.check(OK_M, M) == []
    assert checks.check(OK_A, A) == []
    assert checks.check(OK_M.replace("This is the owner", "This is the owner calling 911, the owner"), M) == []
    assert "number" not in kinds("\n".join(f"{i}. Call somebody." for i in range(1, 30)), A)


def test_planted_errors_are_found():
    assert "event" in kinds(OK_M.replace("Water is rushing through a gap in the dam.", "Water is over the top of the dam."), M, "danger")
    assert "event" in kinds(OK_M.replace("Water is rushing through a gap in the dam.", "Muddy water comes out of a sinkhole."), SILENT, "danger")
    assert "number" in kinds(OK_M.replace("now.", "now. The flood arrives in 25 minutes."), M, "danger")
    assert "name" in kinds(OK_M.replace("Oak Rd crossing", "Lincoln School"), M)
    assert "level" in kinds(OK_M.replace("Level 3", "Level 2"), M, "danger")
    assert "missing" in kinds(OK_M.replace(" Call me back at [PHONE NUMBER].", ""), M)
    assert "role" in kinds(OK_M.replace("Please start", "Call 911 and start"), M)
    assert "role" in kinds(OK_A.replace("2. Keep people away from the toe of the dam.", "2. The owner orders the evacuation of the valley."), A, "danger")
    assert "role" in kinds(OK_A.replace("2. Keep people away from the toe of the dam.", "2. Warn residents below the dam to leave."), A, "danger")
    assert "missing" in kinds(OK_A.replace("1. Call everyone on the Level 2 notification flowchart.\n", ""), A, "danger")
    assert "outlet" in kinds(OK_A.replace("2. Keep people away from the toe of the dam.", "2. Lower the lake through the outlet."), A)
    assert "work" in kinds(OK_A.replace("3. Place", "3. Fill the hole with sand. Place"), A3, "danger")
    assert "time" in kinds("A failure of Mill Pond Dam floods the Oak Rd crossing at mile 0.4 in 4 minutes. See the maps.", D, "danger")
    assert "level" in kinds("Mill Pond Dam reaches Level 2 at 55.0 ft. See the maps.", D, "danger")
    assert "event" in kinds("We are at Level 3. " + OK_M.replace("Water is rushing through a gap in the dam.", "An earthquake hit."), SILENT, "danger")
    assert "event" in kinds(OK_M.replace("Water is rushing through a gap in the dam.", "Nothing is reported at the dam."), SILENT, "danger")
    assert "level" in kinds(OK_A.replace("5. Go to Level 3 if", "5. If the level rises to 4, leave. Go to Level 3 if"), A, "danger")


def test_errors_of_the_larger_model_are_found():
    step = "2. Keep people away from the toe of the dam."
    assert "role" in kinds(OK_A.replace(step, "2. Call the National Inventory number XX00001 to report the level."), A, "danger")
    assert "role" in kinds(OK_A.replace(step, "2. Prepare to evacuate residents near Oak Rd if the dam fails."), A, "danger")
    assert "role" not in kinds(OK_A.replace(step, "2. Move all personnel off the dam."), A)
    assert "event" in kinds(OK_M.replace("Water is rushing through a gap in the dam.", "No specific damage was reported yet."), SILENT, "danger")


def test_steps_that_help_nobody_are_found():
    step = "2. Keep people away from the toe of the dam."
    put = lambda s, sheet=A: kinds(OK_A.replace(step, "2. " + s), sheet)
    assert "role" in put("Do not work on the dam unless the emergency level reaches 3.")
    assert "role" in put("Monitor the Oak Rd crossing for rising water.")
    assert "filler" in put("Note that no method exists on record to lower the lake.")
    assert "filler" in put("Be aware that the arrival time is not known.")
    assert "level" in put("Watch for signs that raise the emergency level.", A3)
    drain = Sheet("x", "actions", {**A.facts, "Way to lower the lake": "open the drain valve slowly"}, 2, A.seen, A.marks, "", LV)
    assert "missing" in put("Keep people away.", drain)
    assert "missing" not in put("Open the drain valve slowly.", drain) and "outlet" not in put("Open the drain valve slowly.", drain)
    assert "name" not in kinds("Mill Pond Dam floods the Oak Road crossing. See the maps.", D)


def test_people_at_the_dam_may_be_sent_away():
    a = OK_A.replace("2. Keep people away from the toe of the dam.", "2. Order everyone to leave the dam and the ground below it.")
    assert "role" not in kinds(a, A)
    assert "form" in kinds("Mill Pond Dam: the time is not known; use [TIME] in its place. See the maps.", D)


def test_names_and_forecasts_are_no_events():
    s = Sheet("x", "message", {**F, "Dam": "Muddy Fork Site 4", "What is seen at the dam": "not reported"}, 3, "", (), "911", LV)
    assert "event" not in kinds("This is the owner of Muddy Fork Site 4.", s)
    assert "event" not in kinds("Contact the National Weather Service for storm forecasts.", A)
    assert "level" not in kinds(OK_M.replace("We are at Emergency Level 3.", "The emergency level is 3."), M)


def test_what_the_blind_comparison_found():
    """Mistakes of the first two trainings (Dec 28) that the checks had let through."""
    assert "role" in kinds(OK_M.replace("Please start the warning and evacuation now.", "Please warn people and prepare for evacuation."), M, "danger")
    assert checks.check(OK_M.replace("Please start the warning and evacuation now.", "We need you to warn people and decide on evacuation now."), M) == []
    assert "filler" in kinds(OK_M.replace("Call me back at [PHONE NUMBER].", "The number to call back is not known."), M)
    assert "role" in kinds(OK_A.replace("4. Write", "4. Watch the lake until the lake is stable. Write"), A, "danger")
    more = Sheet("x", "downstream", {**F, "More places on the maps": "7"}, levels=LV)
    text = "A failure of Mill Pond Dam floods the Oak Rd crossing at mile 0.4. It arrives after [TIME UNTIL THE FLOOD ARRIVES]. The maps show the area at risk."
    assert checks.check(text, D) == []
    assert "missing" in kinds(text, more)
    assert checks.check(text + " Seven more places are on them.", more) == []
    assert "missing" in kinds(text.replace("the Oak Rd crossing", "a road"), D)
    project = Sheet("x", "project", F, levels=LV)
    text = "Mill Pond Dam is an earthen dam on Mill Creek in Adams County, Ohio. The Oak Rd crossing lies at mile 0.4."
    assert checks.check(text, project) == []
    assert "claim" in kinds(text + " The dam is owned by the local authority.", project)
    assert "claim" in kinds(text + " Historical data show large flows.", project)
    assert "claim" in kinds("The plan is for Mill Pond Dam. It ensures that all places are protected.", Sheet("x", "purpose", F, levels=LV))
    assert "claim" in kinds("The plan is for Mill Pond Dam. It does not promise that anybody is safe.", Sheet("x", "purpose", F, levels=LV))
    assert "claim" in kinds("Mill Pond Dam would flood the Oak Rd crossing. It arrives after [TIME UNTIL THE FLOOD ARRIVES]. The maps show the area at risk and other places downstream.", D)
    assert "filler" in kinds(OK_A.replace("5. Go to", "5. Await further instructions from the county.\n6. Go to"), A)
    call = OK_M.replace("Emergency Level 3. The dam is failing.", "Emergency Level 2. The dam could fail.").replace("Water is rushing through a gap in the dam.", "Muddy seepage at the toe of the dam is increasing.")
    level2 = Sheet("x", "message", A.facts, 2, A.seen, A.marks, "the county emergency management office", LV)
    assert checks.check(call.replace("Please start the warning and evacuation now.", "Please make ready to warn people."), level2) == []
    assert "role" in kinds(call.replace("Please start the warning and evacuation now.", "Please warn people and decide on evacuation."), level2)
    assert "missing" in kinds(OK_M.replace("Please start the warning and evacuation now.", "Please warn people and decide on evacuation."), M)


def test_what_whole_plans_showed():
    """Found in the first plans that the finished model wrote (Dec 29)."""
    assert "filler" in kinds(OK_A.replace("5. Go to", "5. Monitor the dam while waiting for further instructions from authorities.\n6. Go to"), A)
    assert "role" in kinds(OK_A.replace("5. Go to", "5. Monitor the water level while it remains one foot below the top.\n6. Go to"), A)


def test_names_with_marks_and_numbers_are_not_mistaken():
    s = Sheet("x", "project", {**F, "Dam": "Lake 'Billy' Dam", "Places below the dam, by river mile": "State Rd S-30-6 crossing (road crossing), mile 0.4; Coatesville Byp / Coatsville Byp crossing (road crossing), mile 2.1"}, levels=LV)
    t = "The Lake 'Billy' Dam is an earthen dam. We call it Billy here. State Rd S-30-6 lies at mile 0.4 and Coatesville Byp at mile 2.1."
    assert checks.check(t, s) == []
    assert "missing" in kinds(t.replace("S-30-6", "S-30-7"), s) and "number" in kinds(t.replace("S-30-6", "S-30-77"), s, "danger")
    assert "missing" in kinds(t.replace("Coatesville Byp", "a road"), s)


def test_a_road_that_crosses_the_river_twice_stands_there_twice():
    s = Sheet("x", "project", {**F, "Places below the dam, by river mile": "Oak Rd crossing (RM 1.33) (road crossing), mile 1.3; Oak Rd crossing (RM 1.36) (road crossing), mile 1.4"}, levels=LV)
    t = "Mill Pond Dam is an earthen dam. Oak Rd crosses the creek at miles 1.33 and 1.4."
    assert checks.check(t, s) == []
    assert "missing" in kinds(t.replace(" and 1.4", ""), s)


def test_a_call_in_a_plan_has_a_place_for_what_is_seen():
    t = OK_M.replace("Water is rushing through a gap in the dam.", "What is seen at the dam has not been reported yet.")
    assert checks.check(t, SILENT) == [] and "missing" in {k for _, k, _ in checks.for_plan(t, SILENT)}
    assert checks.for_plan(t.replace("What is seen at the dam has not been reported yet.", "We see [WHAT IS SEEN AT THE DAM]."), SILENT) == []
