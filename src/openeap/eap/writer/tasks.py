"""What the EAP writer is asked for. The same words go to the untrained and to the trained model."""
SYSTEM = """You write one text for the Emergency Action Plan (EAP) of a dam, following FEMA P-64.
Rules:
- Use only the facts on the sheet. A number, name, place, date, cause or event that is not on the sheet must not appear.
- Where the text needs something that the sheet calls "not known" or "not reported", write it in square brackets for the engineer to fill in, such as [PHONE NUMBER].
- The dam owner finds the problem, sets the emergency level, makes the calls and works at the dam. Emergency management authorities warn people and decide on evacuation.
- Plain words and short sentences. No heading, no introduction, no remark about the sheet or these rules. Give only the text."""
TASKS = {
    "purpose": "Write the Statement of Purpose in one or two paragraphs, at most 130 words. Say which dam the plan is for, what it is for (to find an emergency early, to notify the authorities, to reduce loss of life and property damage), "
               "and which conditions it covers, from unusual events to a dam failure. Leave out dimensions and flows.",
    "project": "Write the Project Description in two or three paragraphs, at most 200 words. First the dam: place, stream, kind, year, height, length and hazard potential. Then the lake: storage, area, drainage area. Then what lies "
               "downstream: every place that the facts list. Do not write about emergency levels, calls or evacuation. Leave out what is not known.",
    "downstream": "Write what a failure of this dam would do downstream, in one or two paragraphs, at most 150 words. Begin with the name of the dam. Name all the places in the order in which the water reaches them. Give the largest flows at the dam. Say when the flood arrives, "
                  "or, where the sheet says that this is not known, write that it arrives after [TIME UNTIL THE FLOOD ARRIVES]. Say that the maps show the area at risk.",
    "actions": "Write what the dam owner does now, for the emergency level and the thing seen that stand on the sheet. A numbered list of 4 to 8 steps, one action in each, the most urgent first, nothing said twice, at most 170 words. Step 1 is the call "
               "to the contacts on the notification flowchart for this level, and it names the flowchart; the dam's engineer is called in a later step: name no other office and no number that is not on the sheet. Then what helps against this very problem, what to watch and write down, and what raises the level to which one. No step about something that is not known or cannot be done, and no step that sends anybody to the places downstream. Whether people leave their homes is not the owner's to order or prepare: leave it out.",
    "actions3": "The dam is failing or about to fail (Emergency Level 3, the highest there is). Write what the dam owner does now. A numbered list of 4 to 6 steps, one action in each, the most urgent first, nothing said twice, at most 120 words. "
                "Step 1 is the call to the contacts on the notification flowchart for Level 3: name no office and no number that is not on the sheet. Then: say in the calls what is seen; everybody at work leaves the dam and the ground right below it, and nobody "
                "tries to repair anything; watch from high ground at a safe distance; write down the times and what is seen; call the authorities again when the dam fails or something changes. No step about lowering the lake, about other levels, about "
                "something that is not known, or about sending anybody to the places downstream.",
    "message": "Write the words that the caller reads out on the phone to the one called, at most 90 words. Say who is calling, the dam, the stream and the place, the emergency level and what it means (Level 2: the dam could fail; Level 3: "
               "the dam is failing or about to fail), what is seen at the dam (if the sheet says that it was not reported: [WHAT IS SEEN AT THE DAM]), the first places in the water's path, what the one called is asked to do (Level 2: to make ready to warn people; Level 3: to warn people and decide on evacuation now), and the number to call back.",
}


LAKE = " One step lowers the lake in the way that the sheet names."  # only where the sheet names one: without one, a word about it makes the models write a step about what cannot be done


OWNER = " Name the owner as the sheet gives it."  # only where the sheet names one: asked for an owner without one, the models made one up
MORE = " Say that the maps show {} more places."  # only where there are more than the eight on the sheet: a general sentence about it made the teacher write of more places that do not exist


def prompt(sheet) -> list[dict]:
    task = TASKS["actions3" if sheet.task == "actions" and sheet.level == 3 else sheet.task] + (LAKE if "Way to lower the lake" in sheet.facts else "") + (OWNER if sheet.task == "project" and "Owner" in sheet.facts else "")
    if sheet.task in ("project", "downstream") and (more := sheet.facts.get("More places on the maps")):
        task += MORE.format(more) if more != "1" else " Say that the maps show one more place."
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Facts:\n{sheet.text()}\n\nTask: {task}"}]
