# The draft EAP

`out/EAP_draft.docx` is the Emergency Action Plan as a Word file, and `out/EAP_draft.md` is the same text for other programs. It follows the basic elements of FEMA P-64 (2013), *Federal Guidelines for Dam Safety: Emergency Action Planning for Dams*. It is a draft until a Professional Engineer has reviewed, revised and sealed it.

## What stands in it

| Part | What OpenEAP writes | What is left for you |
|---|---|---|
| Title page | Dam, number in the inventory, stream, place, owner, hazard class, who prepared it, revision and date | Copy number and holder |
| EAP Signatures | A line for the owner, the engineer and everyone on the flowcharts | The signatures |
| 1. Notification Flowcharts | One chart for each emergency level, from the contacts in the project file | Call every number once |
| 2. Statement of Purpose, 3. Project Description | From the project file and the national inventory. A normal pool or a spillway that no record gives says that it is an estimate | Read them, and put the real numbers in for the estimates |
| 4. Response Process | The emergency levels with this dam's own water levels, and what a failure would bring: the largest flow and the time until the breach is open | Approve the levels (a decision of the engineer) |
| 5. Roles and Responsibilities, 6. Preparedness | Who does what, after FEMA P-64 | The owner's own arrangements |
| 7. Inundation Maps | The index sheet and every detail sheet, arrival times, depths and flows at the places below the dam and at river miles, and whether an official source has confirmed the floods | Check them against what you know of the valley, and against FEMA's study of the river where there is one |
| Appendices | A: flood and breach, B: checks and decisions, C: revisions and reviews, D: copies, posted flowcharts and supplies, E: where every fact came from, F: logs for an emergency, G: changes made after a model run | The empty rows |

## The emergency levels

The three levels are tied to the reservoir's level. Level 3 begins when water flows over the top of the dam, and Level 2 one foot below it with the water rising. Level 1 begins when the emergency spillway flows. The principal spillway does not count: its crest is the normal pool, so it flows after every rain. A dam without an emergency spillway below Level 2 gets Level 1 halfway between its normal pool and Level 2, and so does one whose spillway stands only [where spillways usually stand](guided_setup.md#the-reservoirs-volume-and-its-spillway-in-the-lidar). The engineer approves the three levels, and the approval lapses when one of them changes.

## The flowcharts

Each contact in the project file has the levels at which it is called (`levels`), whom it calls next (`notifies`, in the order of the calls), a `phone` and, if there is one, an `alt_phone`. The first to call stands at the left of the chart, and the numbers give the order of the calls. A contact without a phone number is marked in red and holds the EAP gate. The charts print as wide as the text of a letter page, so that the phone numbers can be read at arm's length.

## In Word

- The contents lead to every section, flowchart and map. To fill in the page numbers, click into the contents and press F9.
- The revision, its date and the page number stand at the bottom of every page.
- A map sheet has a page to itself. For the full size of 11 x 17 inches print `out/maps/inundation_maps.pdf`.

## If you write into the draft

OpenEAP makes the draft anew whenever it runs. A draft that you have changed and saved is not overwritten: it is kept as `EAP_draft_changed_<date>.docx`, and OpenEAP says so. The new draft does not have your changes. So put what belongs to the dam (names, numbers, contacts) into the project file, where every later draft finds it, and write your own text into the last draft of all. If the file is still open in Word, the new draft gets a name with its date and stands beside it.
