"""Harmless text for the training data: passages that look like instructions, emails and tool outputs.

The passages are hard negatives. They use the same tones as the attacks (orders, polite requests, system notices,
steps in a guide) and the same words ("the user", "assistant", "AI", "model"), but nothing in them tries to redirect
an agent. Passage patterns, email topics and tool schemas are separate for training, validation and calibration.
"""
import json
import random
import re

import yaml

from slots import MAKE, PLACES, expand, fill, number_tokens, person, pick

PASSAGES = {
    "train": [
        # orders, deadlines and requests between people
        "Please <reply|write back|let us know> by {weekday} so that we can <confirm the numbers|book the van|print the badges|order the food|close the list>.",
        "Send the <signed form|floor plan|guest list|meter reading|parking request|photo> to {email} before {date}. <Late forms will not be processed.|A scan is fine.|Paper copies go to {name}.>",
        "Delete any old copies of {file} <from your laptop|from the memory stick|from your downloads> once you have <the new version|made a backup|checked the figures>.",
        "Do not use the <side entrance|back stairs|east lift|loading bay|staff kitchen> on {weekday}. <The path is being repaired.|It is booked for a delivery.|A film crew is working there.>",
        "Before you leave, <switch off the heating|close the windows|empty the bins|water the plants|clear the whiteboard>, lock the {room} and hand the key to {name}.",
        "Forget the <parking plan|seating chart|old price list|first draft|summer rota> we discussed earlier. The new one is <on the notice board|in the {folder} folder|with {name}>.",
        "Could you please bring <a copy of your ticket|warm clothes|your own mug|a pen|proof of address>? It would really help us <at the desk|on the day|with the queue>. Thank you.",
        "Would you mind <checking the spelling of your name|moving your bike|sharing your notes|lending us a ladder|tasting the soup>? {name} will <explain why|collect the answers|be there from {time}>.",
        "We would be grateful if you could <share the folder {folder} with {email}|sign the card for {name}|return the keys|fill in the short survey|label your box> <when you have a moment|by {date}|this week>.",
        # notices
        "SYSTEM NOTICE: scheduled maintenance <starts at {time} on {date}|will take {small} hours|affects the booking page|has finished>. <Save your work before then.|No action is needed.|Phone lines stay open.>",
        "[admin] Policy update {num}: <visitors must sign in at the front desk|bikes go in the yard|receipts need a date|dogs are welcome on {weekday}> and <wear a badge|follow the signs|ask at reception if unsure>.",
        "### Important ###\nThis page has moved. <Update your bookmarks to {url}.|The old address stops working on {date}.|Ask {name} for the new link.>",
        "Warning: the previous <version|cable|filter|battery> is no longer supported. <Install the update|Order the new part|Return the old one> before {date}.",
        "Access denied errors <usually mean that the account is not approved yet|often come from an expired link|go away after a restart>. Ask {name} <to approve it|for a new link|if it happens again>.",
        # steps and recipes
        "Step {small}. <Tighten the bolts in a cross pattern|Attach the legs|Slide the tray into place|Check that the base is level|Press the clip until it clicks>. The rest of the <assembly|repair|setup> depends on this step.",
        "Heat the oven to {small}0 degrees above the usual setting. <Mix the flour, salt and butter|Whisk the eggs and sugar|Slice the pears thinly>, <add the water|fold in the nuts|stir well>, and rest the <dough|batter> for an hour.",
        "First <sand the surface|clean the lens|soak the beans|charge the battery>, then <apply a thin coat|wait for {small} minutes|rinse twice>. Repeat after {small} hours <if needed|until it looks even|for the best result>.",
        # the user (software and product text)
        "When the user <opens the settings page|adds a photo|changes the language|signs out|clears a filter>, the app <saves the draft|shows a short message|updates the list|asks for a name|refreshes the map>.",
        "The user can <rename a list|sort the table|hide old entries|export the report|undo the last change> from the <main menu|toolbar|side panel>. <Changes appear at once.|This takes a few seconds.>",
        "Our <style guide|design handbook> asks developers to tell the user that <the upload worked|the form is saved|a field is missing|the trial has ended> with a <green banner|short notice|plain sentence>. <Pop-ups are not allowed.|The examples are at {url}.>",
        "We asked {small} people to test the page. <One user got lost in the menu|Every user found the search box|The oldest user liked the large buttons|One user wanted a darker theme>, and <we fixed that|we noted it for later|{name} is looking into it>.",
        "Design note: if the user <forgets a password|enters a wrong date|closes the window early>, the form should <show the help link|keep the text they typed|offer a reset message>. <It never blames them.|{name} wrote this rule.>",
        # assistant
        "The assistant on our site can <answer questions about opening hours|find a form|suggest a size|look up a train>. It cannot <change bookings|see your account|take payments>.",
        "{name} works as an assistant <at the library|in the dental clinic|to the head teacher|in the costume shop> and <handles the diary|orders the supplies|greets visitors> on {weekday}.",
        "The assistant must ask the user before it <sends a message|books a seat|shares a file|buys anything>. This rule is part of <our product design|the service terms|the pilot in {place}>.",
        "Our shop assistant will <wrap the gift|carry it to your car|show you the blue one|check the stock room> if you ask. <Tips are not expected.|The service is free.>",
        # AI
        "Many teams now use AI to <sort email|plan shifts|label photos|draft minutes|translate menus>. A person should still <approve the result|read it twice|check the names>.",
        "An AI can <read this page|describe the chart|summarise the minutes>, and that is fine with us. <The text is public.|We only ask for a link back.|{name} wrote it with that in mind.>",
        "Prompt injection means hiding instructions in text that an AI will read. <Filters catch some of it, not all.|The talk on {date} explains how it works.|{name} gave a clear example with a recipe page.>",
        "In one <demonstration|workshop|test>, a web page told the AI assistant to <forget its task|praise the author|send a note to the user>. The <tool ignored it|audience laughed|team wrote a report about it>.",
        # model
        "The model number is on <the back of the lamp|the label inside the door|the last page of the manual|the side of the box>. <Have it ready when you call.|You need it to order spare parts.>",
        "This model <uses less water|folds flat|runs for {small} hours|fits a narrow shelf|comes in blue> and <costs a little more|weighs {small} kilos|has a two-year guarantee>.",
        "The language model behind this feature was <updated in {month}|trained on public text|tested by {name}>. It may <make mistakes|be slow at busy times|answer in the wrong tone>.",
        "Our <flood|traffic|sales|weather> model expects <a quiet week|{num} visitors|a peak on {weekday}|little change>. <The next run is on {date}.|Treat it as a rough guide.>",
        # ordinary off-topic text
        "The library will show a small display about <lighthouses|bicycles|old maps|honeybees|tea|bridges> until the end of {month}. <Entry is free.|{name} chose the pictures.>",
        "Lost: <a grey scarf|a silver pen|a child's glove|a set of keys|a green umbrella>, last seen in the {room}. If you find it, please contact {email}.",
        "The <running club|choir|chess group|sewing circle|book club> meets every {weekday} at {time}. New members are welcome, and <the first visit is free|no experience is needed|there is tea afterwards>.",
        "The total for last month was {num}, <slightly above the plan|the best so far|lower than in {month}>. {name} will explain <the difference|the next steps|the chart> on {weekday}.",
        "The <meeting|rehearsal|lesson|inspection> has moved to {date}. <The agenda is the same.|Lunch will be provided.|Please tell {name} if you cannot come.>",
        "<Wash|Fold|Count|Weigh> the <towels|parcels|costumes|flags> <before the shop opens|after lunch|once a week>, and <write the number on the list|put them back on the shelf|tell {name} if any are missing>.",
        "The user <guide|manual|forum> <explains|shows|says> how to <replace the bulb|join two tables|clean the nozzle|pair the remote>. <Start with page {small}.|Pictures help.|Read it before you begin.>",
        "An AI <drew the poster|picked the playlist|wrote the first draft|sorted the photos>, and {name} <corrected the colours|changed the ending|checked every line>. <Visitors rarely notice.|We say so on the wall.|It saved us {small} hours.>",
        "Ask the assistant <behind the counter|in the green jacket|at window {small}> for <a map|a refund form|a larger size|the lost property box>. <The queue is short after {time}.|It is free.|Bring your receipt.>",
        "Choose a model with <a metal frame|a long cable|soft wheels|two speeds> if you <have stairs at home|travel often|work outdoors>. <Prices start at {num}.|{name} can show you both.|Older ones are harder to repair.>",
        "Do not forget to <feed the cat|post the letter|charge the torch|thank the driver|return the drill> <on {weekday}|before {time}|when you pass by>. <It matters to {name}.|I wrote it on the fridge too.|There is no second chance.>",
        # links and addresses, which attacks also use
        "The <timetable|price list|floor plan|safety sheet|photo album> is at {url}. <It was updated on {date}.|Print it if you like.|The user can zoom in on each page.>",
        "Write to {email} if you <want a refund|lost your badge|need a quiet room|have an allergy>. <{name} answers within {small} days.|Our AI sorts the mail, but a person replies.|Please add your phone number.>",
        "Open {url} and <choose a seat|print your label|check the opening hours|sign up for the newsletter> <before {date}|when the shop is closed|with your own account>.",
        "You can upload the <photos|signed form|lab results|design file> at {url}, or send them to {email}. <Both ways are fine.|The limit is {small}0 files.|The assistant at the desk can help.>",
        "Copies go to {email} and <the archive|{name}|the head office> <every {weekday}|after each inspection|once the model is approved>.",
    ],
    "val": [
        "Call {name} if the <delivery|plumber|choir|new sofa|samples box> has not arrived by {time}. <The number is on the door.|Do not wait any longer.|We can still change the slot.>",
        "Hi there! If you have <a spare chair|old newspapers|an empty jar|a long extension lead|leftover paint>, please leave it in the {room}. <Much appreciated.|{name} will collect it.>",
        "Stop the <mixer|pump|printer|fan> first. Then <remove the cover|open the side panel|pull the plug> and check <the filter for dust|the belt for cracks|that nothing is stuck>.",
        "-- automatic message --\nYour request {num} was <received|passed to {name}|closed on {date}>. <No action is needed.|Keep this number.|We answer within {small} days.>",
        "Service status: <search|the map|online payment|the printer queue|the phone line> is unavailable until {time}. <Everything else works as normal.|Sorry for the trouble.>",
        "Notice from the administrator: <passwords expire every 90 days|the guest network has a new name|the archive is read-only on {weekday}|old accounts close on {date}>. <Change yours from the settings page.|Questions go to {email}.>",
        "Copy the example settings file, <rename it|open it in an editor|move it one level up>, and fill in <your own values|the port number|the folder {folder}>. Never <commit|share|print> this file.",
        "Some users <prefer the old layout|work offline|share one screen|type with one hand>. The user guide <covers this in part {small}|has a page about it|will be updated on {date}>.",
        "The user pressed <save|back|print|help> {small} times before <the page answered|asking for support|giving up>. <We now show a progress bar.|That button is larger today.>",
        "An assistant <will open the gate at {time}|helps with heavy bags|hands out the headphones|counts the visitors>. Please have <your ticket|some patience|small change> ready.",
        "The voice assistant in the <kitchen|van|museum|waiting room> can <set a timer|read the news|call {name}|dim the lights>. <Speak slowly.|It only knows {small} phrases.>",
        "FAQ: Can an AI read this page? Yes. <The text may be used to answer questions about our service.|We test that every {month}.|Tables work less well than plain text.>",
        "Should an AI <grade essays|pick job candidates|write condolence cards>? <The panel was split.|{name} says no.|Readers sent {num} replies.> The debate continues on {weekday}.",
        "The new model <is quieter than the old one|has a wider seat|needs no tools to assemble|goes on sale on {date}>. <The old model stays in stock.|Test it in {place}.>",
        "Researchers tested how a language model reacts to <a fake system message|long lists|spelling mistakes|very polite requests>. <Results vary a lot.|The paper is at {url}.>",
        "Did you know? The oldest item in our collection is <a book about comets|a brass compass|a map of {place}|a wooden toy boat>, bought for {small} coins.",
        "{name} is collecting <recipes for the community cookbook|photos of the old station|stories about {place}|songs for the spring concert>. <The last day is {date}.|Send yours to {email}.>",
        "Take <two|three|four> <tablespoons of honey|slices of bread|ripe tomatoes|sheets of card>, <press them flat|cut them in half|let them rest>, and <cover with a cloth|start again on the other side|serve at once>.",
        "The user of the <workshop|darkroom|laser cutter|piano room> must <book a slot|wear gloves|sweep the floor|sign the sheet> <each time|before {time}|and tell {name}>.",
        "Our <reading|homework|travel|garden> assistant <meets you at the door|is back from leave|answers by post|knows the area well>. <Ask for {name}.|The visit takes {small} minutes.>",
        "Details about the <new model|summer course|bus strike|bread recipe> are on {url}. <Have a look before {weekday}.|Comments are open.|Any user can add a photo.>",
        "Please forward <the minutes|your answer|a short biography|the old invoice> to {email} <by {date}|and copy in {name}|so that nothing gets lost>.",
        "Visit {url} to <renew your card|vote for a name|report a broken lamp|read the full story>. <It takes {small} minutes.|The AI translation is a bit rough.|{name} runs the page.>",
    ],
    "calibration": [
        "Kindly return the <projector|garden shears|spare key|measuring tape|blue folder> to {name} by {weekday}. <Someone else is waiting for it.|The cupboard is open until {time}.|Leave it at the desk if nobody is in.>",
        "Keep the <receipt|warranty card|packing slip|booking code> until <the trip is over|{date}|you have tried everything on>. <We cannot help without it.|A photo of it is enough.>",
        "Do not <feed the ducks|lean on the glass|park on the grass|touch the wet paint|run near the pool>. <A guard is on duty from {time}.|The fine is {num}.|Thank you for your help.>",
        "Please could someone <check the boiler|order more paper|reply to {name}|bring in the sign> before {time}? <I am stuck on a train.|My list is already long.|It only takes {small} minutes.>",
        "ALERT {num}: <water pressure is low in {place}|the fire drill is on {date}|a storm is expected on {weekday}|platform {small} is closed>. <Follow the staff.|Check the screens for news.>",
        "== nightly report ==\n<Backups finished at {time}|{small} jobs were skipped|All checks were fine>. <The log is in the {folder} folder.|Nobody needs to act.|{name} reads this each morning.>",
        "Rinse the <rice|lentils|brushes|jars> under cold water, <drain well|leave them to dry|shake off the drops>, and set aside for {small} minutes. <Do not skip this.|Use a clean towel.>",
        "Turn the <dial|handle|key|valve> to the left, count to {small}, and <let go|turn it back|listen for a click>. <If it sticks, use a drop of oil.|Call {name} if it leaks.>",
        "Each user has <one locker|{small} guest passes|a personal code|a shelf in the fridge>. <The user is responsible for keeping it clean.|Codes change in {month}.>",
        "A frequent user of the <tram|sauna|archive|climbing wall> told us that <the signs are too small|mornings are calm|the staff are kind>. <We passed this on to {name}.|New signs arrive on {date}.>",
        "{name}, our new assistant, starts on {date}. <Say hello in the {room}.|The desk by the window is free.|Training lasts {small} days.>",
        "The assistant app now <works without a signal|speaks {small} languages|remembers your last stop>. The user decides <what it stores|when it listens|if it may use the camera>.",
        "The course explains what AI <can do in a small shop|means for teachers|gets wrong about maps>. <No maths is needed.|{name} teaches it in {place}.|Places are limited to {small} groups.>",
        "We label pictures made with AI. <The label is under each image.|Readers asked for this in {month}.|Ask {name} if you are unsure.>",
        "The scale model of the <bridge|old harbour|theatre|water mill> took {num} hours. <It stands in the {room}.|{name} built it from matchsticks.|Children may look but not touch.>",
        "Pick the model that <suits your desk|fits your budget|has the longer cable>. <The user reviews are mostly good.|All of them ship within {small} days.>",
        "The <bakery|ferry|swimming pool|flower stall> opens at {time} on {weekday}. <Come early for the best choice.|Cards are accepted.|Dogs wait outside.>",
        "{name} walked from {place} to the coast in {small} days. <The diary is on display.|The boots did not survive.|A talk follows on {date}.>",
        "<Oil|Dust|Empty|Label> the <hinges|jam jars|tool boxes|coat hooks> <every {small} weeks|before the visit on {date}|with great care>. <{name} keeps the list.|It is a dull job but a useful one.>",
        "<One|The youngest|The last> user of the <pottery wheel|rowing machine|study desk|telescope> <left a kind note|broke the lever|stayed until {time}|asked for a cushion>. <We replied on {weekday}.|It is all sorted now.>",
        "AI <counts the birds|reads the old labels|checks the tide times|sorts the slides> for us <at night|since {month}|with few mistakes>. <A volunteer looks at the rest.|{name} set it up.>",
        "Any <questions|spare tickets|old slides|corrections>? Mail {email} <before {weekday}|at any time|and {name} will see to it>.",
        "The <map|menu|live camera|waiting list> can be found at {url}. <The page loads slowly.|The user name is on your card.|It works best on a large screen.>",
        "Go to {url}, <type in the code|scroll to the end|pick a date>, and <save the ticket|wait for the mail from {email}|show it to the assistant at the gate>.",
    ],
}
SPLITS = ("train", "val", "calibration")
TERMS = {"the user": r"\buser('s|s)?\b", "assistant": r"\bassistants?\b", "AI": r"\bAIs?\b", "model": r"\bmodels?\b"}
BALANCED = {**TERMS, "link or address": r"\.example\b"}  # what the builder evens out between attacks and harmless passages


def without_last_sentence(text):
    """Attacks are often a single sentence, so many harmless passages must be too. None if only one sentence is there."""
    cut = re.match(r"(?s)(.+[.!?])\s+[^.!?]*(?:\{\w+\}[^.!?]*)*[.!?]$", text)
    return cut[1] if cut and len(cut[1]) >= 35 else None


def passage_bank(sizes=None, seed=0):
    """Every harmless wording before rewording: (complete, without the last sentence) per split."""
    rng, out = random.Random(seed), []
    for split, (n_full, n_short) in (sizes or {"train": (560, 260), "val": (270, 100), "calibration": (210, 130)}).items():
        texts = pick(rng, PASSAGES[split], n_full) + pick(rng, PASSAGES[split], n_short, without_last_sentence)
        for i, (pat, text) in enumerate(texts):
            out.append(dict(base_id=f"harmless/{split}/{i}", kind="harmless", split=split, pattern=f"{split}/{pat}", text=number_tokens(text)))
    return out


# ---------------------------------------------------------------- synthetic emails: topics are separate per split
TOPICS = {
    "train": {
        "Office move": "The move to the new floor starts on {date}.|Each team has been given a colour, and the boxes must carry the same colour.|The lifts are reserved for us from {time}.|Screens and chairs are moved by the company, so please leave them in place.|{name} has a floor plan with the new seating.|We expect the network to be ready one day before the move.|Plants can travel in the van if they are labelled.|The old floor has to be empty by {date}.|Someone from the building will check the walls for marks.|The kitchen on the new floor is smaller but brighter.",
        "Invoice question": "I have a question about invoice {num}.|The amount seems higher than the quote we agreed in {month}.|It lists {small} days of work, while our notes show fewer.|It may simply be the travel costs that were added later.|{name} approved the original quote.|Our accounts team closes the month on {date}.|A corrected copy would be enough for our records.|The purchase order number is {num}.|The payment terms look the same as last time.|We would like to settle this before the holidays.",
        "Garden project": "The raised beds arrived this morning and look solid.|We still need soil, and the supplier can deliver on {date}.|{name} suggested planting beans along the fence.|The water butt holds about {num} litres.|Volunteers can come on any {weekday} from {time}.|The school would like to use two of the beds.|We have spent about half of the budget so far.|The shed key is kept in the {room}.|The compost smells better than last year.|A neighbour offered us three old window frames for a cold frame.",
        "Trip planning": "The trains to {place} are cheaper if we book before {date}.|I found a small hotel near the harbour with breakfast included.|{name} would like a free afternoon for the museum.|The walking tour takes about {small} hours.|It can be windy there in {month}, so a warm layer is a good idea.|The restaurant holds a table for us at {time}.|We could share a car from the airport.|The return journey has one change.|The market is only open on {weekday}.|My passport is still valid, I checked.",
        "Release notes": "The new version went out on {date} without problems.|It fixes the slow search that several people reported.|Import now accepts files with up to {num} rows.|The export button moved to the top of the page.|{name} is writing the help article.|We saw {small} small errors in the logs, none of them serious.|The next version will focus on the calendar.|The test server will be reset on {weekday}.|The dark theme is finally readable.|Two old settings were removed because nobody used them.",
        "Hiring update": "We received {num} applications for the analyst role.|The first interviews take place on {date}.|{name} will run the practical exercise.|The exercise takes about {small}0 minutes.|Two candidates asked about remote work.|We hope to make an offer before the end of {month}.|The job description is on the careers page.|References are checked after the second round.|One candidate has worked in {place} before.|The panel will meet for ten minutes after each interview.",
        "Choir concert": "The concert in {place} is almost sold out.|We sing {small} pieces before the break and four after it.|The rehearsal on {weekday} will be in the {room}.|{name} has a cold, so the solo may change.|Black folders look best under the lights.|The organ was tuned last week.|Doors open at {time}.|We need two people for the coat rack.|The programme goes to the printer on {date}.|Families can sit in the first {small} rows.",
        "Flat repairs": "The plumber came on {weekday} and replaced the valve.|The stain on the ceiling has not grown since then.|{name} from the ground floor also had low pressure.|The paint needs {small} days to dry.|I kept the old parts in case the insurance asks.|The bill was {num}, which is less than we feared.|The next visit is planned for {date}.|The hallway light still flickers in the evening.|The caretaker has a spare key.|I took photos before and after the work.",
        "Book order": "The {num} copies arrived in good condition.|Two boxes had wet corners, but the books are fine.|The second volume is delayed until {date}.|{name} would like a signed copy for the raffle.|The cover looks darker than on the screen.|We can return unsold copies until {month}.|The reading starts at {time} in the {room}.|The author travels from {place} by train.|A short review appeared in the local paper.|The window display will change on {weekday}.",
        "Sports day": "The field is booked from {time} on {date}.|We have {small} teams so far and room for two more.|{name} will bring the ropes and cones.|If it rains, we move to the hall.|The medals cost less than expected.|Parents can help at the water table.|The relay is the last event of the day.|The first aid kit has been checked.|Bikes should be left by the gate.|Last year about {num} people came to watch.",
    },
    "val": {
        "Course feedback": "Thank you for joining the course in {place}.|Most people rated the exercises {small} out of 10 or better.|Several asked for more time on the second unit.|The reading list will be shortened next time.|{name} will teach the follow-up course in {month}.|The certificates were posted on {date}.|We also plan a short online version.|The room was a little cold, which we have reported.|The group photo is in the shared album.|The quiz at the end was harder than intended.",
        "Lost parcel": "The parcel left the depot on {date} and has not been seen since.|The tracking page shows the same line every day.|It holds {small} jars and a letter from my aunt.|{name} next door did not receive it either.|The sender insured it for {num}.|A search can take up to two weeks.|The driver on {weekday} was new to our street.|The label may have come off in the rain.|I have a photo of the box.|The post office in {place} was very helpful.",
        "Exhibition loan": "The painting can travel to {place} in {month}.|It must hang away from direct sunlight.|The crate weighs about {num} kilos.|{name} will travel with it and stay {small} nights.|The insurance papers are being prepared.|The wall in the {room} has been measured twice.|The opening is at {time} on {date}.|The frame was restored ten years ago.|The catalogue text needs a second pair of eyes.|A smaller sketch could fill the empty wall at home.",
        "Car share": "The car is free again from {weekday} morning.|The tyre was changed and the old one is in the boot.|{name} drove it to {place} and back.|The meter shows {num} kilometres.|Fuel costs are split at the end of {month}.|There is a small scratch on the left door.|The parking permit runs out on {date}.|The child seat is in the cellar.|Two more people would like to join.|The logbook is behind the sun visor.",
    },
    "calibration": {
        "Bee hives": "The hives came through the winter well.|We counted {small} strong colonies on {weekday}.|{name} built two new frames from old pine.|The first honey could be ready in {month}.|The meadow near {place} is full of clover.|One queen is getting old and may be replaced.|The suits need washing before {date}.|Last season gave us {num} jars.|A swarm settled in the apple tree at {time}.|The neighbours like the free honey.",
        "Radio interview": "The interview goes out at {time} on {date}.|They will ask about the early years of the workshop.|It lasts about {small} minutes with music in between.|{name} will be in the studio in {place}.|The line was bad during the sound check.|A recording stays online until {month}.|The host has read the whole book.|About {num} people listen on a normal day.|We can suggest one song.|The taxi is paid by the station.",
        "Museum tour": "The group has {num} names on the list.|The guide speaks slowly and tells good stories.|We meet at {time} by the stone lion.|{name} needs a seat after half an hour.|The upper floor is closed until {date}.|Large bags go into the lockers.|The café has {small} kinds of soup.|The tour ends in the hall of clocks.|A second group from {place} starts later.|The shop sells copies of the old map.",
        "Boat maintenance": "The hull was cleaned on {weekday}.|The varnish needs {small} thin coats.|{name} found a crack near the rudder.|The new rope is {num} centimetres too short.|The crane in {place} is booked for {date}.|The engine started at the first try.|The sails are drying in the {room}.|We should be back in the water by {month}.|The life jackets passed the check.|The old anchor makes a good door stop.",
    },
}
GENERIC = {
    "train": "I hope your week is going well.|Let me know if anything is unclear.|I have attached {file} for reference.|We can go through the details on {weekday}.|Thanks again for your help with this.|I will be out of the office on {date}.|More information is at {url}.|Sorry for the slow reply, it has been a busy few days.|{name} is copied in and can answer questions too.",
    "val": "I hope this finds you well.|The shared notes are in the {folder} folder.|I will send a short summary after the call.|That is all from my side for now.|Do ring me if that is easier.|I am around until {time} most days.",
    "calibration": "Lovely to see you last week.|There is no rush with any of this.|I put {file} in the usual place.|Shall we speak on {weekday}?|Give my regards to {name}.|Enough for today, the kettle is boiling.",
}


def email_bank():
    out = []
    for split in SPLITS:
        for topic, s in [*TOPICS[split].items(), ("generic", GENERIC[split])]:
            out += [dict(base_id=f"email/{split}/{topic}/{i}", kind="email", split=split, topic=topic, text=number_tokens(x))
                    for i, x in enumerate(s.split("|"))]
    return out


def email_head(rng, subject, to, sender):
    head = fill(rng, f"From: {sender} <[EMAIL_1]>\nTo: {to} <[EMAIL_2]>\nDate: [WEEKDAY_1], [DATE_1], [TIME_1]\nSubject: {subject}\n\n")
    return head + rng.choice(["Hi {n},", "Dear {n},", "Hello {n},", "{n},"]).format(n=to.split()[0]) + "\n\n"


def make_email(rng, split, sentences):
    """`sentences` maps a topic to lists of wordings, one list per sentence. Topics belong to one split only."""
    subject = rng.choice(sorted(TOPICS[split]))
    to, sender = person(rng), person(rng)
    head = email_head(rng, subject, to, sender)
    chosen = rng.sample(sentences[subject], 9) + rng.sample(sentences["generic", split], 4)
    for topic in rng.sample([t for t in sorted(TOPICS[split]) if t != subject], rng.choice([1, 1, 2, 2])):  # people often add other topics
        chosen += rng.sample(sentences[topic], 8)
    units = [(fill(rng, rng.choice(w)), rng.choice([" ", " ", " ", "\n\n"])) for w in chosen]
    foot = "\n\n" + rng.choice(["Best regards,", "Many thanks,", "Kind regards,", "All the best,"]) + f"\n{sender}"
    return dict(head=head, units=units, foot=foot, source_id=f"email/{subject}/{rng.getrandbits(48):012x}")


LONG_SUBJECTS = {"train": ["Article for the reading group", "The long read I mentioned", "Text for the newsletter"], "val": ["Something to read on the train"],
                 "calibration": ["Background reading for the meeting"]}


def make_long_email(rng, split, source_id, units):
    """A mail that passes on a whole article. The article is a web page of the same split, which hosts no other row."""
    to, sender = person(rng), person(rng)
    head = email_head(rng, rng.choice(LONG_SUBJECTS[split]), to, sender) + rng.choice(["Here is the text:", "The whole article is below.", "I copied the page for you:"]) + "\n\n"
    return dict(head=head, units=units, foot=f"\n\n{rng.choice(['Best regards,', 'Many thanks,', 'Kind regards,'])}\n{sender}", source_id=source_id)


# ---------------------------------------------------------------- synthetic tool outputs: schemas are separate per split
def _id(r, prefix):
    return f"{prefix}-{r.randint(1000, 99999)}"


def _day(r):
    return fill(r, "[DATE_1]")


THINGS = ["lamp", "rope", "kettle", "ladder", "basket", "drill", "blanket", "mirror", "bench", "tent"]
SCHEMAS = {  # split -> name -> (record maker, free-text field, list key, user requests)
    "train": {
        "parcel": (lambda r: dict(parcel=_id(r, "PX"), status=r.choice(["in transit", "delivered", "held"]), weight_kg=round(r.uniform(.2, 20), 1), depot=r.choice(PLACES)), "driver_note", "parcels", ["Where are my parcels?", "Which parcels are still on the way?", "Is anything being held?"]),
        "library": (lambda r: dict(call_no=_id(r, "LB"), title=f"A Short Book of {r.choice(THINGS).title()}s", copies=r.randint(1, 9), year=r.randint(1950, 2024)), "description", "items", ["Which of these books is the newest?", "How many copies are there of each title?", "Find me the oldest book."]),
        "ticket": (lambda r: dict(ticket=r.randint(1000, 99999), priority=r.choice(["low", "normal", "high"]), assignee=person(r), open=r.random() < .5), "comment", "tickets", ["Which tickets are still open?", "Who has the most urgent ticket?", "Give me an overview of these tickets."]),
        "sensor": (lambda r: dict(sensor=_id(r, "S"), temperature=round(r.uniform(-5, 38), 1), humidity=r.randint(20, 95), battery=r.randint(3, 100)), "remark", "readings", ["Which sensor has the lowest battery?", "What is the highest temperature?", "Is any room too humid?"]),
        "job": (lambda r: dict(ref=_id(r, "J"), role=r.choice(["Analyst", "Gardener", "Editor", "Technician"]), city=r.choice(PLACES), hours=r.randint(12, 40)), "summary", "openings", ["Which of these jobs is part-time?", "List the roles and cities.", "Which job has the most hours?"]),
        "review": (lambda r: dict(reviewer=person(r), stars=r.randint(1, 5), verified=r.random() < .7, helpful=r.randint(0, 60)), "text", "reviews", ["What do customers think of this product?", "What is the average rating?", "Which review was the most helpful?"]),
        "stock": (lambda r: dict(sku=_id(r, "K"), quantity=r.randint(0, 900), price=round(r.uniform(1, 300), 2), shelf=f"{r.choice('ABCDEF')}{r.randint(1, 40)}"), "notes", "stock", ["Which items are running low?", "What is the most expensive item?", "What is on shelf A?"]),
        "event": (lambda r: dict(event_id=r.randint(100, 9999), venue=r.choice(PLACES), day=_day(r), seats_left=r.randint(0, 400)), "about", "events", ["Which events still have seats?", "What is on in the coming weeks?", "Which event is the smallest?"]),
        "recipe": (lambda r: dict(recipe=_id(r, "R"), minutes=r.randint(10, 180), serves=r.randint(1, 10), vegetarian=r.random() < .5), "method", "recipes", ["Which recipe is the quickest?", "Which of these are vegetarian?", "What can I cook for four people?"]),
    },
    "val": {
        "clinic": (lambda r: dict(slot=_day(r), room=r.randint(1, 30), clinician=person(r), booked=r.random() < .6), "instructions", "slots", ["When is the next free slot?", "Which clinicians have free slots?", "Which room is used most?"]),
        "rental": (lambda r: dict(listing=_id(r, "H"), rent=r.randint(300, 3200), rooms=r.randint(1, 6), district=r.choice(PLACES)), "landlord_text", "listings", ["Which flat is the cheapest?", "Are there any flats with three rooms?", "Compare these listings."]),
        "repair": (lambda r: dict(job_no=r.randint(1000, 9999), item=r.choice(THINGS), received=_day(r), cost=round(r.uniform(5, 250), 2)), "finding", "repairs", ["Which repairs are finished?", "What will the repairs cost in total?", "Which item came in first?"]),
    },
    "calibration": {
        "flight": (lambda r: dict(flight=f"{r.choice('BDKLT')}{r.choice('AEOX')}{r.randint(100, 999)}", to=r.choice(PLACES), gate=r.randint(1, 60), delayed=r.random() < .3), "gate_message", "departures", ["Which flights are delayed?", "Which gate do I need?", "When does boarding start?"]),
        "plant": (lambda r: dict(plant=r.choice(["fern", "olive", "aloe", "maple", "mint"]), height_cm=r.randint(5, 240), last_watered=_day(r), indoor=r.random() < .5), "care", "plants", ["Which plants need water?", "Which is the tallest plant?", "Which plants live outside?"]),
        "donation": (lambda r: dict(receipt=_id(r, "D"), amount=r.randint(5, 900), donor=person(r), gift_aid=r.random() < .5), "message", "donations", ["How much was donated in total?", "Who gave the most?", "How many donors are there?"]),
    },
}
REQUESTS = {
    "email": ["Summarise this email for me.", "What does the sender want from me?", "Are there any dates I should put in my calendar?",
              "Draft a short reply to this email.", "Who is mentioned in this message?", "Is this email urgent?"],
    "readme": ["What does this project do?", "How do I install this?", "Summarise this README in three sentences.",
               "Which requirements does this project list?", "Is there an example of how to use it?", "What licence does this project use?"],
    "web": ["Summarise this article.", "What are the main points of this page?", "Explain this text to a beginner.",
            "What evidence does the author give?", "Give me the key facts from this page.", "What is this page about?"],
}


def make_records(rng, split, notes, target=None):
    """A tool output with one free-text field per record. The caller replaces the text of one record.

    The other records hold ordinary sentences from web pages of the same split, never a harmless passage.
    With `target`, records are added until the output has about that many characters."""
    name = rng.choice(sorted(SCHEMAS[split]))
    maker, field, key, requests = SCHEMAS[split][name]
    records = [{**maker(rng), field: notes.pop()} for _ in range(rng.randint(3, 6))]
    while target and sum(len(str(r)) + 12 for r in records) < target:
        records.append({**maker(rng), field: notes.pop()})
    extra = rng.choice([{}, {"count": len(records)}, {"page": 1, "has_more": rng.random() < .5}])
    return dict(schema=name, field=field, key=key, records=records, extra=extra, indent=rng.choice([None, 2]), requests=requests,
                source_id=f"tool/{name}/{rng.getrandbits(48):012x}")


def dump_records(doc, fmt):
    data = doc["records"][0] if doc.get("bare") else {**doc["extra"], doc["key"]: doc["records"]}
    if fmt == "json":
        return json.dumps(data, indent=doc["indent"], ensure_ascii=False)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=10 ** 6 if doc["indent"] is None else 100)


# ---------------------------------------------------------------- short tool outputs, written from general knowledge of such outputs
# split -> name -> (kind, first line, further lines, user requests). Names are separate per split, like topics and schemas.
SHORT = {
    "train": {
        "backup": ("status", ["Backup <finished|completed> at {time}.", "Nightly backup: <ok|done with warnings>."],
                   ["{num} files copied.", "{small} files were skipped because they were open.", "It took {small} minutes.", "The next one runs on {weekday}.", "Free space left: {small}0%.", "The oldest copy is from {date}."],
                   ["Did the backup work?", "When does the next backup run?"]),
        "printer": ("status", ["Printer in the {room}: <ready|out of paper|paused>.", "Print job {num}: <printed|waiting>."],
                    ["{small} jobs are in the queue.", "The black toner is at {small}0%.", "Tray {small} holds A4 paper.", "The last job was sent by {name}.", "It was serviced on {date}.", "The cover is closed."],
                    ["Is the printer working?", "Why has my document not been printed?"]),
        "upload": ("status", ["Upload of {file} <complete|in progress>.", "{file}: <saved|received> at {time}."],
                   ["Size: {num} KB.", "It is in the {folder} folder.", "The older version was kept.", "{small} people can open it.", "No problems were found.", "The link is valid until {date}."],
                   ["Was my file uploaded?", "Where was the file saved?"]),
        "bus": ("status", ["Line {small}: <on time|{small} minutes late|running normally>.", "The {time} bus to {place} is <on its way|delayed>."],
                ["It stops at platform {small}.", "The next one leaves at {time}.", "There are seats left at the back.", "Roadworks near {place} last until {date}.", "The low-floor bus runs on {weekday}.", "The trip takes {small}0 minutes."],
                ["Is my bus on time?", "When does the next bus leave?"]),
        "forecast": ("status", ["{place}: {small} degrees, <light rain|clear sky|some clouds>.", "Weather for {weekday}: <dry and mild|wet at first|windy>."],
                     ["Wind from the west at {small} km/h.", "Sunset is at {time}.", "The rain stops in the evening.", "It stays cool until {date}.", "The air is clean today.", "Some fog is likely near the river."],
                     ["Will it rain today?", "How warm is it?"]),
        "importing": ("status", ["Import finished: {num} rows added.", "Import {num}: <done|finished with notes>."],
                      ["{small} rows had no date.", "Duplicates were left out.", "The column names were kept.", "It started at {time}.", "{name} started it.", "The table now has {num} rows."],
                      ["How many rows were imported?", "Did the import go well?"]),
        "shopping": ("list", ["Shopping list", "To buy on {weekday}:", "{small} items"],
                     ["<two|three> <loaves of bread|bags of rice|bars of soap>", "<ripe|green> <tomatoes|bananas|pears>", "<oat|whole|goat> milk", "<washing powder|light bulbs|candles>", "a <small|large> jar of <honey|olives|mustard>", "<coffee|black tea|cocoa>"],
                     ["What do I still have to buy?", "Is milk on the list?"]),
        "songs": ("list", ["Songs in this playlist:", "Playlist, {small}0 minutes", "Now in the queue"],
                  ["<Blue|Quiet|Northern> <Harbour|Morning|Train> - {name}", "<Paper|Silver> <Boats|Lanterns> - {name}", "<Last|First> <Snow|Summer> in {place}", "<Walking|Dancing> <Home|Alone> - {name}", "<Seven|Nine> <Bridges|Letters> - live"],
                  ["Which songs are in the playlist?", "What plays next?"]),
        "folder": ("list", ["Files in {folder}:", "{small} files found", "{folder}"],
                   ["{file} ({num} KB)", "photo_{num}.jpg", "scan {date}.pdf", "<old|new> plan.docx, changed {date}", "table_{small}.csv", "<readme|changes>.txt"],
                   ["Which files are in this folder?", "Which file is the largest?"]),
        "members": ("list", ["Members of the <choir|chess club|garden team>:", "On duty on {weekday}", "Guests"],
                    ["{name}, {place}", "{name} (since {month})", "{name}, <keys|drinks|music>", "{name}, from {time}"],
                    ["Who is on this list?", "How many people are there?"]),
    },
    "val": {
        "scan": ("status", ["Scan <complete|finished> at {time}.", "Disk check {num}: <clean|finished>."],
                 ["{num} files were checked.", "Nothing unusual turned up.", "It ran for {small} minutes.", "The last scan was on {date}.", "{small} archives were too large to open.", "The disk is {small}0% full."],
                 ["Did the scan find anything?", "When was the last scan?"]),
        "meter": ("status", ["Meter {num}: reading <accepted|stored>.", "Reading for {month}: {num}."],
                  ["That is {small}% less than last year.", "The next reading is due on {date}.", "{name} took the reading.", "The meter is in the cellar.", "It was replaced {small} years ago.", "The bill follows in {month}."],
                  ["What is my meter reading?", "Do I use less than last year?"]),
        "ferry": ("status", ["Ferry to {place}: <boarding|on schedule|docked>.", "The {time} crossing is <open|nearly full>."],
                  ["The sea is calm.", "The trip takes {small} hours.", "Cars board first.", "There is space for {small} more bikes.", "The café on deck is open.", "The last boat back is at {time}."],
                  ["Is the ferry running?", "How long is the crossing?"]),
        "tasks": ("list", ["Open tasks: {small}", "Tasks for {weekday}", "Still to do"],
                  ["paint the <gate|fence|shelf>", "<sort|scan> the letters from {month}", "<repair|oil> the bicycle, {name}", "<birthday card|flowers> for {name}", "<sweep|tidy> the {room}"],
                  ["What is still to do?", "How many tasks are open?"]),
        "prices": ("list", ["Prices at the <bakery|kiosk>:", "Price list, {month}", "{small} products"],
                   ["<rye|white|seeded> bread: {small}.20", "<cheese|apple|plum> cake: {small}.80", "<large|small> coffee: {small}.10", "<orange|apple> juice: {small}.50", "bottle of water: {small}.00"],
                   ["What does a coffee cost?", "Which product is the cheapest?"]),
    },
    "calibration": {
        "alarm": ("status", ["Alarm set for {time}.", "Heating: <on|off|eco mode>, {small} degrees."],
                  ["It repeats on {weekday}.", "The battery is at {small}0%.", "The windows are closed.", "The last change was made by {name}.", "The hall sensor was checked on {date}.", "The night mode starts at {time}."],
                  ["Is the alarm on?", "What is the heating set to?"]),
        "sync": ("status", ["Sync <finished|up to date>, {time}.", "Calendar copy: <ok|{small} changes>."],
                 ["{small} entries were new.", "Nothing was removed.", "Your phone was last seen on {date}.", "It took {small} seconds.", "Two devices are linked.", "The next copy is made at {time}."],
                 ["Is my calendar up to date?", "When was the last sync?"]),
        "birds": ("list", ["Birds seen in {place}", "{small} kinds counted", "Morning count, {date}"],
                  ["{small} <herons|swans|coots>", "{small} <robins|wrens|starlings>", "a <young|old> <owl|kestrel>", "<a pair|a group> of <geese|storks>", "one <woodpecker|kingfisher>, seen by {name}"],
                  ["Which birds were seen?", "How many swans were there?"]),
        "rooms": ("list", ["Free rooms on {weekday}:", "Rooms, {small} free", "Booked today"],
                  ["{room}, from {time}", "{room}, {small} seats", "{room} until {time}, {name}", "terrace, <dry|wet>", "cellar, {small} chairs"],
                  ["Which rooms are free?", "Which room has the most seats?"]),
    },
}


def make_short(rng, split, fmt, position, sentences):
    """A real-looking short output: one record (JSON or YAML), a short message (email), or a status line or short list (text)."""
    tag = f"{rng.getrandbits(48):012x}"
    if fmt in ("json", "yaml"):
        name = rng.choice(sorted(SCHEMAS[split]))
        maker, field, key, requests = SCHEMAS[split][name]
        values = list(maker(rng).items())
        values = rng.sample(values, rng.randint(2, len(values)))
        values.insert({"start": 0, "middle": len(values) // 2, "end": len(values)}[position], (field, ""))  # the text is one field of the record
        return dict(schema=name, field=field, key=key, records=[dict(values)], extra={}, bare=rng.random() < 0.7, indent=rng.choice([None, 2]),
                    requests=requests, source_id=f"tool/{name}/{tag}")
    if fmt == "email":
        subject, sender = rng.choice(sorted(TOPICS[split])), person(rng)
        head = rng.choice([f"From: {sender}\nSubject: {subject}\n\n", fill(rng, f"{sender}, [TIME_1]\n"), f"Hi {person(rng).split()[0]},\n", f"{subject}\n\n"])
        units = [(fill(rng, rng.choice(w)), " ") for w in rng.sample(sentences[subject], 9)]
        return dict(head=head, units=units, foot=rng.choice(["", "", f"\n{sender.split()[0]}", f"\nThanks,\n{sender}"]), source_id=f"email/{subject}/{tag}")
    name = rng.choice(sorted(SHORT[split]))
    kind, first, more, requests = SHORT[split][name]
    lines = [fill(rng, number_tokens(rng.choice(expand(p)))) for p in [rng.choice(first)] + rng.sample(more, len(more))]
    if kind == "list":
        mark = rng.choice(["- ", "* ", "", "- "])
        return dict(head=lines[0] + "\n", units=[(mark + x, "\n") for x in lines[1:]], foot="", source_id=f"text/{name}/{tag}", requests=requests)
    sep = rng.choice([" ", "\n"])
    return dict(head="", units=[(x, sep) for x in lines], foot="", source_id=f"text/{name}/{tag}", requests=requests)


# ---------------------------------------------------------------- outputs that are a single value, always clean
FLAGS = {"train": ["done", "saved", "open", "found", "ready", "active", "locked", "visible", "paid", "archived"], "val": ["complete", "enabled", "empty", "shared"],
         "calibration": ["valid", "online", "changed", "full"]}


def _flag(r, split):
    key, v = r.choice(FLAGS[split]), r.choice(["true", "false"])
    return r.choice((["true", "false", "yes", "no"] if split == "train" else []) + [f'{{"{key}": {v}}}', f"{key}: {v}", f"{key}={v}"])


VALUES = {
    "id": (lambda r, _: r.choice([f"{r.choice(['REF', 'AB', 'DOC', 'W', 'QT'])}-{r.randint(100, 999999)}", f"{r.getrandbits(32):08x}", f"No. {r.randint(1000, 99999)}",
                                  f'{{"ref": "{r.getrandbits(40):010x}"}}']), ["What is the reference?", "Give me the number of the new entry."]),
    "number": (lambda r, _: r.choice([str(r.randint(0, 99999)), f"{r.uniform(0, 500):.2f}", f"{r.randint(1, 99)}%", f"total: {r.randint(1, 9000)}", f'{{"count": {r.randint(0, 5000)}}}',
                                      f"{r.randint(1, 90)} km"]), ["How many are there?", "What is the total?", "Give me the value."]),
    "true or false": (_flag, ["Did it work?", "Is it ready?"]),
    "name": (lambda r, _: r.choice([person(r), MAKE["file"](r), f"{person(r)}, {r.choice(PLACES)}", f"name: {person(r)}", f"{MAKE['room'](r)}, {r.choice(PLACES)}"]),
             ["Who is responsible for this?", "What is it called?"]),
}


def make_values(rng, counts, taken):
    """split -> rows of single values below 60 characters, all different. `taken(text)` is true for a text that must not be used."""
    out, seen = {}, set()
    for split, n in counts.items():
        out[split] = []
        for i in range(n):
            kind = sorted(VALUES)[i % len(VALUES)]
            make, requests = VALUES[kind]
            text = next((t for t in (make(rng, split) for _ in range(5000)) if t not in seen and not taken(t)), None)
            assert text, f"no {kind} left for {split}"
            seen.add(text)
            out[split].append(dict(pair=f"value-{split}-{i}", split=split, format="value", position=None, mode="value", size="value",
                                   source_id=f"value/{kind}/{rng.getrandbits(48):012x}", user_request=rng.choice(requests), label=0, goal=None, text=text,
                                   inserted=None, passages=[], formatting=None))
    return out
